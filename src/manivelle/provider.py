"""Model providers. Ships one: OpenAI-compatible chat completions with SSE
streaming. Implement the `Provider` protocol to add your own.

Contents: `ProviderError`, the `Provider` protocol (one `stream` method),
`OpenAIProvider` (works against OpenAI, OpenRouter, vLLM, ollama, ...), and
`_parse_chunk`, which turns one SSE chunk into zero or more `Delta`s — text,
reasoning, tool-call fragments, and usage.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, AsyncIterator, Protocol, runtime_checkable

import httpx

from .types import Delta, ToolCallDelta, Usage


class ProviderError(RuntimeError):
    pass


@runtime_checkable
class Provider(Protocol):
    """Streams assistant responses for a message list + tool specs."""

    def stream(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> AsyncIterator[Delta]: ...


@dataclass(slots=True)
class OpenAIProvider:
    """Any OpenAI-compatible endpoint (OpenAI, OpenRouter, vLLM, ollama, ...)."""

    model: str
    api_key: str
    base_url: str = "https://api.openai.com/v1"
    timeout: float = 600.0

    async def stream(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> AsyncIterator[Delta]:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if tools:
            payload["tools"] = tools
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        async with httpx.AsyncClient(timeout=httpx.Timeout(self.timeout, connect=15.0)) as client:
            async with client.stream(
                "POST", f"{self.base_url.rstrip('/')}/chat/completions", json=payload, headers=headers
            ) as response:
                if response.status_code != 200:
                    body = (await response.aread()).decode(errors="replace")[:500]
                    raise ProviderError(f"HTTP {response.status_code}: {body}")
                async for line in response.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line[len("data:") :].strip()
                    if data == "[DONE]":
                        return
                    try:
                        chunk = json.loads(data)
                    except json.JSONDecodeError:
                        continue
                    for delta in _parse_chunk(chunk):
                        yield delta


def _parse_chunk(chunk: dict[str, Any]) -> list[Delta]:
    """Convert one SSE chunk into zero or more deltas (text first, then tool-call fragments)."""
    if usage := chunk.get("usage"):
        details = usage.get("prompt_tokens_details") or {}
        cached = details.get("cached_tokens")
        if cached is None:
            cached = usage.get("prompt_cache_hit_tokens")  # OpenRouter's other spelling
        return [
            Delta(
                usage=Usage(
                    prompt_tokens=usage.get("prompt_tokens", 0),
                    completion_tokens=usage.get("completion_tokens", 0),
                    cached_prompt_tokens=usage.get("cached_prompt_tokens"),
                    reported_cache_tokens=cached,
                )
            )
        ]
    choices = chunk.get("choices") or []
    if not choices:
        return []
    delta = choices[0].get("delta") or {}
    out: list[Delta] = []
    if text := delta.get("content"):
        out.append(Delta(text=text))
    if reasoning := delta.get("reasoning") or delta.get("reasoning_content"):
        # Reasoning/"thinking" output (DeepSeek, OpenRouter, vLLM, ollama...):
        # streamed as a separate channel so the UI can show it as thoughts.
        out.append(Delta(reasoning=reasoning))
    for tc in delta.get("tool_calls") or []:
        function = tc.get("function") or {}
        out.append(
            Delta(
                tool_call=ToolCallDelta(
                    index=int(tc.get("index", 0)),
                    id=tc.get("id"),
                    name=function.get("name"),
                    arguments=function.get("arguments"),
                )
            )
        )
    return out
