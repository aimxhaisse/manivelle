"""Model providers. Ships one: OpenAI-compatible chat completions with SSE
streaming. Implement the `Provider` protocol to add your own.

Contents: `ProviderError`, the `Provider` protocol (one `stream` method),
`OpenAIProvider` (works against OpenAI, OpenRouter, vLLM, ollama, ...), and
`_parse_chunk`, which turns one SSE chunk into zero or more `Delta`s — text,
reasoning, tool-call fragments, and usage.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from dataclasses import dataclass
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Any, Protocol, runtime_checkable

import httpx

from .types import Delta, ToolCallDelta, Usage

# These statuses are transient for an OpenAI-compatible request. Permanent
# quota/billing errors are excluded below even when they use a 429 status.
RETRYABLE_STATUS_CODES = frozenset({408, 409, 425, 429, 500, 502, 503, 504, 520, 524, 525})
PERMANENT_ERROR_MARKERS = (
    "insufficient_quota",
    "quota exceeded",
    "out of budget",
    "billing",
    "usage limit reached",
)
NON_RETRYABLE_STREAM_MARKERS = (
    "invalid_api_key",
    "invalid_request",
    "authentication",
    "unauthorized",
    "content_filter",
    "safety",
    "malformed_function_call",
)


def _retry_after_seconds(value: str | None) -> float | None:
    """Parse either form of HTTP ``Retry-After`` into seconds."""
    if not value:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        pass
    try:
        when = parsedate_to_datetime(value)
        if when.tzinfo is None:
            when = when.replace(tzinfo=UTC)
        return max(0.0, (when - datetime.now(UTC)).total_seconds())
    except (TypeError, ValueError, OverflowError):
        return None


def _permanent_error(body: str) -> bool:
    """Recognize quota/billing failures that should not be retried."""
    lowered = body.lower()
    if any(marker in lowered for marker in PERMANENT_ERROR_MARKERS):
        return True
    try:
        payload = json.loads(body)
    except json.JSONDecodeError:
        return False
    error = payload.get("error") if isinstance(payload, dict) else None
    if not isinstance(error, dict):
        return False
    code = str(error.get("code") or error.get("type") or "").lower()
    return any(marker in code for marker in ("quota", "billing", "usage_limit"))


class ProviderError(RuntimeError):
    """A provider failure, with enough metadata for the agent to retry safely.

    ``retryable`` defaults to false for an unstructured error. HTTP errors set
    it from their status and body; transport errors explicitly set it to true.
    ``retry_after`` is expressed in seconds when the server supplied one.
    """

    def __init__(
        self,
        message: str,
        *,
        status: int | None = None,
        retry_after: float | None = None,
        retryable: bool | None = None,
    ) -> None:
        super().__init__(message)
        self.status = status
        self.retry_after = retry_after
        self.retryable = retryable if retryable is not None else status in RETRYABLE_STATUS_CODES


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
        client = httpx.AsyncClient(timeout=httpx.Timeout(self.timeout, connect=15.0))
        try:
            async with client, client.stream(
                "POST", f"{self.base_url.rstrip('/')}/chat/completions", json=payload, headers=headers
            ) as response:
                if response.status_code != 200:
                    raw_body = (await response.aread()).decode(errors="replace")
                    body = raw_body[:500]
                    retryable = response.status_code in RETRYABLE_STATUS_CODES and not _permanent_error(raw_body)
                    raise ProviderError(
                        f"HTTP {response.status_code}: {body}",
                        status=response.status_code,
                        retry_after=_retry_after_seconds(response.headers.get("retry-after")),
                        retryable=retryable,
                    )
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
        except httpx.HTTPError as exc:
            # Connect, DNS, timeout, and mid-stream failures all have the same
            # retry semantics. Keep them behind the provider's error boundary.
            raise ProviderError(f"{type(exc).__name__}: {exc}", retryable=True) from exc


def _stream_error(chunk: dict[str, Any], choice: dict[str, Any] | None) -> ProviderError | None:
    """Turn an SSE error payload or error finish reason into a provider failure."""
    error = chunk.get("error")
    message = ""
    status: int | None = None
    if isinstance(error, dict):
        message = str(error.get("message") or error.get("code") or error.get("type") or "")
        raw_status = error.get("status")
        status = raw_status if isinstance(raw_status, int) else None
    elif isinstance(error, str):
        message = error
    if choice is not None and choice.get("finish_reason") == "error" and not message:
        message = str(choice.get("message") or "provider stream ended with an error")
    if not message and error is None and (choice is None or choice.get("finish_reason") != "error"):
        return None
    message = message or "provider stream failed"
    lowered = message.lower()
    non_retryable = _permanent_error(message) or any(marker in lowered for marker in NON_RETRYABLE_STREAM_MARKERS)
    retryable = not non_retryable and (status is None or status in RETRYABLE_STATUS_CODES)
    return ProviderError(message, status=status, retryable=retryable)


def _parse_chunk(chunk: dict[str, Any]) -> list[Delta]:
    """Convert one SSE chunk into zero or more deltas (text first, then tool-call fragments)."""
    choices = chunk.get("choices") or []
    choice = choices[0] if choices else None
    if error := _stream_error(chunk, choice):
        raise error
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
    if choice is None:
        return []
    delta = choice.get("delta") or {}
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
