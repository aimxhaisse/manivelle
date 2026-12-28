"""Provider error metadata and SSE error handling."""

from __future__ import annotations

import pytest

from manivelle.provider import ProviderError, _parse_chunk, _permanent_error, _retry_after_seconds


def test_retry_after_accepts_seconds_and_rejects_bad_values() -> None:
    assert _retry_after_seconds("2.5") == 2.5
    assert _retry_after_seconds("not a date") is None
    assert _retry_after_seconds(None) is None


def test_permanent_quota_errors_are_recognized() -> None:
    assert _permanent_error('{"error":{"code":"insufficient_quota"}}')
    assert _permanent_error("429 quota exceeded")
    assert not _permanent_error("429 rate limit exceeded")


def test_sse_error_payload_becomes_a_retryable_provider_error() -> None:
    with pytest.raises(ProviderError) as caught:
        _parse_chunk({"error": {"message": "overloaded", "status": 503}})
    assert caught.value.retryable
    assert caught.value.status == 503


def test_error_finish_reason_is_not_a_successful_partial_answer() -> None:
    with pytest.raises(ProviderError) as caught:
        _parse_chunk({"choices": [{"finish_reason": "error", "message": "stream interrupted"}]})
    assert caught.value.retryable


def test_permanent_stream_errors_are_not_retryable() -> None:
    with pytest.raises(ProviderError) as caught:
        _parse_chunk({"error": {"message": "invalid_api_key"}})
    assert not caught.value.retryable
