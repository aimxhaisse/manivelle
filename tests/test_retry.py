"""Retry policy timing and validation."""

import pytest

from manivelle.retry import RetryPolicy


def test_exponential_delay_is_capped_and_retry_after_takes_precedence() -> None:
    policy = RetryPolicy(base_delay=2, max_delay=5)
    assert policy.delay(1) == 2
    assert policy.delay(2) == 4
    assert policy.delay(3) == 5
    assert policy.delay(1, retry_after=10) == 5
    assert policy.delay(1, retry_after=1) == 1


def test_invalid_retry_settings_are_rejected() -> None:
    with pytest.raises(ValueError):
        RetryPolicy(max_retries=-1)
    with pytest.raises(ValueError):
        RetryPolicy(base_delay=-1)
    with pytest.raises(ValueError):
        RetryPolicy(max_delay=-1)
