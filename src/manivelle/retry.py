"""Bounded retry policy for model requests.

The policy lives outside the provider and agent loop so both normal answers and
compaction calls can use the same backoff rules. Delays are expressed in seconds;
``max_delay = 0`` means no waiting, matching the other retry settings.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class RetryPolicy:
    """How many times a transient model request may be repeated.

    ``max_retries`` does not include the initial request. ``base_delay`` and
    ``max_delay`` are seconds; each retry doubles the previous delay, up to the
    cap. A provider-supplied ``Retry-After`` value takes precedence over the
    exponential delay and is capped by ``max_delay`` too.
    """

    enabled: bool = True
    max_retries: int = 3
    base_delay: float = 2.0
    max_delay: float = 60.0

    def __post_init__(self) -> None:
        if self.max_retries < 0:
            raise ValueError("max_retries must be non-negative")
        if self.base_delay < 0 or self.max_delay < 0:
            raise ValueError("retry delays must be non-negative")

    def delay(self, attempt: int, retry_after: float | None = None) -> float:
        """Return the delay before retry ``attempt`` (one-based)."""
        if attempt < 1:
            raise ValueError("retry attempts are one-based")
        if retry_after is not None:
            delay = max(0.0, retry_after)
        else:
            try:
                delay = self.base_delay * (2.0 ** (attempt - 1))
            except OverflowError:
                delay = self.max_delay
        return min(delay, self.max_delay)
