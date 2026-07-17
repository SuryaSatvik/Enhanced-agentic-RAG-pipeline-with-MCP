"""Per-principal rate limiting.

Purpose: bound how frequently a single principal may invoke the agent, so one
caller cannot exhaust downstream model/tool budget (cost control) or mount a
brute-force prompt-injection campaign (security control).

The :class:`RateLimiter` Protocol is the seam. The default
:class:`InMemoryTokenBucketRateLimiter` is correct and production-quality for a
single replica and introduces **no external infrastructure**. A horizontally
scaled deployment swaps in a ``RedisRateLimiter`` implementing the same Protocol
via :func:`app.dependencies.get_rate_limiter` — the gateway is unaffected.

Algorithm: token bucket. Each principal owns a bucket of ``capacity`` tokens
that refills at ``refill_per_second``. A request costs one token; if the bucket
is empty the request is limited. Token bucket (vs fixed window) is chosen
because it permits short bursts while still bounding the sustained rate, which
matches interactive chat usage.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from typing import Protocol, runtime_checkable


@dataclass(frozen=True)
class RateLimitResult:
    """Outcome of a limiter check.

    Attributes:
        allowed: Whether the request may proceed.
        remaining: Whole tokens left in the bucket after this check.
        retry_after_seconds: Hint for clients on when to retry (0 if allowed).
    """

    allowed: bool
    remaining: int
    retry_after_seconds: float


@runtime_checkable
class RateLimiter(Protocol):
    """Decides whether a principal may make another request now."""

    async def check(self, key: str) -> RateLimitResult:
        """Atomically consume one unit of quota for ``key`` and report the result."""
        ...


@dataclass
class _Bucket:
    tokens: float
    updated_at: float


class InMemoryTokenBucketRateLimiter:
    """Process-local token-bucket limiter.

    Thread/async-safe via a single :class:`asyncio.Lock`. State is per-process
    and non-durable by design (a restart resets quotas) — acceptable for a
    security *control* whose job is to bound bursts, not to be a billing ledger.

    Args:
        capacity: Maximum tokens (the largest instantaneous burst allowed).
        refill_per_second: Sustained request rate once the burst is spent.
    """

    def __init__(self, *, capacity: int = 30, refill_per_second: float = 0.5) -> None:
        if capacity < 1:
            raise ValueError("capacity must be >= 1")
        if refill_per_second <= 0:
            raise ValueError("refill_per_second must be > 0")
        self._capacity = float(capacity)
        self._refill = refill_per_second
        self._buckets: dict[str, _Bucket] = {}
        self._lock = asyncio.Lock()
        self._clock = time.monotonic  # injectable for tests via attribute swap

    async def check(self, key: str) -> RateLimitResult:
        now = self._clock()
        async with self._lock:
            bucket = self._buckets.get(key)
            if bucket is None:
                bucket = _Bucket(tokens=self._capacity, updated_at=now)
                self._buckets[key] = bucket

            # Refill based on elapsed time, capped at capacity.
            elapsed = max(0.0, now - bucket.updated_at)
            bucket.tokens = min(self._capacity, bucket.tokens + elapsed * self._refill)
            bucket.updated_at = now

            if bucket.tokens >= 1.0:
                bucket.tokens -= 1.0
                return RateLimitResult(
                    allowed=True,
                    remaining=int(bucket.tokens),
                    retry_after_seconds=0.0,
                )

            # Empty: compute when the next whole token will be available.
            deficit = 1.0 - bucket.tokens
            retry_after = deficit / self._refill
            return RateLimitResult(
                allowed=False, remaining=0, retry_after_seconds=retry_after
            )
