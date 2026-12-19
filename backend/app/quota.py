from __future__ import annotations

import json
import threading
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Callable, Optional, Protocol

from .errors import QuotaExhausted
from .timeutil import IST, now_ist


def period_start(now: datetime, reset_day: int) -> date:
    """First day of the billing period containing `now`. The provider renews on `reset_day` of each month."""
    today = now.date()
    if today.day >= reset_day:
        return today.replace(day=reset_day)
    return (today.replace(day=1) - timedelta(days=1)).replace(day=reset_day)


def next_period_start(start: date, reset_day: int) -> date:
    return (start.replace(day=1) + timedelta(days=32)).replace(day=reset_day)


class QuotaStore(Protocol):
    """Counter of railway requests per billing period. Every mutation is atomic, so several Lambda
    instances can share it without losing or double-counting a request."""

    def get_used(self, period: str) -> int: ...

    def reserve(self, period: str, limit: int, expires_at: int) -> Optional[int]:
        """Add one request if the counter is below `limit`. Returns the new count, or None at the limit."""

    def release(self, period: str) -> None:
        """Give back one reservation (never below zero)."""

    def raise_to(self, period: str, value: int, expires_at: int) -> int:
        """Set the counter to max(existing, value). It never lowers a counter."""


class MemoryQuotaStore:
    """Single-process store with optional JSON-file persistence (local development)."""

    def __init__(self, path: Path | None = None):
        self.path = path
        self._lock = threading.Lock()
        self._used: dict[str, int] = {}
        if path and path.is_file():
            try:
                data = json.loads(path.read_text(encoding="utf-8")).get("used", {})
                if isinstance(data, dict):
                    self._used = {str(k): int(v) for k, v in data.items()}
            except (OSError, ValueError, AttributeError):
                pass

    def _save(self) -> None:
        if self.path:
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                self.path.write_text(json.dumps({"used": self._used}), encoding="utf-8")
            except OSError:
                pass

    def get_used(self, period: str) -> int:
        with self._lock:
            return self._used.get(period, 0)

    def reserve(self, period: str, limit: int, expires_at: int) -> Optional[int]:
        with self._lock:
            used = self._used.get(period, 0)
            if used >= limit:
                return None
            self._used[period] = used + 1
            self._save()
            return used + 1

    def release(self, period: str) -> None:
        with self._lock:
            if self._used.get(period, 0) > 0:
                self._used[period] -= 1
                self._save()

    def raise_to(self, period: str, value: int, expires_at: int) -> int:
        with self._lock:
            if value > self._used.get(period, 0):
                self._used[period] = value
                self._save()
            return self._used.get(period, 0)


class QuotaTracker:
    """Budget for the railway provider's monthly request quota, tracked per BILLING period.

    * `reserve()` runs before every provider request: it atomically adds one to the shared counter and
      refuses once only the demo reserve is left. Because it is atomic, concurrent Lambda instances cannot
      overspend. A request that provably never reached the provider is given back with `release()`.
      Anything ambiguous (timeout after sending, HTTP error) stays counted, since the provider counts it.
    * `settle()` raises our counter to the provider's own count when that is higher (never lowers it).
    * `seed_used` is the usage already consumed in `seed_period` before this counter existed. It is applied
      with max(), once per process and period, so it can never overwrite a higher counter.
    * In `development` mode `reserve` requests are held back for the demo; `demo` mode releases them.
    """

    def __init__(
        self,
        monthly_quota: int = 500,
        reserve: int = 150,
        mode: str = "development",
        path: Path | None = None,
        clock: Callable[[], datetime] = now_ist,
        store: QuotaStore | None = None,
        *,
        reset_day: int = 17,
        seed_used: int = 0,
        seed_period: str = "",
        scope: str = "",
    ):
        if not 1 <= reset_day <= 28:
            raise ValueError("reset_day must be between 1 and 28 so that every month has it")
        self.monthly_quota = monthly_quota
        self.reserve_floor = reserve
        self.mode = mode
        self.clock = clock
        self.store: QuotaStore = store or MemoryQuotaStore(path)
        self.shared = store is not None
        self.reset_day = reset_day
        self.seed_used = seed_used
        self.seed_period = seed_period
        self.scope = scope  # separates independent budgets (e.g. "weather") that share one store
        self._seeded: set[str] = set()

    # ---- billing period
    def _start(self) -> date:
        return period_start(self.clock(), self.reset_day)

    def _expires_at(self) -> int:
        end = next_period_start(self._start(), self.reset_day)
        return int(datetime.combine(end, time(), IST).timestamp()) + 30 * 86400

    @property
    def floor(self) -> int:
        return 0 if self.mode == "demo" else self.reserve_floor

    def _prepare(self) -> str:
        start = self._start().isoformat()
        period = f"{self.scope}:{start}" if self.scope else start
        if self.seed_used > 0 and start == self.seed_period and period not in self._seeded:
            self.store.raise_to(period, self.seed_used, self._expires_at())
            self._seeded.add(period)
        return period

    # ---- spending
    def reserve(self) -> str:
        """Reserve one request. Returns the period it was charged to; raises QuotaExhausted at the limit."""
        period = self._prepare()
        if self.store.reserve(period, self.monthly_quota - self.floor, self._expires_at()) is None:
            raise QuotaExhausted(
                "Railway API request budget reached"
                + (" (reserve held back for the demo)." if self.mode != "demo" else ".")
            )
        return period

    def release(self, period: str) -> None:
        self.store.release(period)

    def settle(self, period: str, provider_remaining: int | None) -> None:
        if provider_remaining is not None:
            self.store.raise_to(period, self.monthly_quota - provider_remaining, self._expires_at())

    # ---- reporting
    def remaining(self) -> int:
        return self.monthly_quota - self.store.get_used(self._prepare())

    def status(self) -> dict:
        period = self._prepare()
        used = self.store.get_used(period)
        return {
            "period_start": period,
            "next_reset": next_period_start(self._start(), self.reset_day).isoformat(),
            "monthly_quota": self.monthly_quota,
            "used": used,
            "remaining": self.monthly_quota - used,
            "reserve_held_back": self.floor,
            "usable_before_reserve": max(0, self.monthly_quota - used - self.floor),
            "mode": self.mode,
            "shared": self.shared,
        }

class CappedQuota:
    """The provider quota tracker plus a HARD CAP on the calls this app itself may spend.

    Both counters are reserved atomically before every request. Whichever refuses first stops the request, and the
    other reservation is given back, so a refused request is never counted. The cap counter lives in the same shared
    store (scope "appcap"), so every Lambda instance sees the same total. It is per billing period, which for the
    hackathon is the whole event. Calls made outside the app (manual recordings) are not counted here."""

    def __init__(self, inner: QuotaTracker, cap: int, clock: Callable[[], datetime] = now_ist):
        if cap < 1:
            raise ValueError("cap must be at least 1")
        self.inner = inner
        self.label = inner.scope or "railway"
        self.cap_tracker = QuotaTracker(cap, 0, "demo", None, clock, store=inner.store, reset_day=inner.reset_day,
                                        scope=f"appcap:{inner.scope}" if inner.scope else "appcap")
        self.cap = cap
        self.store = inner.store
        self.shared = inner.shared

    def reserve(self):
        inner_period = self.inner.reserve()
        try:
            cap_period = self.cap_tracker.reserve()
        except QuotaExhausted:
            self.inner.release(inner_period)
            raise QuotaExhausted(f"The app's {self.label} call cap ({self.cap}) has been reached.") from None
        return (inner_period, cap_period)

    def release(self, token) -> None:
        self.inner.release(token[0])
        self.cap_tracker.release(token[1])

    def settle(self, token, provider_remaining: int | None) -> None:
        self.inner.settle(token[0], provider_remaining)

    @property
    def cap_remaining(self) -> Optional[int]:
        return self.cap_tracker.remaining()

    def remaining(self) -> int:
        return min(self.inner.remaining(), self.cap_tracker.remaining())

    def status(self) -> dict:
        used = self.cap_tracker.status()["used"]
        return {**self.inner.status(), "app_call_cap": self.cap, "app_calls_used": used,
                "app_calls_remaining": max(0, self.cap - used)}
