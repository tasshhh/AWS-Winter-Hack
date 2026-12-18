from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Callable

from .errors import QuotaExhausted
from .timeutil import now_ist


class QuotaTracker:
    """Counts railway API requests per IST calendar month.

    In `development` mode a reserve is held back for the demo; `demo` mode releases it.
    """

    def __init__(
        self,
        monthly_quota: int = 500,
        reserve: int = 150,
        mode: str = "development",
        path: Path | None = None,
        clock: Callable[[], datetime] = now_ist,
    ):
        self.monthly_quota = monthly_quota
        self.reserve = reserve
        self.mode = mode
        self.path = path
        self.clock = clock
        self._month = self._month_key()
        self._used = 0
        self._load()

    def _month_key(self) -> str:
        return self.clock().strftime("%Y-%m")

    def _roll(self) -> None:
        month = self._month_key()
        if month != self._month:
            self._month, self._used = month, 0

    def _load(self) -> None:
        if self.path and self.path.is_file():
            try:
                data = json.loads(self.path.read_text(encoding="utf-8"))
                if data.get("month") == self._month:
                    self._used = int(data.get("used", 0))
            except (OSError, ValueError):
                pass

    def _save(self) -> None:
        if self.path:
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                self.path.write_text(json.dumps({"month": self._month, "used": self._used}), encoding="utf-8")
            except OSError:
                pass

    @property
    def floor(self) -> int:
        return 0 if self.mode == "demo" else self.reserve

    def remaining(self) -> int:
        self._roll()
        return self.monthly_quota - self._used

    def check(self) -> None:
        if self.remaining() <= self.floor:
            raise QuotaExhausted(
                "Railway API request budget reached"
                + (" (reserve held back for the demo)." if self.mode != "demo" else ".")
            )

    def record(self, provider_remaining: int | None = None) -> None:
        self._roll()
        self._used += 1
        if provider_remaining is not None:
            self._used = max(self._used, self.monthly_quota - provider_remaining)
        self._save()

    def status(self) -> dict:
        self._roll()
        return {
            "month": self._month,
            "monthly_quota": self.monthly_quota,
            "used": self._used,
            "remaining": self.remaining(),
            "reserve_held_back": self.floor,
            "usable_before_reserve": max(0, self.remaining() - self.floor),
            "mode": self.mode,
        }
