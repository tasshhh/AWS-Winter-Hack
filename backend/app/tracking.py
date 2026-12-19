"""In-memory tracking sessions. A session stores the validated request so it can be re-assessed
(by the frontend every ten minutes now; by an EventBridge-triggered Lambda later) without the
client resending it. Replace the dict with DynamoDB when background monitoring is added."""
from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Callable, Optional

from .schemas import PredictionRequest
from .timeutil import now_ist


@dataclass
class TrackingRecord:
    session_id: str
    request: PredictionRequest
    created_at: datetime
    expires_at: datetime


class TrackingStore:
    def __init__(self, clock: Callable[[], datetime] = now_ist, ttl_hours: int = 24, max_sessions: int = 5000):
        self.clock = clock
        self.ttl = timedelta(hours=ttl_hours)
        self.max_sessions = max_sessions
        self._data: dict[str, TrackingRecord] = {}
        self._keys: dict[str, tuple[str, str, datetime]] = {}  # idempotency key -> (fingerprint, session_id, expires_at)

    # ---- idempotency keys: a retried "start tracking" maps to the session its first attempt created.
    # These methods await nothing, so each one is atomic within the event loop.
    def claim_key(self, key: str, fingerprint: str, session_id: str, expires_at: datetime) -> tuple[bool, str, str]:
        """Returns (won, owner_session_id, owner_fingerprint)."""
        current = self._keys.get(key)
        if current is None or current[2] <= self.clock():
            self._keys[key] = (fingerprint, session_id, expires_at)
            return True, session_id, fingerprint
        return False, current[1], current[0]

    def replace_key(self, key: str, old_session_id: str, fingerprint: str, session_id: str,
                    expires_at: datetime) -> bool:
        """Take over a key whose session no longer exists, but only if it still points at `old_session_id`."""
        current = self._keys.get(key)
        if current is not None and current[1] == old_session_id:
            self._keys[key] = (fingerprint, session_id, expires_at)
            return True
        return False

    def create(self, request: PredictionRequest) -> TrackingRecord:
        self._purge()
        now = self.clock()
        sid = "trk_" + uuid.uuid4().hex
        record = TrackingRecord(
            sid, request.model_copy(update={"session_id": sid, "tracking_started_at": now}), now, now + self.ttl
        )
        self._data[sid] = record
        return record

    def get(self, session_id: str, touch: bool = True) -> Optional[TrackingRecord]:
        record = self._data.get(session_id)
        if record is None:
            return None
        now = self.clock()
        if record.expires_at <= now:
            self._data.pop(session_id, None)
            return None
        if touch:
            record.expires_at = now + self.ttl  # sliding expiry while the app keeps polling
        return record

    def delete(self, session_id: str) -> bool:
        return self._data.pop(session_id, None) is not None

    def _purge(self) -> None:
        now = self.clock()
        for sid in [s for s, r in self._data.items() if r.expires_at <= now]:
            self._data.pop(sid, None)
        for k in [k for k, v in self._keys.items() if v[2] <= now]:
            self._keys.pop(k, None)
        while len(self._data) >= self.max_sessions:
            self._data.pop(next(iter(self._data)))
