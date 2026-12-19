"""In-memory tracking sessions (local development and tests). A session stores the validated request so it can be
re-assessed (by the frontend every ten minutes; by the EventBridge monitor on AWS) without the client resending it.

Idempotent creation (`Idempotency-Key`). Each key has a small lifecycle so that retries are safe:

    creating  the first attempt is still running. A retry gets "in_progress" (it never receives a session that the
              original might still discard). The claim is a lease: if the owner crashes, a retry may take over after it.
    active    the first attempt succeeded; a retry returns the SAME session.
    failed    the first attempt failed; the same key may simply be tried again.
    stopped   the passenger stopped tracking; a retry does NOT restart it. A new journey needs a new key.
    finished  the backend closed the journey; a retry reports the final result and does not restart it.

A session created with a key is invisible (not refreshable, not monitored) until `confirm()` succeeds, and every
state change is conditional on the caller still owning the claim, so a slow or failed original request can never
delete or overwrite the session a retry is relying on.
"""
from __future__ import annotations

import threading
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Callable, Optional

from .schemas import PredictionRequest
from .timeutil import now_ist

LEASE_SECONDS = 90  # how long an unfinished first attempt keeps its claim


@dataclass
class TrackingRecord:
    session_id: str
    request: PredictionRequest
    created_at: datetime
    expires_at: datetime
    idem_key: Optional[str] = None
    confirmed: bool = True
    # Set by the background monitor once the journey is final: it stops re-assessing (no railway quota) but the
    # session stays until the passenger fetches the result (the next GET reports the final state and closes it).
    monitor_final: bool = False


@dataclass
class Begin:
    """Outcome of `begin()`. kind: created | existing | in_progress | conflict | stopped | finished."""
    kind: str
    record: Optional[TrackingRecord] = None  # created / existing
    session_id: Optional[str] = None  # stopped / finished: the session the key belonged to
    request: Optional[PredictionRequest] = None  # finished: the original request, to report its final result


@dataclass
class _Key:
    fingerprint: str
    session_id: str
    state: str
    lease_until: datetime
    expires_at: datetime
    request: Optional[PredictionRequest] = None


class TrackingStore:
    def __init__(self, clock: Callable[[], datetime] = now_ist, ttl_hours: int = 24, max_sessions: int = 5000,
                 lease_s: int = LEASE_SECONDS):
        self.clock = clock
        self.ttl = timedelta(hours=ttl_hours)
        self.lease = timedelta(seconds=lease_s)
        self.max_sessions = max_sessions
        self._data: dict[str, TrackingRecord] = {}
        self._keys: dict[str, _Key] = {}
        self._lock = threading.RLock()  # the HTTP server may run requests on several threads

    # ---- sessions without a key (immediately live) ------------------------------------------------------------
    def create(self, request: PredictionRequest) -> TrackingRecord:
        return self._new(request, confirmed=True, idem_key=None, lifetime=self.ttl)

    def _new(self, request: PredictionRequest, *, confirmed: bool, idem_key: Optional[str],
             lifetime: timedelta) -> TrackingRecord:
        self._purge()
        now = self.clock()
        sid = "trk_" + uuid.uuid4().hex
        record = TrackingRecord(
            sid, request.model_copy(update={"session_id": sid, "tracking_started_at": now}), now, now + lifetime,
            idem_key, confirmed,
        )
        self._data[sid] = record
        return record

    # ---- idempotent creation ------------------------------------------------------------------------------------
    def begin(self, key: str, fingerprint: str, request: PredictionRequest) -> Begin:
        """Atomically decide what a request carrying `key` should do. Nothing here awaits, so it is atomic."""
        with self._lock:
            return self._begin(key, fingerprint, request)

    def _begin(self, key: str, fingerprint: str, request: PredictionRequest) -> Begin:
        self._purge()
        now = self.clock()
        current = self._keys.get(key)
        if current is not None:
            if current.fingerprint != fingerprint:
                return Begin("conflict")
            if current.state == "stopped":
                return Begin("stopped", session_id=current.session_id)
            if current.state == "finished":
                return Begin("finished", session_id=current.session_id, request=current.request)
            if current.state == "creating" and current.lease_until > now:
                return Begin("in_progress", session_id=current.session_id)
            if current.state == "active":
                existing = self.get(current.session_id)
                if existing is not None:
                    return Begin("existing", record=existing)
            # failed, an expired lease, or an active key whose session vanished: this attempt takes over
        record = self._new(request, confirmed=False, idem_key=key, lifetime=self.lease)
        self._keys[key] = _Key(fingerprint, record.session_id, "creating", now + self.lease, now + self.ttl, request)
        return Begin("created", record=record)

    def confirm(self, key: str, session_id: str, record: Optional[TrackingRecord] = None) -> bool:
        """The first attempt succeeded: make the session live. False if this attempt no longer owns the key
        (it expired and a retry took over, or the session was stopped meanwhile). On success `record` (the
        caller's copy, still carrying the short creation lease) is updated to the real session expiry."""
        with self._lock:
            ok = self._confirm(key, session_id)
            if ok and record is not None:
                record.confirmed, record.expires_at = True, self._data[session_id].expires_at
            return ok

    def _confirm(self, key: str, session_id: str) -> bool:
        k, record = self._keys.get(key), self._data.get(session_id)
        if k is None or k.session_id != session_id or k.state != "creating" or record is None:
            return False
        now = self.clock()
        record.confirmed, record.expires_at = True, now + self.ttl
        k.state, k.expires_at = "active", now + self.ttl
        return True

    def fail(self, key: str, session_id: str) -> None:
        """The first attempt failed. Only touches the claim and the session this attempt itself created."""
        with self._lock:
            k = self._keys.get(key)
            if k is not None and k.session_id == session_id and k.state == "creating":
                k.state = "failed"
            self._data.pop(session_id, None)

    # ---- reading ------------------------------------------------------------------------------------------------
    def get(self, session_id: str, touch: bool = True) -> Optional[TrackingRecord]:
        with self._lock:
            return self._get(session_id, touch)

    def _get(self, session_id: str, touch: bool) -> Optional[TrackingRecord]:
        record = self._data.get(session_id)
        if record is None or not record.confirmed:
            return None  # an unconfirmed session does not exist as far as refresh and monitoring are concerned
        now = self.clock()
        if record.expires_at <= now:
            self._data.pop(session_id, None)
            return None
        if touch:
            record.expires_at = now + self.ttl  # sliding expiry while the app keeps polling
        return record

    def mark_monitor_final(self, session_id: str, value: bool = True) -> None:
        with self._lock:
            record = self._data.get(session_id)
            if record is not None:
                record.monitor_final = value

    def list_active(self) -> list[TrackingRecord]:
        now = self.clock()
        return [r for r in self._data.values() if r.confirmed and r.expires_at > now]

    # ---- ending a session ---------------------------------------------------------------------------------------
    def delete(self, session_id: str) -> bool:
        """Plain removal (internal cleanup). Leaves any idempotency key alone."""
        return self._data.pop(session_id, None) is not None

    def _end(self, session_id: str, state: str) -> bool:
        with self._lock:
            return self._end_locked(session_id, state)

    def _end_locked(self, session_id: str, state: str) -> bool:
        record = self._data.pop(session_id, None)
        key = record.idem_key if record is not None else None
        if key is None:  # the record may already be gone: find the key by session
            key = next((k for k, v in self._keys.items() if v.session_id == session_id), None)
        k = self._keys.get(key) if key else None
        if k is not None and k.session_id == session_id:
            k.state, k.expires_at = state, self.clock() + self.ttl
        return record is not None

    def stop(self, session_id: str) -> bool:
        """The passenger stopped tracking. A later retry of the same request must not restart it."""
        return self._end(session_id, "stopped")

    def finish(self, session_id: str) -> bool:
        """The backend closed a finished journey."""
        return self._end(session_id, "finished")

    def _purge(self) -> None:
        now = self.clock()
        for sid in [s for s, r in self._data.items() if r.expires_at <= now]:
            self._data.pop(sid, None)
        for k in [k for k, v in self._keys.items() if v.expires_at <= now]:
            self._keys.pop(k, None)
        while len(self._data) >= self.max_sessions:
            self._data.pop(next(iter(self._data)))
