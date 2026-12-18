"""Cache abstraction + single-flight fetcher.

`CacheBackend` is the storage interface. `MemoryCache` is used for development; a DynamoDB
implementation can be added later without touching callers. Expiry is always checked
explicitly here (DynamoDB TTL deletion is asynchronous and must not be the freshness check).
"""
from __future__ import annotations

import asyncio
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Awaitable, Callable, Protocol

from .errors import AppError, ProviderUnavailable, QuotaExhausted
from .timeutil import now_ist


@dataclass(frozen=True)
class CacheRecord:
    key: str
    value: Any
    source: str
    fetched_at: datetime
    expires_at: datetime
    entity_id: str = ""


@dataclass(frozen=True)
class CacheResult:
    value: Any
    source: str
    freshness: str  # "fresh" (served from cache) | "fetched" (just fetched) | "stale"
    fetched_at: datetime
    expires_at: datetime
    warning: str | None = None


class CacheBackend(Protocol):
    async def get(self, key: str) -> CacheRecord | None: ...
    async def put(self, record: CacheRecord) -> None: ...


class LockBackend(Protocol):
    """Short-lived, owner-tagged lock shared by every process (Lambda instance) that may fetch a key."""

    async def acquire(self, key: str, owner: str, ttl_s: float) -> bool: ...
    async def release(self, key: str, owner: str) -> None: ...
    async def fail(self, key: str, owner: str, cooldown_s: float) -> None: ...
    async def state(self, key: str) -> str | None: ...  # "held" | "failed" | None (absent or expired)


class MemoryCache:
    def __init__(self) -> None:
        self._data: dict[str, CacheRecord] = {}

    async def get(self, key: str) -> CacheRecord | None:
        return self._data.get(key)

    async def put(self, record: CacheRecord) -> None:
        self._data[record.key] = record


class MemoryLock:
    """Single-process lock backend (development and tests)."""

    def __init__(self, clock: Callable[[], datetime] = now_ist):
        self.clock = clock
        self._data: dict[str, tuple[str, str, datetime]] = {}  # key -> (owner, state, expires_at)

    async def acquire(self, key: str, owner: str, ttl_s: float) -> bool:
        current = self._data.get(key)
        if current is not None and current[2] > self.clock():
            return False
        self._data[key] = (owner, "held", self.clock() + timedelta(seconds=ttl_s))
        return True

    async def release(self, key: str, owner: str) -> None:
        if self._data.get(key, ("",))[0] == owner:
            del self._data[key]

    async def fail(self, key: str, owner: str, cooldown_s: float) -> None:
        if self._data.get(key, ("",))[0] == owner:
            self._data[key] = (owner, "failed", self.clock() + timedelta(seconds=cooldown_s))

    async def state(self, key: str) -> str | None:
        current = self._data.get(key)
        return current[1] if current is not None and current[2] > self.clock() else None


class CachedFetcher:
    """get-or-fetch with TTL, stale fallback and duplicate-request suppression.

    Duplicate suppression has two layers. Inside one process, concurrent callers share one task.
    Across processes (separate Lambda instances) a short-lived owner-tagged `lock` lets exactly one
    caller fetch; the others poll the shared cache for the result. The lock cannot wedge the system:
      * it expires by itself after `lock_ttl_s`, so a crashed owner is replaced;
      * a failed fetch leaves a short `failure_cooldown_s` marker so waiters stop waiting at once and
        use stale data (or report the failure) instead of each spending a request on a provider that is down;
      * only the owner can release or fail the lock it holds.
    """

    def __init__(
        self,
        backend: CacheBackend,
        clock: Callable[[], datetime] = now_ist,
        lock: LockBackend | None = None,
        *,
        lock_ttl_s: float = 20.0,
        wait_s: float = 22.0,
        poll_s: float = 0.25,
        failure_cooldown_s: float = 15.0,
    ):
        self.backend = backend
        self.clock = clock
        self.lock = lock or MemoryLock(clock)
        self.lock_ttl_s = lock_ttl_s
        self.wait_s = wait_s
        self.poll_s = poll_s
        self.failure_cooldown_s = failure_cooldown_s
        self._inflight: dict[str, asyncio.Task] = {}
        self.fetch_count = 0

    async def get(
        self,
        key: str,
        ttl_s: int,
        fetch: Callable[[], Awaitable[Any]],
        *,
        source: str,
        entity_id: str = "",
        before_fetch: Callable[[], None] | None = None,
    ) -> CacheResult:
        record = await self.backend.get(key)
        if record is not None and record.expires_at > self.clock():
            return self._result(record, "fresh")

        task = self._inflight.get(key)
        if task is None:
            task = asyncio.ensure_future(self._load(key, ttl_s, fetch, source, entity_id, before_fetch))
            self._inflight[key] = task
            task.add_done_callback(lambda _t, k=key: self._inflight.pop(k, None))
        try:
            return await asyncio.shield(task)
        except ProviderUnavailable as exc:
            stale = await self.backend.get(key)
            if stale is not None:
                return self._result(
                    stale, "stale", f"Using stale cached data ({exc.message}). Not freshly fetched."
                )
            raise

    async def _fresh_record(self, key: str) -> CacheRecord | None:
        record = await self.backend.get(key)
        return record if record is not None and record.expires_at > self.clock() else None

    async def _load(self, key, ttl_s, fetch, source, entity_id, before_fetch) -> CacheResult:
        owner = uuid.uuid4().hex
        lock_key = f"fetch:{key}"
        deadline = time.monotonic() + self.wait_s
        while True:
            if await self.lock.acquire(lock_key, owner, self.lock_ttl_s):
                break
            # Someone else is fetching (or just failed). Prefer their result.
            fresh = await self._fresh_record(key)
            if fresh is not None:
                return self._result(fresh, "fresh")
            if await self.lock.state(lock_key) == "failed":
                raise ProviderUnavailable("The railway provider failed a moment ago; not retrying yet.")
            if time.monotonic() >= deadline:
                raise ProviderUnavailable("Another request is still fetching this data.")
            await asyncio.sleep(self.poll_s)
        failed = False
        try:
            fresh = await self._fresh_record(key)  # the previous owner may have finished just before we acquired
            if fresh is not None:
                return self._result(fresh, "fresh")
            if before_fetch is not None:
                before_fetch()
            self.fetch_count += 1
            try:
                value = await fetch()
            except QuotaExhausted:
                raise  # refused locally before any request: cheap to retry, so no failure cooldown
            except AppError:
                failed = True
                raise
            except Exception as exc:  # network/parse problems must not leak stack traces
                failed = True
                raise ProviderUnavailable(f"Provider request failed ({type(exc).__name__}).") from exc
            now = self.clock()
            record = CacheRecord(key, value, source, now, now + timedelta(seconds=ttl_s), entity_id)
            await self.backend.put(record)
            return self._result(record, "fetched")
        finally:
            if failed:
                await self.lock.fail(lock_key, owner, self.failure_cooldown_s)
            else:
                await self.lock.release(lock_key, owner)

    @staticmethod
    def _result(record: CacheRecord, freshness: str, warning: str | None = None) -> CacheResult:
        return CacheResult(record.value, record.source, freshness, record.fetched_at, record.expires_at, warning)