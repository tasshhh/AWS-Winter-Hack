"""Cache abstraction + single-flight fetcher.

`CacheBackend` is the storage interface. `MemoryCache` is used for development; a DynamoDB
implementation can be added later without touching callers. Expiry is always checked
explicitly here (DynamoDB TTL deletion is asynchronous and must not be the freshness check).
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Awaitable, Callable, Protocol

from .errors import AppError, ProviderUnavailable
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


class MemoryCache:
    def __init__(self) -> None:
        self._data: dict[str, CacheRecord] = {}

    async def get(self, key: str) -> CacheRecord | None:
        return self._data.get(key)

    async def put(self, record: CacheRecord) -> None:
        self._data[record.key] = record


class CachedFetcher:
    """get-or-fetch with TTL, stale fallback and duplicate-request suppression."""

    def __init__(self, backend: CacheBackend, clock: Callable[[], datetime] = now_ist):
        self.backend = backend
        self.clock = clock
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
        now = self.clock()
        if record is not None and record.expires_at > now:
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

    async def _load(self, key, ttl_s, fetch, source, entity_id, before_fetch) -> CacheResult:
        if before_fetch is not None:
            before_fetch()  # may raise QuotaExhausted
        self.fetch_count += 1
        try:
            value = await fetch()
        except AppError:
            raise
        except Exception as exc:  # network/parse problems must not leak stack traces
            raise ProviderUnavailable(f"Provider request failed ({type(exc).__name__}).") from exc
        now = self.clock()
        record = CacheRecord(key, value, source, now, now + timedelta(seconds=ttl_s), entity_id)
        await self.backend.put(record)
        return self._result(record, "fetched")

    @staticmethod
    def _result(record: CacheRecord, freshness: str, warning: str | None = None) -> CacheResult:
        return CacheResult(record.value, record.source, freshness, record.fetched_at, record.expires_at, warning)
