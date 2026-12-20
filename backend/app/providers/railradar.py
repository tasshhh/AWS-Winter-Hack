"""RailRadar provider.

Verified from scripts/manual/check_railradar.py in this repo: base URL, Bearer auth, the four endpoint paths
and the X-RateLimit-Remaining-Month header. NOT verified: the JSON response shape. No recorded
response exists yet, so `parser` must be supplied once a fixture has been captured. Until then
`get_run_status` raises MappingUnverified *before* making any request, so no quota is spent
on responses we cannot interpret.
"""
from __future__ import annotations

from datetime import date, datetime
from email.utils import parsedate_to_datetime
from typing import Any, Callable

import httpx

from ..cache import CachedFetcher
from ..errors import MappingUnverified, ProviderNotFound, ProviderRateLimited, ProviderUnavailable
from ..quota import QuotaTracker
from .base import Provenance, ReplayHint, RunStatus, Sourced

BASE_URL = "https://api.railradar.in/v1/"
NOT_FOUND_SENTINEL_KEY = "_fog_not_found"

Parser = Callable[[Any, str, date], RunStatus]


def _retry_after_s(value: str | None) -> float | None:
    """Retry-After is either a number of seconds or an HTTP date."""
    if not value:
        return None
    value = value.strip()
    if value.isdigit():
        return float(value)
    try:
        when = parsedate_to_datetime(value)
        return max(0.0, (when - datetime.now(when.tzinfo)).total_seconds())
    except (TypeError, ValueError):
        return None


class RailRadarProvider:
    def __init__(
        self,
        api_key: str,
        fetcher: CachedFetcher,
        quota: QuotaTracker,
        status_ttl_s: int = 300,
        parser: Parser | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        timeout_s: float = 8.0,  # two attempts must finish inside the cache lock (20 s) and the Lambda timeout (29 s)
    ):
        self.api_key = api_key
        self.fetcher = fetcher
        self.quota = quota
        self.status_ttl_s = status_ttl_s
        self.parser = parser
        self._transport = transport
        self.timeout_s = timeout_s

    async def _request(self, path: str) -> Any:
        if not self.api_key:
            raise ProviderUnavailable("RAILRADAR_API_KEY is not configured.")
        headers = {"Authorization": f"Bearer {self.api_key}", "Accept": "application/json"}
        # Reserve the request BEFORE sending it (atomic, shared by every Lambda). Given back only when the
        # request provably never reached the provider; anything else is counted, as the provider counts it.
        period = self.quota.reserve()
        last_exc: Exception | None = None
        for attempt in range(2):  # one bounded retry, connection-level failures only
            try:
                async with httpx.AsyncClient(
                    transport=self._transport, timeout=self.timeout_s, follow_redirects=False
                ) as client:
                    response = await client.get(BASE_URL + path, headers=headers)
                break
            except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
                last_exc = exc
        else:
            self.quota.release(period)
            raise ProviderUnavailable("Railway provider unreachable.") from last_exc
        remaining = response.headers.get("X-RateLimit-Remaining-Month")
        self.quota.settle(period, int(remaining) if remaining and remaining.isdigit() else None)
        if response.status_code == 429:
            raise ProviderRateLimited("Railway provider rate limit exceeded.",
                                      retry_after_s=_retry_after_s(response.headers.get("Retry-After")))
        if response.status_code in (401, 403):
            raise ProviderUnavailable("Railway provider rejected the credentials.")
        if response.status_code == 404:
            # Return a cacheable sentinel so CachedFetcher writes it atomically inside the fetch lock:
            # concurrent Lambdas immediately see the same 404 result (no 503 race) and stale live data
            # is never served to mask a 404.
            return {NOT_FOUND_SENTINEL_KEY: True}
        if response.status_code != 200:
            raise ProviderUnavailable(f"Railway provider returned HTTP {response.status_code}.")
        try:
            return response.json()
        except ValueError as exc:
            raise ProviderUnavailable("Railway provider returned invalid JSON.") from exc

    def _ttl_for(self, raw: Any) -> int:
        """A finished, cancelled, or not-found run never changes rapidly, so it is kept longer than a
        running one (every refresh of it would otherwise spend a railway call)."""
        if isinstance(raw, dict) and raw.get(NOT_FOUND_SENTINEL_KEY):
            return 3600
        try:
            state = raw["data"]["status"]
        except (KeyError, TypeError):
            return self.status_ttl_s
        return {"completed": 6 * 3600, "cancelled": 3600}.get(state, self.status_ttl_s)

    async def get_raw_live(self, train_number: str, origin_date: date):
        """Fetch (or read from the shared live cache) the raw RailRadar `trains/{no}/live` response."""
        day = origin_date.isoformat()
        key = f"railradar:live:{train_number}:{day}"  # shared across all passengers of the same run
        return await self.fetcher.get(
            key,
            self._ttl_for,
            lambda: self._request(f"trains/{train_number}/live?date={day}"),
            source="railradar",
            entity_id=f"{train_number}:{day}",
        )

    async def get_run_status(self, train_number: str, origin_date: date, replay: ReplayHint | None = None):
        if self.parser is None:
            raise MappingUnverified(
                "Live railway response mapping is not verified yet (no recorded provider fixture). "
                "No request was made."
            )
        result = await self.get_raw_live(train_number, origin_date)
        if isinstance(result.value, dict) and result.value.get(NOT_FOUND_SENTINEL_KEY):
            if result.freshness == "stale":
                raise ProviderUnavailable("Railway provider temporarily unavailable.")
            raise ProviderNotFound("Train or run not found at the provider.")
        status = self.parser(result.value, train_number, origin_date)
        return Sourced(
            status,
            Provenance("live", "railradar", result.freshness, result.fetched_at, result.expires_at, result.warning,
                       result.detail),
        )
