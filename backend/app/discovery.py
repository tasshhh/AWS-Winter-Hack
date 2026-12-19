"""Dynamic train discovery and schedule caching.

Lets passengers look up any 5-digit train number inside the owner-approved train-number ranges
(`FOG_ALLOWED_TRAIN_RANGES`) via an explicit `POST /api/v1/trains/lookup` call.

Rules enforced here:
  - Static inventory trains (the 8 recorded trains in `trains.json`, or the 7 demo trains in fixture mode)
    always resolve immediately with zero provider calls, even if outside the configured ranges.
  - Typed numbers outside the approved ranges are rejected BEFORE any provider call with `404 unsupported_train`
    and a clear passenger message naming the supported ranges.
  - Strictly ONE railway call per lookup (no silent retry on another date). The underlying RailRadar call
    uses the shared `railradar:live:<no>:<date>` cache, so an immediate prediction/tracking call for the
    same train and date reuses that response at zero extra quota cost.
  - Discovered schedules are cached in the shared cache backend (`MemoryCache` or DynamoDB) under
    `train:schedule:<no>` for `schedule_ttl_s` (24 h). Read-only resolution (`resolve_known_train`) also
    accepts an expired cached schedule within the 24 h stale grace window so an active sliding tracking
    session does not unexpectedly lose its train schedule mid-journey.
  - Negative results (provider 404 / not found, cancelled with no route, or unusable/empty route) are
    cached per `(train_number, date)` for `negative_lookup_ttl_s` (1 h) under `train:neg:<no>:<date>` so
    repeated lookups for the same non-running date do not drain the 70-call app cap while still allowing
    the passenger to explicitly check a different run date (e.g. weekly/biweekly trains).
  - Transient outages (5xx, 429, network timeout, quota exhausted) are NEVER negative-cached.
  - Read-only checks (`resolve_known_train`) check static inventory + already-cached schedules ONLY and
    never trigger a railway API call.
"""
from __future__ import annotations

import asyncio
import datetime as dt
import logging
from typing import TYPE_CHECKING, Optional

from . import budget
from .cache import CacheRecord
from .config import format_train_ranges, is_train_in_allowed_ranges
from .errors import AppError, NoRouteAvailable, ProviderNotFound, ProviderUnavailable, RunNotAvailable
from .providers.railradar import NOT_FOUND_SENTINEL_KEY
from .providers.railradar_parser import parse_train_schedule
from .registry import Train

if TYPE_CHECKING:
    from .deps import Services

log = logging.getLogger("fogmode.discovery")

DISCOVERED_WARNING = (
    "Schedule was loaded from live railway data and is not independently verified."
)


def _schedule_key(train_number: str) -> str:
    return f"train:schedule:{train_number}"


def _neg_date_key(train_number: str, on_date: dt.date) -> str:
    return f"train:neg:{train_number}:{on_date.isoformat()}"


def _date_in_live_window(on_date: dt.date, today: dt.date) -> bool:
    return today - dt.timedelta(days=2) <= on_date <= today + dt.timedelta(days=1)


def _out_of_range_message(train_number: str, services: "Services") -> str:
    ranges = services.settings.allowed_train_ranges
    if not ranges:
        return f"Train {train_number} is not in the supported set."
    return (
        f"Train {train_number} is outside the supported train-number ranges "
        f"({format_train_ranges(ranges)})."
    )


async def get_cached_train(
    train_number: str,
    services: "Services",
    *,
    allow_stale: bool = False,
) -> Optional[Train]:
    """Read an already-discovered Train from the shared cache backend (zero provider calls).

    When `allow_stale=True`, an expired record still within `fetcher.max_stale_s` (24 h) is accepted so
    an active sliding tracking session does not lose its schedule while refreshes are still running.
    """
    record = await services.fetcher.backend.get(_schedule_key(train_number))
    if record is None:
        return None
    now = services.clock()
    if record.expires_at <= now:
        if not allow_stale or (now - record.expires_at).total_seconds() > services.fetcher.max_stale_s:
            return None
    if not isinstance(record.value, dict):
        return None
    try:
        return Train.from_cache_dict(record.value)
    except (KeyError, TypeError, ValueError) as exc:
        log.warning("Ignoring malformed cached schedule for train %s: %s", train_number, exc)
        return None


async def cache_discovered_train(train: Train, services: "Services") -> None:
    """Persist a discovered Train in the shared cache backend for `schedule_ttl_s`."""
    now = services.clock()
    expires = now + dt.timedelta(seconds=services.settings.schedule_ttl_s)
    record = CacheRecord(
        key=_schedule_key(train.number),
        value=train.to_cache_dict(),
        source=train.schedule_source,
        fetched_at=now,
        expires_at=expires,
        entity_id=train.number,
    )
    await services.fetcher.backend.put(record)


async def _put_negative(
    key: str,
    code: str,
    status_code: int,
    message: str,
    services: "Services",
    entity_id: str,
) -> None:
    now = services.clock()
    expires = now + dt.timedelta(seconds=services.settings.negative_lookup_ttl_s)
    record = CacheRecord(
        key=key,
        value={"code": code, "status_code": status_code, "message": message},
        source="discovery_negative",
        fetched_at=now,
        expires_at=expires,
        entity_id=entity_id,
    )
    await services.fetcher.backend.put(record)


async def _get_negative(key: str, services: "Services") -> Optional[dict]:
    record = await services.fetcher.backend.get(key)
    if record is None or record.expires_at <= services.clock():
        return None
    return record.value if isinstance(record.value, dict) else None


def _raise_negative(neg: dict) -> None:
    code = str(neg.get("code") or "unsupported_train")
    status_code = int(neg.get("status_code") or 404)
    message = str(neg.get("message") or "Train not found.")
    if code == "train_cancelled":
        raise RunNotAvailable(message, reason="cancelled")
    raise AppError(message, code=code, status_code=status_code)


async def resolve_known_train(
    train_number: str,
    services: "Services",
    *,
    allow_stale: bool = False,
) -> Optional[Train]:
    """Return a static inventory train or an already-cached discovered train. Never calls a provider."""
    static = services.registry.get(train_number)
    if static is not None:
        return static
    if services.settings.data_mode == "fixture":
        return None
    return await get_cached_train(train_number, services, allow_stale=allow_stale)


async def lookup_train(
    train_number: str,
    services: "Services",
    query_date: Optional[dt.date] = None,
) -> tuple[Train, bool]:
    """Resolve a train by static inventory, cached discovery, or a single live RailRadar lookup.

    Returns `(train, from_static_inventory)`. Raises `AppError` (404 / 409 / 422 / 503) on failure.
    Never makes more than one railway provider call.
    """
    static = services.registry.get(train_number)
    if static is not None:
        return static, True

    if services.settings.data_mode == "fixture":
        raise AppError(
            f"Train {train_number} is not in the demonstration inventory.",
            code="unsupported_train",
            status_code=404,
        )

    if not is_train_in_allowed_ranges(train_number, services.settings.allowed_train_ranges):
        raise AppError(
            _out_of_range_message(train_number, services),
            code="unsupported_train",
            status_code=404,
        )

    today = services.clock().date()
    on_date = query_date or today
    if query_date is not None and not _date_in_live_window(on_date, today):
        raise AppError(
            "Live running information is only available for journeys from two days ago to tomorrow.",
            code="date_out_of_range",
            status_code=400,
        )

    cached = await get_cached_train(train_number, services)
    if cached is not None:
        return cached, False

    if not _date_in_live_window(on_date, today):
        raise AppError(
            "Live running information is only available for journeys from two days ago to tomorrow.",
            code="date_out_of_range",
            status_code=400,
        )

    # Check per-(train, date) negative cache before spending a provider call.
    neg_day = await _get_negative(_neg_date_key(train_number, on_date), services)
    if neg_day is not None:
        _raise_negative(neg_day)

    get_raw_live = getattr(services.rail, "get_raw_live", None)
    if not callable(get_raw_live):
        raise AppError(
            f"Train {train_number} is not in the supported set.",
            code="unsupported_train",
            status_code=404,
        )

    try:
        raw_res = await asyncio.wait_for(
            get_raw_live(train_number, on_date),
            budget.allowance(services.settings.lookup_budget_s, reserve_s=2.0),
        )
    except asyncio.TimeoutError:
        raise ProviderUnavailable(
            "The railway provider did not answer within the request time budget.",
            code="provider_timeout",
        ) from None
    except ProviderNotFound:
        msg = f"Train {train_number} was not found for {on_date.isoformat()}."
        await _put_negative(
            _neg_date_key(train_number, on_date),
            "unsupported_train",
            404,
            msg,
            services,
            f"{train_number}:{on_date.isoformat()}",
        )
        raise AppError(msg, code="unsupported_train", status_code=404) from None

    if isinstance(raw_res.value, dict) and raw_res.value.get(NOT_FOUND_SENTINEL_KEY):
        if raw_res.freshness == "stale":
            raise ProviderUnavailable("Railway provider temporarily unavailable.")
        msg = f"Train {train_number} was not found for {on_date.isoformat()}."
        await _put_negative(
            _neg_date_key(train_number, on_date),
            "unsupported_train",
            404,
            msg,
            services,
            f"{train_number}:{on_date.isoformat()}",
        )
        raise AppError(msg, code="unsupported_train", status_code=404)

    if raw_res.freshness == "stale":
        # Never treat a stale live fallback (returned after an upstream outage) as a freshly discovered
        # 24 h schedule; report the outage honestly so the passenger can retry later.
        raise ProviderUnavailable("Railway provider temporarily unavailable.")

    try:
        train = parse_train_schedule(raw_res.value, train_number, on_date)
    except RunNotAvailable as exc:
        if exc.reason == "cancelled":
            await _put_negative(
                _neg_date_key(train_number, on_date),
                "train_cancelled",
                409,
                exc.message,
                services,
                f"{train_number}:{on_date.isoformat()}",
            )
        raise
    except NoRouteAvailable:
        msg = (
            f"No usable stop schedule was returned for train {train_number} on {on_date.isoformat()}. "
            "It may not run on this date."
        )
        await _put_negative(
            _neg_date_key(train_number, on_date),
            "unsupported_train",
            404,
            msg,
            services,
            f"{train_number}:{on_date.isoformat()}",
        )
        raise AppError(msg, code="unsupported_train", status_code=404) from None

    await cache_discovered_train(train, services)
    return train, False
