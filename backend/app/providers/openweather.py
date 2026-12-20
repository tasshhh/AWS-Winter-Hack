"""OpenWeather current-conditions provider (live modes). Offline-tested; nothing here runs in fixture mode.

Verified endpoint (the one used in scripts/manual/check_openweather.py): GET https://api.openweathermap.org/data/2.5/weather
with lat, lon, appid, units=metric -> main.temp, visibility (metres), weather[0].main/description.

Rules:
  * a station without known coordinates gets no weather point; nothing is ever guessed or fabricated;
  * one cached lookup per station is shared by every passenger (default 30 minutes);
  * its own monthly self-cap (`weather_monthly_cap`), counted atomically and kept separate from the railway quota;
  * the API key is only ever sent as the request parameter; it never appears in errors, logs or responses;
  * a failure for some stations still returns the others, with a plain-language note; a failure for all raises.
"""
from __future__ import annotations

import asyncio
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx

from ..cache import CachedFetcher
from ..errors import ProviderRateLimited, ProviderUnavailable
from ..quota import QuotaTracker
from .base import Provenance, Sourced, WeatherPoint

BASE_URL = "https://api.openweathermap.org/data/2.5/weather"
COORDS_FILE = Path(__file__).resolve().parents[1] / "data" / "station_coords.json"


def load_station_coords(path: Path = COORDS_FILE) -> dict[str, tuple[float, float]]:
    if not path.is_file():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    return {code: (float(v["lat"]), float(v["lon"])) for code, v in raw.items() if code != "_comment"}


def parse_current(raw: Any, code: str) -> WeatherPoint:
    try:
        weather = raw["weather"][0]
        temp = raw["main"]["temp"]
        sky = weather.get("main") or weather.get("description")
        visibility = raw.get("visibility")
        return WeatherPoint(
            station_code=code,
            sky=str(sky) if sky else None,
            temperature_c=float(temp),
            visibility_m=float(visibility) if visibility is not None else None,
        )
    except (KeyError, IndexError, TypeError, ValueError, AttributeError) as exc:
        raise ProviderUnavailable("Weather response did not match the expected format.") from exc


class OpenWeatherProvider:
    def __init__(
        self,
        api_key: str,
        fetcher: CachedFetcher,
        quota: QuotaTracker,
        coords: dict[str, tuple[float, float]] | None = None,
        ttl_s: int = 1800,
        transport: httpx.AsyncBaseTransport | None = None,
        timeout_s: float = 10.0,
    ):
        self.api_key = api_key
        self.fetcher = fetcher
        self.quota = quota
        self.coords = load_station_coords() if coords is None else coords
        self.ttl_s = ttl_s
        self._transport = transport
        self.timeout_s = timeout_s

    async def _request(self, lat: float, lon: float) -> Any:
        if not self.api_key:
            raise ProviderUnavailable("OPENWEATHER_API_KEY is not configured.")
        period = self.quota.reserve()  # atomic self-cap, before the request is sent
        try:
            async with httpx.AsyncClient(transport=self._transport, timeout=self.timeout_s,
                                         follow_redirects=False) as client:
                response = await client.get(
                    BASE_URL, params={"lat": lat, "lon": lon, "appid": self.api_key, "units": "metric"})
        except (httpx.ConnectError, httpx.ConnectTimeout):
            self.quota.release(period)  # never reached the provider
            raise ProviderUnavailable("Weather provider unreachable.") from None  # `from None`: the URL holds the key
        except httpx.HTTPError:
            raise ProviderUnavailable("Weather provider request failed.") from None
        if response.status_code == 429:
            retry = response.headers.get("Retry-After", "")
            raise ProviderRateLimited("Weather provider rate limit exceeded.",
                                      retry_after_s=float(retry) if retry.isdigit() else None)
        if response.status_code in (401, 403):
            raise ProviderUnavailable("Weather provider rejected the credentials.")
        if response.status_code != 200:
            raise ProviderUnavailable(f"Weather provider returned HTTP {response.status_code}.")
        try:
            return response.json()
        except ValueError:
            raise ProviderUnavailable("Weather provider returned invalid JSON.") from None

    async def _one(self, code: str):
        lat, lon = self.coords[code]
        result = await self.fetcher.get(
            f"openweather:current:{code}", self.ttl_s, lambda: self._request(lat, lon),
            source="openweather", entity_id=code)
        return parse_current(result.value, code), result

    async def get_weather(self, station_codes: list[str]):
        known = [c for c in dict.fromkeys(station_codes) if c in self.coords]
        if not known:
            return Sourced([], Provenance(
                mode="live", source="openweather", freshness="fetched",
                warning="Weather information is not available right now.",
                detail="No station coordinates known for the requested stations."))
        outcomes = await asyncio.gather(*[self._one(c) for c in known], return_exceptions=True)
        points: list[WeatherPoint] = []
        results = []
        failures: list[str] = []
        for code, outcome in zip(known, outcomes):
            if isinstance(outcome, ProviderUnavailable):
                failures.append(f"{code}: {outcome.code}")
            elif isinstance(outcome, BaseException):
                raise outcome
            else:
                points.append(outcome[0])
                results.append(outcome[1])
        if not points:
            raise ProviderUnavailable("Weather is unavailable for every requested station.")
        stale = any(r.freshness == "stale" for r in results)
        fetched = [r.fetched_at for r in results]
        expires = [r.expires_at for r in results]
        partial = len(points) < len(station_codes)
        warning = None
        if failures or stale:
            warning = "Weather information is incomplete or may be out of date."
        elif partial:
            warning = "Weather is not available for some stations."
        detail = "; ".join(failures) if failures else None
        return Sourced(points, Provenance(
            mode="live", source="openweather", freshness="stale" if stale else "fetched",
            fetched_at=min(fetched) if fetched else None, expires_at=min(expires) if expires else None,
            warning=warning, detail=detail))
