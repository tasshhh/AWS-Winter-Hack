"""DynamoDB-backed state (single table). Drop-in replacements for the in-memory stores.

One table, string keys `pk` / `sk`, TTL attribute `ttl` (epoch seconds). Items:

  pk=TRACK#<id>   sk=META     data=<PredictionRequest json>, created_at, expires_at
  pk=TRACK#<id>   sk=ALERTS   data=<previous + history json>, version
  pk=ACTIVE       sk=<id>     expires_at          (index of live sessions for the 10-minute monitor)
  pk=CACHE#<key>  sk=V        data=<gzip(provider json)> (Binary), source, fetched_at, expires_at, entity_id
  pk=LOCK#<key>   sk=L        owner, state (held|failed), expires_ms   (short-lived fetch lock)
  pk=QUOTA#<period start> sk=COUNT  used          (billing-period request counter, atomic, shared)

Payloads are JSON text or gzip-compressed JSON (the boto3 resource rejects Python floats).
Expiry is always checked in code; DynamoDB TTL deletion is asynchronous and only cleans up.
"""
from __future__ import annotations

import asyncio
import gzip
import json
import uuid
from datetime import datetime, timedelta
from typing import Callable, Optional

from ..cache import CacheRecord
from ..risk import Notified, apply_alert
from ..schemas import PredictionRequest
from ..timeutil import now_ist
from ..tracking import TrackingRecord

TTL_ATTRIBUTE = "ttl"
# Provisioned 10/10 stays inside the always-free allowance (25 RCU / 25 WCU, 25 GB); sizing: docs/DYNAMODB_CAPACITY.md.
TABLE_SPEC = {
    "KeySchema": [{"AttributeName": "pk", "KeyType": "HASH"}, {"AttributeName": "sk", "KeyType": "RANGE"}],
    "AttributeDefinitions": [
        {"AttributeName": "pk", "AttributeType": "S"},
        {"AttributeName": "sk", "AttributeType": "S"},
    ],
    "BillingMode": "PROVISIONED",
    "ProvisionedThroughput": {"ReadCapacityUnits": 10, "WriteCapacityUnits": 10},
}


def get_table(table_name: str, region: str):
    import boto3  # imported lazily so memory mode needs no AWS libraries at runtime

    return boto3.resource("dynamodb", region_name=region).Table(table_name)


def _epoch(value: datetime) -> int:
    return int(value.timestamp())


def _iso(value: datetime) -> str:
    return value.isoformat()


def _clock_ms(clock: Callable[[], datetime]) -> int:
    return int(clock().timestamp() * 1000)


def item_size_bytes(item: dict) -> int:
    """DynamoDB item size as billed: attribute names plus values (strings and binary by byte length,
    numbers conservatively at their maximum of 21 bytes). Used to verify capacity against real payloads."""
    total = 0
    for name, value in item.items():
        total += len(name.encode("utf-8"))
        if isinstance(value, bool):
            total += 1
        elif isinstance(value, (int, float)):
            total += 21
        elif isinstance(value, str):
            total += len(value.encode("utf-8"))
        else:
            total += len(bytes(getattr(value, "value", value)))
    return total


def write_units(size_bytes: int) -> int:
    return max(1, -(-size_bytes // 1024))  # 1 WCU per started KB


def read_units(size_bytes: int, strong: bool = True) -> float:
    units = max(1, -(-size_bytes // 4096))  # 1 RCU (strong) per started 4 KB; half that if eventually consistent
    return float(units) if strong else units / 2


def _encode(value) -> bytes:
    return gzip.compress(json.dumps(value, separators=(",", ":")).encode("utf-8"), compresslevel=6, mtime=0)


def _decode(blob) -> object:
    raw = bytes(getattr(blob, "value", blob))
    return json.loads(gzip.decompress(raw).decode("utf-8"))


class DynamoCacheBackend:
    """CacheBackend (async protocol) on DynamoDB. The provider JSON (~33 KB) is gzip-compressed to a few KB
    so each write costs a handful of write units, not 33. Expired records are kept 24 h so the stale-fallback
    path keeps working when the provider is down."""

    STALE_GRACE = timedelta(hours=24)

    def __init__(self, table):
        self.table = table

    @staticmethod
    def build_item(record: CacheRecord) -> dict:
        return {
            "pk": f"CACHE#{record.key}", "sk": "V",
            "data": _encode(record.value), "source": record.source,
            "fetched_at": _iso(record.fetched_at), "expires_at": _iso(record.expires_at),
            "entity_id": record.entity_id, TTL_ATTRIBUTE: _epoch(record.expires_at + DynamoCacheBackend.STALE_GRACE),
        }

    async def get(self, key: str) -> Optional[CacheRecord]:
        item = await asyncio.to_thread(
            lambda: self.table.get_item(Key={"pk": f"CACHE#{key}", "sk": "V"}).get("Item")
        )
        if not item:
            return None
        return CacheRecord(
            key=key,
            value=_decode(item["data"]),
            source=item["source"],
            fetched_at=datetime.fromisoformat(item["fetched_at"]),
            expires_at=datetime.fromisoformat(item["expires_at"]),
            entity_id=item.get("entity_id", ""),
        )

    async def put(self, record: CacheRecord) -> None:
        item = self.build_item(record)
        await asyncio.to_thread(lambda: self.table.put_item(Item=item))


class DynamoLock:
    """Distributed fetch lock (LockBackend). One small item per key, acquired with a conditional write:
    it succeeds only when no item exists or the existing one has expired, so exactly one of several
    simultaneous Lambda instances wins. Expiry is checked against the clock in the condition itself, so a
    crashed owner is replaced after the TTL without waiting for DynamoDB's (lazy) TTL deletion."""

    def __init__(self, table, clock: Callable[[], datetime] = now_ist):
        self.table = table
        self.clock = clock

    @staticmethod
    def _key(key: str) -> dict:
        return {"pk": f"LOCK#{key}", "sk": "L"}

    def _conflict(self):
        return self.table.meta.client.exceptions.ConditionalCheckFailedException

    async def acquire(self, key: str, owner: str, ttl_s: float) -> bool:
        now = _clock_ms(self.clock)

        def go() -> bool:
            try:
                self.table.put_item(
                    Item={**self._key(key), "owner": owner, "state": "held", "expires_ms": now + int(ttl_s * 1000),
                          TTL_ATTRIBUTE: now // 1000 + int(ttl_s) + 3600},
                    ConditionExpression="attribute_not_exists(pk) OR expires_ms <= :now",
                    ExpressionAttributeValues={":now": now},
                )
                return True
            except self._conflict():
                return False

        return await asyncio.to_thread(go)

    async def release(self, key: str, owner: str) -> None:
        def go() -> None:
            try:
                self.table.delete_item(
                    Key=self._key(key), ConditionExpression="#o = :o",
                    ExpressionAttributeNames={"#o": "owner"}, ExpressionAttributeValues={":o": owner},
                )
            except self._conflict():
                pass  # we no longer own it (it expired and someone else took over): leave theirs alone

        await asyncio.to_thread(go)

    async def fail(self, key: str, owner: str, cooldown_s: float) -> None:
        now = _clock_ms(self.clock)

        def go() -> None:
            try:
                self.table.update_item(
                    Key=self._key(key), UpdateExpression="SET #s = :f, expires_ms = :e",
                    ConditionExpression="#o = :o",
                    ExpressionAttributeNames={"#s": "state", "#o": "owner"},
                    ExpressionAttributeValues={":f": "failed", ":e": now + int(cooldown_s * 1000), ":o": owner},
                )
            except self._conflict():
                pass

        await asyncio.to_thread(go)

    async def state(self, key: str) -> Optional[str]:
        now = _clock_ms(self.clock)
        item = await asyncio.to_thread(lambda: self.table.get_item(Key=self._key(key), ConsistentRead=True).get("Item"))
        if item and int(item["expires_ms"]) > now:
            return item["state"]
        return None


class DynamoQuotaStore:
    """Railway request counter per billing period. Every change is a single conditional DynamoDB update,
    so simultaneous Lambda instances can neither lose an increment nor jointly overshoot the limit."""

    def __init__(self, table):
        self.table = table

    @staticmethod
    def _key(period: str) -> dict:
        return {"pk": f"QUOTA#{period}", "sk": "COUNT"}

    def _conflict(self):
        return self.table.meta.client.exceptions.ConditionalCheckFailedException

    def get_used(self, period: str) -> int:
        item = self.table.get_item(Key=self._key(period), ConsistentRead=True).get("Item")
        return int(item["used"]) if item else 0

    def reserve(self, period: str, limit: int, expires_at: int) -> Optional[int]:
        if limit <= 0:
            return None
        try:
            return int(self.table.update_item(
                Key=self._key(period), UpdateExpression="ADD used :one SET #t = :ttl",
                ConditionExpression="attribute_not_exists(used) OR used < :limit",
                ExpressionAttributeNames={"#t": TTL_ATTRIBUTE},
                ExpressionAttributeValues={":one": 1, ":limit": limit, ":ttl": expires_at}, ReturnValues="UPDATED_NEW",
            )["Attributes"]["used"])
        except self._conflict():
            return None

    def release(self, period: str) -> None:
        try:
            self.table.update_item(
                Key=self._key(period), UpdateExpression="ADD used :minus", ConditionExpression="used > :zero",
                ExpressionAttributeValues={":minus": -1, ":zero": 0},
            )
        except self._conflict():
            pass

    def raise_to(self, period: str, value: int, expires_at: int) -> int:
        """SET used = value only if that is higher than what is stored (or nothing is stored yet)."""
        try:
            self.table.update_item(
                Key=self._key(period), UpdateExpression="SET used = :v, #t = :ttl",
                ConditionExpression="attribute_not_exists(used) OR used < :v",
                ExpressionAttributeNames={"#t": TTL_ATTRIBUTE},
                ExpressionAttributeValues={":v": value, ":ttl": expires_at},
            )
            return value
        except self._conflict():
            return self.get_used(period)

class DynamoTrackingStore:
    """Tracking sessions (the validated request, re-assessed every 10 minutes by the frontend or by the
    EventBridge monitor). Sliding expiry: every read extends the session."""

    def __init__(self, table, clock: Callable[[], datetime] = now_ist, ttl_hours: int = 24):
        self.table = table
        self.clock = clock
        self.ttl = timedelta(hours=ttl_hours)

    def _put(self, record: TrackingRecord) -> None:
        ttl = _epoch(record.expires_at)
        self.table.put_item(Item={
            "pk": f"TRACK#{record.session_id}", "sk": "META", "data": record.request.model_dump_json(),
            "created_at": _iso(record.created_at), "expires_at": _iso(record.expires_at), TTL_ATTRIBUTE: ttl,
        })
        self.table.put_item(Item={
            "pk": "ACTIVE", "sk": record.session_id, "expires_at": _iso(record.expires_at), TTL_ATTRIBUTE: ttl,
        })

    def create(self, request: PredictionRequest) -> TrackingRecord:
        now = self.clock()
        sid = "trk_" + uuid.uuid4().hex
        record = TrackingRecord(
            sid, request.model_copy(update={"session_id": sid, "tracking_started_at": now}), now, now + self.ttl
        )
        self._put(record)
        return record

    @staticmethod
    def _load(item: dict, session_id: str) -> TrackingRecord:
        return TrackingRecord(
            session_id, PredictionRequest.model_validate_json(item["data"]),
            datetime.fromisoformat(item["created_at"]), datetime.fromisoformat(item["expires_at"]),
        )

    def get(self, session_id: str, touch: bool = True) -> Optional[TrackingRecord]:
        item = self.table.get_item(Key={"pk": f"TRACK#{session_id}", "sk": "META"}, ConsistentRead=True).get("Item")
        if not item:
            return None
        record = self._load(item, session_id)
        now = self.clock()
        if record.expires_at <= now:
            self.delete(session_id)
            return None
        if touch:
            record.expires_at = now + self.ttl
            self._put(record)
        return record

    def delete(self, session_id: str) -> bool:
        existed = "Item" in self.table.get_item(Key={"pk": f"TRACK#{session_id}", "sk": "META"})
        for key in ({"pk": f"TRACK#{session_id}", "sk": "META"}, {"pk": f"TRACK#{session_id}", "sk": "ALERTS"},
                    {"pk": "ACTIVE", "sk": session_id}):
            self.table.delete_item(Key=key)
        return existed

    def list_active(self) -> list[TrackingRecord]:
        """Live sessions for the background monitor. Does not extend their expiry."""
        out, now, start = [], self.clock(), None
        while True:
            kwargs = {"KeyConditionExpression": "pk = :p", "ExpressionAttributeValues": {":p": "ACTIVE"}}
            if start:
                kwargs["ExclusiveStartKey"] = start
            page = self.table.query(**kwargs)
            for row in page["Items"]:
                record = self.get(row["sk"], touch=False)
                if record is not None and record.expires_at > now:
                    out.append(record)
            start = page.get("LastEvaluatedKey")
            if not start:
                return out


class DynamoAlertStore:
    """Per-session alert de-duplication state with optimistic concurrency, because the in-app refresh and
    the background monitor can evaluate the same session at the same moment."""

    def __init__(self, table, keep: int = 5, margin_step_min: float = 15.0, ttl_hours: int = 48):
        self.table = table
        self.keep = keep
        self.margin_step_min = margin_step_min
        self.ttl = timedelta(hours=ttl_hours)

    @staticmethod
    def _decode(item: Optional[dict]):
        if not item:
            return None, [], 0
        data = json.loads(item["data"])
        prev = Notified(**data["previous"]) if data.get("previous") else None
        history = [{**a, "at": datetime.fromisoformat(a["at"])} for a in data.get("history", [])]
        return prev, history, int(item.get("version", 0))

    def evaluate(self, session_id: str, current: Notified, message: str, at: datetime):
        key = {"pk": f"TRACK#{session_id}", "sk": "ALERTS"}
        conflict = self.table.meta.client.exceptions.ConditionalCheckFailedException
        history: list = []
        for _ in range(5):
            prev, history, version = self._decode(self.table.get_item(Key=key, ConsistentRead=True).get("Item"))
            new_prev, new_history, new = apply_alert(prev, history, current, message, at, self.keep, self.margin_step_min)
            if not new and new_prev is prev:
                return [], list(history)
            body = json.dumps({
                "previous": {"level": new_prev.level, "probability": new_prev.probability, "margin_min": new_prev.margin_min},
                "history": [{**a, "at": _iso(a["at"])} for a in new_history],
            })
            try:
                self.table.put_item(
                    Item={**key, "data": body, "version": version + 1, TTL_ATTRIBUTE: _epoch(at + self.ttl)},
                    ConditionExpression="attribute_not_exists(pk) OR version = :v",
                    ExpressionAttributeValues={":v": version},
                )
                return new, list(new_history)
            except conflict:
                continue  # another writer got there first: re-read and re-evaluate against their result
        return [], list(history)
