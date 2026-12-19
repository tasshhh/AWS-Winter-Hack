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

from ..cache import CacheRecord, Fence
from ..risk import Notified, apply_alert
from ..schemas import PredictionRequest
from ..timeutil import now_ist
from ..tracking import Begin, TrackingRecord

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

    from botocore.config import Config

    # Short, bounded waits: a stuck database call must not eat the whole 29 s request.
    cfg = Config(connect_timeout=2, read_timeout=4, retries={"max_attempts": 2, "mode": "standard"})
    return boto3.resource("dynamodb", region_name=region, config=cfg).Table(table_name)


def _epoch(value: datetime) -> int:
    return int(value.timestamp())


def _iso(value: datetime) -> str:
    return value.isoformat()


def _ser(values: dict) -> dict:
    """The resource client (table.meta.client) serialises plain Python values itself; this is the identity,
    kept so every transaction item reads uniformly."""
    return values


def _transact(table, items: list) -> bool:
    """Run one all-or-nothing transaction. False if a condition failed (nothing was written); any other
    failure (throttling, validation) is raised, never silently treated as a lost race."""
    client = table.meta.client
    try:
        client.transact_write_items(TransactItems=items)
        return True
    except client.exceptions.TransactionCanceledException as exc:
        reasons = [r.get("Code") for r in exc.response.get("CancellationReasons", [])]
        if "ConditionalCheckFailed" in reasons:
            return False
        raise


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

    async def put(self, record: CacheRecord, fence: Fence | None = None) -> bool:
        """Without a fence: plain write. With one: a single transaction that writes the item only if the fetch
        lock is STILL held by `fence.owner` (and unexpired) and the stored item is not newer. DynamoDB verifies
        ownership inside the same atomic operation as the write, so there is no check-then-write gap."""
        item = self.build_item(record)
        if fence is None:
            await asyncio.to_thread(lambda: self.table.put_item(Item=item))
            return True
        name = self.table.name
        transaction = [
            {"ConditionCheck": {
                "TableName": name, "Key": _ser(DynamoLock._key(fence.lock_key)),
                "ConditionExpression": "#o = :o AND #s = :held AND expires_ms > :now",
                "ExpressionAttributeNames": {"#o": "owner", "#s": "state"},
                "ExpressionAttributeValues": _ser({":o": fence.owner, ":held": "held", ":now": fence.now_ms}),
            }},
            {"Put": {
                "TableName": name, "Item": _ser(item),
                "ConditionExpression": "attribute_not_exists(pk) OR fetched_at <= :f",
                "ExpressionAttributeValues": _ser({":f": item["fetched_at"]}),
            }},
        ]
        return await asyncio.to_thread(lambda: _transact(self.table, transaction))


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
    EventBridge monitor). Sliding expiry: a read extends the session.

    The session item and its ACTIVE index row always change together in ONE transaction:
      * create  = Put session (must not exist) + Put index row;
      * refresh = conditional Update of both, only while the session still exists and is unexpired, so a refresh
                  that raced with a delete or an expiry can never recreate the session;
      * delete  = removes the session first (after which no refresh can succeed), then its index row and alerts.

    Idempotent creation (`Idempotency-Key`), see app/tracking.py for the lifecycle. One IDEM item per key holds
    `state` (creating | active | failed | stopped | finished), the owning `session_id`, a lease and the request.
      * begin   = conditional Put of the IDEM item (claim or takeover): exactly one attempt wins;
      * confirm = ONE transaction: IDEM creating -> active (only if this attempt still owns the key) + the session
                  item + the ACTIVE index row. Until then the session does not exist for refresh or monitoring;
      * fail    = conditional update, touches only the claim this attempt owns, never a session;
      * stop / finish = ONE transaction: IDEM -> stopped/finished + delete session + delete index row, so a stopped
                  journey can never be restarted by a delayed retry.
    """

    def __init__(self, table, clock: Callable[[], datetime] = now_ist, ttl_hours: int = 24, lease_s: int = 90):
        self.table = table
        self.clock = clock
        self.ttl = timedelta(hours=ttl_hours)
        self.lease_s = lease_s

    @staticmethod
    def _meta_key(session_id: str) -> dict:
        return {"pk": f"TRACK#{session_id}", "sk": "META"}

    @staticmethod
    def _idem_key(key: str) -> dict:
        return {"pk": f"IDEM#{key}", "sk": "K"}

    def _meta_item(self, record: TrackingRecord) -> dict:
        item = {**self._meta_key(record.session_id), "data": record.request.model_dump_json(),
                "created_at": _iso(record.created_at), "expires_at": _iso(record.expires_at),
                TTL_ATTRIBUTE: _epoch(record.expires_at)}
        if record.idem_key:
            item["idem_key"] = record.idem_key
        return item

    def _active_item(self, record: TrackingRecord) -> dict:
        return {"pk": "ACTIVE", "sk": record.session_id, "expires_at": _iso(record.expires_at),
                TTL_ATTRIBUTE: _epoch(record.expires_at)}

    def _conflict(self):
        return self.table.meta.client.exceptions.ConditionalCheckFailedException

    # ---- sessions without a key (immediately live) -----------------------------------------------------------
    def _create(self, record: TrackingRecord) -> None:
        name = self.table.name
        ok = _transact(self.table, [
            {"Put": {"TableName": name, "ConditionExpression": "attribute_not_exists(pk)",
                     "Item": _ser(self._meta_item(record))}},
            {"Put": {"TableName": name, "Item": _ser(self._active_item(record))}},
        ])
        if not ok:
            raise RuntimeError("session id collision")

    def create(self, request: PredictionRequest) -> TrackingRecord:
        now = self.clock()
        sid = "trk_" + uuid.uuid4().hex
        record = TrackingRecord(
            sid, request.model_copy(update={"session_id": sid, "tracking_started_at": now}), now, now + self.ttl
        )
        self._create(record)
        return record

    # ---- idempotent creation -------------------------------------------------------------------------------------
    def begin(self, key: str, fingerprint: str, request: PredictionRequest) -> Begin:
        for _ in range(6):
            now = self.clock()
            now_s, now_ms = _epoch(now), _clock_ms(self.clock)
            item = self.table.get_item(Key=self._idem_key(key), ConsistentRead=True).get("Item")
            if item is not None and int(item[TTL_ATTRIBUTE]) > now_s:
                if item["fingerprint"] != fingerprint:
                    return Begin("conflict")
                state, sid = item["state"], item["session_id"]
                if state == "stopped":
                    return Begin("stopped", session_id=sid)
                if state == "finished":
                    return Begin("finished", session_id=sid, request=PredictionRequest.model_validate_json(item["request"]))
                if state == "creating" and int(item["lease_ms"]) > now_ms:
                    return Begin("in_progress", session_id=sid)
                if state == "active":
                    existing = self.get(sid)
                    if existing is not None:
                        return Begin("existing", record=existing)
                # failed, an expired lease, or an active key whose session vanished: take over
            new_sid = "trk_" + uuid.uuid4().hex
            req = request.model_copy(update={"session_id": new_sid, "tracking_started_at": now})
            lease_until = now + timedelta(seconds=self.lease_s)
            new_item = {**self._idem_key(key), "fingerprint": fingerprint, "session_id": new_sid, "state": "creating",
                        "lease_ms": now_ms + self.lease_s * 1000, "request": req.model_dump_json(),
                        "expires_at": _iso(now + self.ttl), TTL_ATTRIBUTE: _epoch(now + self.ttl)}
            kwargs = ({"ConditionExpression": "attribute_not_exists(pk)"} if item is None else {
                "ConditionExpression": "session_id = :sid AND #s = :st",
                "ExpressionAttributeNames": {"#s": "state"},
                "ExpressionAttributeValues": {":sid": item["session_id"], ":st": item["state"]}})
            try:
                self.table.put_item(Item=new_item, **kwargs)
            except self._conflict():
                continue  # somebody else changed the key between our read and our write: look again
            return Begin("created", record=TrackingRecord(new_sid, req, now, lease_until, key, confirmed=False))
        return Begin("in_progress")

    def confirm(self, key: str, session_id: str, record: Optional[TrackingRecord] = None) -> bool:
        """See TrackingStore.confirm. On success the caller's `record` gets the real 24 h expiry."""
        now = self.clock()
        try:
            confirmed = TrackingRecord(session_id, self._pending_request(key, session_id), now, now + self.ttl, key)
        except LookupError:
            return False
        name = self.table.name
        ok = _transact(self.table, [
            {"Update": {"TableName": name, "Key": _ser(self._idem_key(key)),
                        "UpdateExpression": "SET #s = :active, expires_at = :e, #t = :ttl",
                        "ConditionExpression": "session_id = :sid AND #s = :creating",
                        "ExpressionAttributeNames": {"#s": "state", "#t": TTL_ATTRIBUTE},
                        "ExpressionAttributeValues": _ser({":active": "active", ":creating": "creating",
                                                           ":sid": session_id, ":e": _iso(confirmed.expires_at),
                                                           ":ttl": _epoch(confirmed.expires_at)})}},
            {"Put": {"TableName": name, "Item": _ser(self._meta_item(confirmed))}},
            {"Put": {"TableName": name, "Item": _ser(self._active_item(confirmed))}},
        ])
        if ok and record is not None:
            record.confirmed, record.expires_at = True, confirmed.expires_at
        return ok

    def _pending_request(self, key: str, session_id: str) -> PredictionRequest:
        item = self.table.get_item(Key=self._idem_key(key), ConsistentRead=True).get("Item")
        if not item or item["session_id"] != session_id or item["state"] != "creating":
            raise LookupError(key)
        return PredictionRequest.model_validate_json(item["request"])

    def fail(self, key: str, session_id: str) -> None:
        """The first attempt failed. Only the claim this attempt owns is touched; no session exists to remove."""
        try:
            self.table.update_item(
                Key=self._idem_key(key), UpdateExpression="SET #s = :failed",
                ConditionExpression="session_id = :sid AND #s = :creating",
                ExpressionAttributeNames={"#s": "state"},
                ExpressionAttributeValues={":failed": "failed", ":sid": session_id, ":creating": "creating"})
        except self._conflict():
            pass  # a retry already took the key over

    # ---- reading -------------------------------------------------------------------------------------------------
    @staticmethod
    def _load(item: dict, session_id: str) -> TrackingRecord:
        return TrackingRecord(
            session_id, PredictionRequest.model_validate_json(item["data"]),
            datetime.fromisoformat(item["created_at"]), datetime.fromisoformat(item["expires_at"]),
            item.get("idem_key"), monitor_final=bool(item.get("monitor_final", False)),
        )

    def _touch(self, record: TrackingRecord, now: datetime) -> bool:
        """Slide the expiry of an existing, unexpired session (and its idempotency claim). False if it was
        deleted or expired meanwhile."""
        new_expiry = now + self.ttl
        names = {"#t": TTL_ATTRIBUTE}
        values = _ser({":e": _iso(new_expiry), ":ttl": _epoch(new_expiry), ":now": _epoch(now)})
        plain = _ser({":e": _iso(new_expiry), ":ttl": _epoch(new_expiry)})
        name, sid = self.table.name, record.session_id
        update = "SET expires_at = :e, #t = :ttl"
        items = [
            {"Update": {"TableName": name, "Key": _ser(self._meta_key(sid)), "UpdateExpression": update,
                        "ConditionExpression": "attribute_exists(pk) AND #t > :now",
                        "ExpressionAttributeNames": names, "ExpressionAttributeValues": values}},
            {"Update": {"TableName": name, "Key": _ser({"pk": "ACTIVE", "sk": sid}), "UpdateExpression": update,
                        "ConditionExpression": "attribute_exists(pk)", "ExpressionAttributeNames": names,
                        "ExpressionAttributeValues": plain}},
        ]
        if record.idem_key:
            items.append({"Update": {
                "TableName": name, "Key": _ser(self._idem_key(record.idem_key)), "UpdateExpression": update,
                "ConditionExpression": "session_id = :sid", "ExpressionAttributeNames": names,
                "ExpressionAttributeValues": _ser({":e": _iso(new_expiry), ":ttl": _epoch(new_expiry), ":sid": sid})}})
        if _transact(self.table, items):
            record.expires_at = new_expiry
            return True
        return False

    def get(self, session_id: str, touch: bool = True) -> Optional[TrackingRecord]:
        item = self.table.get_item(Key=self._meta_key(session_id), ConsistentRead=True).get("Item")
        if not item:
            return None
        record = self._load(item, session_id)
        now = self.clock()
        if record.expires_at <= now:
            self.delete(session_id)
            return None
        if touch and not self._touch(record, now):
            return None  # deleted or expired while we were reading: never bring it back
        return record

    # ---- ending a session ----------------------------------------------------------------------------------------
    def delete(self, session_id: str) -> bool:
        """Plain removal (internal cleanup). Leaves any idempotency claim alone."""
        existed = self.table.delete_item(
            Key=self._meta_key(session_id), ReturnValues="ALL_OLD"
        ).get("Attributes") is not None
        # The session is gone, so no refresh can succeed any more; now remove what hangs off it.
        for key in ({"pk": "ACTIVE", "sk": session_id}, {"pk": f"TRACK#{session_id}", "sk": "ALERTS"}):
            self.table.delete_item(Key=key)
        return existed

    def _end(self, session_id: str, state: str) -> bool:
        item = self.table.get_item(Key=self._meta_key(session_id), ConsistentRead=True).get("Item")
        key = (item or {}).get("idem_key")
        if key is None:
            return self.delete(session_id)
        name, now = self.table.name, self.clock()
        expiry = now + self.ttl
        ok = _transact(self.table, [
            {"Update": {"TableName": name, "Key": _ser(self._idem_key(key)),
                        "UpdateExpression": "SET #s = :st, expires_at = :e, #t = :ttl",
                        "ConditionExpression": "session_id = :sid",
                        "ExpressionAttributeNames": {"#s": "state", "#t": TTL_ATTRIBUTE},
                        "ExpressionAttributeValues": _ser({":st": state, ":sid": session_id, ":e": _iso(expiry),
                                                           ":ttl": _epoch(expiry)})}},
            {"Delete": {"TableName": name, "Key": _ser(self._meta_key(session_id))}},
            {"Delete": {"TableName": name, "Key": _ser({"pk": "ACTIVE", "sk": session_id})}},
        ])
        if not ok:  # the claim moved on (it expired): still make sure the session itself is gone
            return self.delete(session_id)
        self.table.delete_item(Key={"pk": f"TRACK#{session_id}", "sk": "ALERTS"})
        return True

    def stop(self, session_id: str) -> bool:
        """The passenger stopped tracking. A later retry of the same request must not restart it."""
        return self._end(session_id, "stopped")

    def finish(self, session_id: str) -> bool:
        """The backend closed a finished journey."""
        return self._end(session_id, "finished")

    def mark_monitor_final(self, session_id: str, value: bool = True) -> None:
        """Tell the background monitor to stop re-assessing this session. Never creates or revives a session."""
        try:
            self.table.update_item(
                Key=self._meta_key(session_id), UpdateExpression="SET monitor_final = :v",
                ConditionExpression="attribute_exists(pk)", ExpressionAttributeValues={":v": value})
        except self._conflict():
            pass  # the session was deleted meanwhile: nothing to mark

    def list_active(self) -> list[TrackingRecord]:
        """Live sessions for the background monitor. Does not extend their expiry. An index row whose
        session is gone is skipped and cleaned up rather than trusted."""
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
                elif record is None:
                    self.table.delete_item(Key={"pk": "ACTIVE", "sk": row["sk"]})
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
        prev_raw = data.get("previous")
        prev = (
            Notified(
                level=prev_raw["level"],
                probability=prev_raw.get("probability"),
                margin_min=prev_raw.get("margin_min"),
                probability_kind=prev_raw.get("probability_kind"),
            )
            if prev_raw
            else None
        )
        history = [{**a, "at": datetime.fromisoformat(a["at"])} for a in data.get("history", [])]
        return prev, history, int(item.get("version", 0))

    def history(self, session_id: str) -> list:
        item = self.table.get_item(Key={"pk": f"TRACK#{session_id}", "sk": "ALERTS"}, ConsistentRead=True).get("Item")
        return list(self._decode(item)[1])

    def forget(self, session_id: str) -> None:
        self.table.delete_item(Key={"pk": f"TRACK#{session_id}", "sk": "ALERTS"})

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
                "previous": {
                    "level": new_prev.level,
                    "probability": new_prev.probability,
                    "margin_min": new_prev.margin_min,
                    "probability_kind": new_prev.probability_kind,
                },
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
