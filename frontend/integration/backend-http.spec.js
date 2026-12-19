import test from "node:test";
import assert from "node:assert/strict";
import { createBackendApi, configuration, JourneyError, mapTrackingRequest } from "../src/services/backend.js";
import { createTracker, TRACKING_KEY } from "../src/services/tracking.js";

const config = { ...configuration(), mode: "backend" };
const api = createBackendApi(config);
const body = { train_number: "12004", boarding_date: "2026-12-19",
  boarding_station: "NDLS", destination_station: "CNB", commitment: { type: "none" } };

test.before(async () => {
  const health = await fetch(config.apiBase + "/health").then(r => r.json());
  assert.equal(health.status, "ok");
  assert.equal(health.data_mode, "fixture", "Never run these tests against a live railway provider");
  assert.equal(health.live_railway_configured, false);
});

async function tracked(request, check) {
  const key = crypto.randomUUID();
  const result = await api.create(request, key);
  try { await check(result, key); }
  finally { await api.cancel(result.session_id); }
}

function trackerHarness(overrides = {}) {
  const values = new Map();
  const storage = { getItem: key => values.get(key) || null,
    setItem: (key, value) => values.set(key, value), removeItem: key => values.delete(key) };
  let busy = false;
  const locks = { async request(_, options, action) {
    if (busy) return action(null);
    busy = true;
    try { return await action({}); } finally { busy = false; }
  } };
  const service = { ...api, ...overrides };
  const restore = () => createTracker({ api: service, config, storage, locks });
  return { tracker: restore(), restore, storage, api: service };
}

test("real fixture inventory, train/station search and browser-origin keyed CORS preflight", async () => {
  const list = await api.inventory();
  assert.equal(list.trains.length, 7);
  assert.deepEqual(list.trains.find(t => t.number === "12004").stops.map(s => s.code),
    ["NDLS", "GZB", "ALJN", "CNB", "LKO"]);
  for (const q of ["12004", "Lucknow Shatabdi"]) {
    const found = await fetch(config.apiBase + "/api/v1/trains?q=" + encodeURIComponent(q)).then(r => r.json());
    assert.ok(found.trains.some(t => t.number === "12004"));
  }
  assert.ok((await api.stations("CNB")).some(s => s.code === "CNB"));
  const preflight = await fetch(config.apiBase + "/api/v1/tracking", { method: "OPTIONS",
    headers: { Origin: "http://localhost:5173", "Access-Control-Request-Method": "POST",
      "Access-Control-Request-Headers": "content-type,idempotency-key" } });
  assert.equal(preflight.status, 200);
  assert.equal(preflight.headers.get("access-control-allow-origin"), "http://localhost:5173");
  assert.match(preflight.headers.get("access-control-allow-headers"), /Idempotency-Key/i);
});

test("real create/read/replay/stop: one session, 24h expiry, backend arrival/delay and no commitments", async () => {
  await tracked(body, async (result, key) => {
    assert.equal(result.new_session, true);
    assert.equal(result.replayed, false);
    assert.ok(Date.parse(result.expires_at) - Date.parse(result.created_at) >= 23 * 3600000);
    assert.equal(result.assessment.commitment, null);
    assert.equal(result.assessment.destination.scheduled_arrival, "2026-12-19T14:00:00+05:30");
    assert.equal(result.assessment.destination.predicted_arrival, "2026-12-19T15:00:00+05:30");
    assert.equal(result.assessment.current.delay_minutes, 60);
    assert.equal(result.assessment.refresh_after_seconds, 600);
    assert.equal(result.monitoring.state, "active");
    const replay = await api.create(body, key);
    assert.equal(replay.session_id, result.session_id);
    assert.equal(replay.replayed, true);
    assert.equal(replay.new_session, false);
    assert.equal((await api.refresh(result.session_id)).session_id, result.session_id);
    await api.cancel(result.session_id);
    await assert.rejects(api.create(body, key), e => e.status === 409 && e.code === "tracking_stopped");
  });
});

test("real personal priorities 1-5, all forecast risk levels, alert history and server deduplication", async () => {
  const levels = new Set();
  for (const priority of [1, 2, 3, 4, 5]) {
    for (const time of ["13:00", "15:30", "23:00"]) {
      const request = { ...body, commitment: { type: "personal", date: body.boarding_date,
        time, buffer_minutes: 15, priority } };
      await tracked(request, async (first, key) => {
        const c = first.assessment.commitment;
        assert.equal(c.priority, priority);
        levels.add(c.risk_level);
        assert.equal(first.assessment.destination.predicted_arrival, "2026-12-19T15:00:00+05:30");
        const replay = await api.create(request, key);
        const refreshed = await api.refresh(first.session_id);
        assert.equal(replay.assessment.alerts.new.length, 0);
        assert.equal(refreshed.assessment.alerts.new.length, 0);
        assert.deepEqual(refreshed.assessment.alerts.recent, first.assessment.alerts.recent);
      });
    }
  }
  assert.deepEqual([...levels].sort(), ["critical", "normal", "warning"]);
});

test("real same/different station manual connections use backend priority5 and supplied buffers", async () => {
  for (const [station, buffer] of [["CNB", "15"], ["LJN", "65"]]) {
    const request = mapTrackingRequest({ train: "12004", date: body.boarding_date, from: "NDLS", to: "CNB",
      commitment: { type: "connection", date: body.boarding_date, time: "16:00",
        train: "99999", station, buffer, priority: 1 } });
    assert.equal("priority" in request.commitment, false);
    await tracked(request, async result => {
      assert.equal(result.assessment.commitment.priority, 5);
      assert.equal(result.assessment.commitment.buffer_minutes, Number(buffer));
      assert.equal(result.assessment.commitment.connection.train_number, "99999");
      assert.equal(result.assessment.commitment.connection.boarding_station_text, station);
      assert.ok(["normal", "warning", "critical", "unknown"].includes(result.assessment.commitment.risk_level));
    });
  }
});

test("real overnight boarding date resolves to previous-day origin", async () => {
  await tracked({ ...body, train_number: "12230", boarding_station: "MB", destination_station: "LKO" }, async result => {
    assert.equal(result.assessment.boarding_date, "2026-12-19");
    assert.equal(result.assessment.origin_date, "2026-12-18");
    assert.match(result.assessment.destination.scheduled_arrival, /^2026-12-19T/);
  });
});

test("real key conflict, invalid request422 and unsupported journey200", async () => {
  await tracked(body, async (_, key) => {
    await assert.rejects(api.create({ ...body, destination_station: "LKO" }, key),
      e => e.status === 409 && e.code === "idempotency_key_conflict");
  });
  await assert.rejects(api.create({ ...body, boarding_station: 0 }, crypto.randomUUID()),
    e => e.status === 422 && e.code === "invalid_request");
  const unsupported = await api.create({ ...body, destination_station: "ZZZ" }, crypto.randomUUID());
  assert.equal(unsupported.assessment.supported, false);
  assert.equal(unsupported.monitoring.session_closed, true);
  await assert.rejects(api.refresh(unsupported.session_id), e => e.code === "tracking_session_not_found");
});

test("real POST followed by injected lost response: persisted operation restores same session", async () => {
  let accepted;
  let firstKey;
  const h = trackerHarness({ create: async (request, key) => {
    assert.equal(h.tracker.read().idempotencyKey, key, "persist before real HTTP");
    firstKey = key;
    accepted = await api.create(request, key);
    throw new JourneyError("unavailable");
  } });
  await assert.rejects(h.tracker.start(body), e => e.code === "retry_tracking");
  try {
    h.api.create = async (request, key) => {
      assert.equal(key, firstKey);
      return api.create(request, key);
    };
    const restored = await h.restore().refresh();
    assert.equal(restored.sessionId, accepted.session_id);
    assert.equal(restored.idempotencyKey, firstKey);
    assert.equal(restored.status, "active");
    assert.doesNotMatch(h.storage.getItem(TRACKING_KEY), /debug|diagnostics|model_version/);
    const again = await h.restore().refresh();
    assert.equal(again.sessionId, accepted.session_id);
  } finally { await api.cancel(accepted.session_id); }
});

test("real externally stopped session is recovered as stopped, not automatically restarted", async () => {
  const h = trackerHarness();
  const first = await h.tracker.start(body);
  await api.cancel(first.sessionId);
  const result = await h.restore().refresh();
  assert.equal(result.status, "stopped");
  assert.equal(result.idempotencyKey, first.idempotencyKey);
});

test("real DELETE followed by lost response preserves stop intent; replacement uses a fresh operation", async () => {
  const h = trackerHarness();
  const first = await h.tracker.start(body);
  h.api.cancel = async id => { await api.cancel(id); throw new JourneyError("unavailable"); };
  await assert.rejects(h.tracker.stop());
  h.api.cancel = api.cancel;
  assert.equal((await h.restore().refresh()).status, "stopped");
  const next = await h.tracker.start({ ...body, destination_station: "LKO" });
  try {
    assert.notEqual(next.idempotencyKey, first.idempotencyKey);
    assert.notEqual(next.sessionId, first.sessionId);
    await assert.rejects(api.create(body, first.idempotencyKey), e => e.code === "tracking_stopped");
  } finally { await h.tracker.stop(); }
});
