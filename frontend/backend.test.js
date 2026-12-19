import test from "node:test";
import assert from "node:assert/strict";
import { configuration, createBackendApi, JourneyError, mapTrackingRequest, passengerAssessment } from "./src/services/backend.js";
import { activeRecord, createTracker, TRACKING_KEY } from "./src/services/tracking.js";
import { assessment, inventory, request, tracking } from "./test-fixtures/backend.js";

const config = { ...configuration(), mode: "backend" };
const connection = { type: "connection", date: "2026-12-19", time: "16:00", buffer: "45",
  train: "99999", station: "LJN", priority: 2 };
const form = { train: "12004", date: "2026-12-19", from: "NDLS", to: "CNB", commitment: connection };

function harness(overrides = {}) {
  const values = new Map();
  const storage = { getItem: key => values.get(key) || null,
    setItem: (key, value) => values.set(key, value), removeItem: key => values.delete(key) };
  const calls = [];
  let locked = false;
  const locks = { async request(_, options, action) {
    if (locked) return action(null);
    locked = true;
    try { return await action({}); } finally { locked = false; }
  } };
  const api = {
    inventory: async () => { calls.push("inventory"); return inventory(); },
    create: async body => { calls.push("POST"); return tracking(body); },
    refresh: async () => { calls.push("GET"); return tracking(); },
    cancel: async () => { calls.push("DELETE"); },
    ...overrides,
  };
  const tracker = createTracker({ api, config, storage, locks });
  return { tracker, api, storage, locks, calls };
}

test("configuration defaults offline and fixture/live expectation is explicit", () => {
  assert.equal(configuration().mode, "standalone");
  assert.equal(configuration().apiBase, "http://127.0.0.1:8000");
  assert.equal(configuration({ VITE_JOURNEY_MODE: "pretend-live" }).mode, "invalid");
});

test("strict request mapping uses boarding date and station codes, manual connections omit priority", () => {
  assert.deepEqual(mapTrackingRequest(form), { ...request, commitment: {
    type: "connection", date: connection.date, time: connection.time, buffer_minutes: 45,
    connecting_train: "99999", connecting_station: "LJN",
  } });
  assert.deepEqual(mapTrackingRequest({ ...form, commitment: { type: "none" } }), request);
  for (const priority of [1, 5]) {
    assert.deepEqual(mapTrackingRequest({ ...form, commitment: { ...connection, type: "personal", priority } }).commitment,
      { type: "personal", date: connection.date, time: connection.time, buffer_minutes: 45, priority });
  }
  assert.throws(() => mapTrackingRequest({ ...form, commitment: { ...connection, buffer: "" } }), /buffer/);
  assert.throws(() => mapTrackingRequest({ ...form, commitment: { ...connection, station: "Lucknow Junction" } }), /code/);
  assert.throws(() => mapTrackingRequest({ ...form, from: 0 }), /Check/);
  assert.throws(() => mapTrackingRequest({ ...form, date: "2026-02-30" }), /Check/);
});

test("backend inventory keeps mode-specific station identities and does not map list indexes", async () => {
  const api = createBackendApi({ ...config, backendMode: "live" }, async () =>
    new Response(JSON.stringify(inventory("live_baseline"))));
  const data = await api.inventory();
  assert.equal(data.trains[0].stops[3].code, "TDL");
  assert.equal(data.trains[0].stops.at(-1).code, "LJN");
  await assert.rejects(createBackendApi(config, async () =>
    new Response(JSON.stringify(inventory("live_baseline")))).inventory(), /data mode/);
});

test("API sends only exact tracking payload, masks provider errors, and handles DELETE204", async () => {
  const seen = [];
  const api = createBackendApi(config, async (url, options) => {
    seen.push({ url, ...options });
    return options.method === "DELETE" ? new Response(null, { status: 204 }) :
      new Response(JSON.stringify(tracking(JSON.parse(options.body))));
  });
  await api.create(request); await api.cancel("trk_one");
  assert.equal(seen[0].url, "http://127.0.0.1:8000/api/v1/tracking");
  assert.deepEqual(JSON.parse(seen[0].body), request);
  assert.equal(seen[1].method, "DELETE");
  const failing = createBackendApi(config, async () => new Response(JSON.stringify({
    error: { code: "provider_unavailable", message: "SECRET raw trace", details: ["secret"] },
  }), { status: 503 }));
  await assert.rejects(failing.refresh("one"), e => e.status === 503 && !e.message.includes("SECRET"));
});

test("passenger projection strips diagnostics and live percentages, preserves missing and overdue data", () => {
  const body = mapTrackingRequest(form);
  const raw = assessment(body, "live_baseline");
  raw.destination.predicted_arrival = null;
  raw.current.delay_minutes = null;
  raw.predictions[0].state = "overdue";
  const result = passengerAssessment(raw);
  assert.equal(result.destination.predicted_arrival, null);
  assert.equal(result.current.delay_minutes, null);
  assert.equal(result.predictions[0].state, "overdue");
  assert.equal(result.commitment.miss_probability_percent, null);
  assert.equal(result.alerts.new[0].probability, null);
  assert.equal(result.weather.points.length, 0);
  assert.doesNotMatch(JSON.stringify(result), /INTERNAL|risk_basis|debug|thresholds|sigma/);
  assert.equal(passengerAssessment(assessment(body)).commitment.miss_probability_percent, 27);
});

test("create persists safe session; a new controller restores via GET and never replays new alerts", async () => {
  const h = harness();
  const body = mapTrackingRequest(form);
  const first = await h.tracker.start(body);
  assert.equal(first.assessment.alerts.new.length, 1);
  const saved = h.tracker.read();
  assert.equal(saved.assessment.alerts.new.length, 0);
  assert.equal(saved.assessment.alerts.recent.length, 1);
  assert.doesNotMatch(h.storage.getItem(TRACKING_KEY), /INTERNAL/);
  const restored = createTracker({ api: h.api, config, storage: h.storage, locks: h.locks });
  await restored.refresh();
  assert.deepEqual(h.calls, ["inventory", "POST", "GET"]);
  assert.equal(restored.read().request.commitment.connecting_train, "99999");
});

test("only explicit session-not-found404 recreates; transient errors retain last result", async () => {
  const h = harness();
  await h.tracker.start(request);
  const before = h.storage.getItem(TRACKING_KEY);
  h.api.refresh = async () => { throw new JourneyError("unavailable", 503); };
  await assert.rejects(h.tracker.refresh());
  assert.equal(h.storage.getItem(TRACKING_KEY), before);
  h.api.refresh = async () => { throw new JourneyError("unsupported_train", 404); };
  await assert.rejects(h.tracker.refresh());
  assert.equal(h.calls.filter(c => c === "POST").length, 1);
  h.api.refresh = async () => { throw new JourneyError("tracking_session_not_found", 404); };
  await h.tracker.refresh();
  assert.equal(h.calls.filter(c => c === "POST").length, 2);
});

test("replacement requires confirmation and successful cancellation; New Search has no lifecycle side effect", async () => {
  const h = harness();
  await h.tracker.start(request);
  await assert.rejects(h.tracker.start(request), /Confirm replacement/);
  const before = h.storage.getItem(TRACKING_KEY);
  h.api.cancel = async () => { throw new JourneyError("unavailable", 503); };
  await assert.rejects(h.tracker.start(request, true));
  assert.equal(h.storage.getItem(TRACKING_KEY), before);
  assert.equal(h.calls.filter(c => c === "POST").length, 1);
  h.api.cancel = async () => h.calls.push("DELETE");
  await h.tracker.start(request, true);
  assert.deepEqual(h.calls.slice(-3), ["DELETE", "inventory", "POST"]);
  await h.tracker.stop();
  assert.equal(h.tracker.read().status, "stopped");
  assert.ok(h.tracker.read().assessment);
  await h.tracker.refresh();
  assert.equal(h.calls.at(-1), "DELETE");
});

test("ambiguous creation is never retried, including after reload; unsupported sessions are not saved", async () => {
  const h = harness({ create: async () => { throw new JourneyError("unavailable", 503); } });
  await assert.rejects(h.tracker.start(request), /could not be confirmed/);
  assert.equal(h.tracker.read().status, "uncertain");
  await assert.rejects(h.tracker.refresh(), /could not be confirmed/);
  await assert.rejects(h.tracker.start(request, true), /could not be confirmed/);
  const other = harness({ create: async () => ({ ...tracking(), assessment: { ...assessment(), supported: false } }) });
  assert.equal((await other.tracker.start(request)).status, "unsupported");
  assert.equal(other.tracker.read(), null);
  const changed = harness({ refresh: async () => ({ ...tracking(), assessment: { ...assessment(), supported: false } }) });
  await changed.tracker.start(request);
  await changed.tracker.refresh();
  assert.equal(changed.calls.includes("DELETE"), false);
  assert.equal(changed.tracker.read(), null);
});

test("cross-tab lock prevents overlapping creation and two active journeys", async () => {
  let finish;
  const h = harness({ create: () => new Promise(resolve => { finish = resolve; }) });
  const first = h.tracker.start(request);
  await new Promise(resolve => setTimeout(resolve, 0));
  const secondTab = createTracker({ api: h.api, config, storage: h.storage, locks: h.locks });
  await assert.rejects(secondTab.start(request), /in progress/);
  finish(tracking());
  await first;
  await assert.rejects(secondTab.start(request), /Confirm replacement/);
  assert.equal(activeRecord(secondTab.read()), true);
});

test("mode changes retain a cancellation handle without persisting substituted fixture results", async () => {
  const h = harness({ create: async () => tracking(request, "live_baseline") });
  await assert.rejects(h.tracker.start(request), /data mode/);
  assert.equal(h.tracker.read().sessionId, "trk_offline_test");
  assert.equal(h.tracker.read().status, "paused");
  assert.equal(h.tracker.read().assessment, null);
  await h.tracker.stop();
  assert.equal(h.tracker.read().status, "stopped");
});

test("storage failures prevent POST and service changes prevent duplicate sessions", async () => {
  const h = harness();
  h.storage.setItem = () => { throw new Error("full"); };
  await assert.rejects(h.tracker.start(request), /storage/);
  assert.equal(h.calls.includes("POST"), false);
  const other = harness();
  await other.tracker.start(request);
  const moved = createTracker({ api: other.api, config: { ...config, apiBase: "http://localhost:8001" },
    storage: other.storage, locks: other.locks });
  await assert.rejects(moved.start(request, true), /different service/);
});

test("server monitoring alone decides completion; final results never GET, DELETE or recreate", async () => {
  const complete = { ...assessment(), journey_status: "completed" };
  const h = harness({ refresh: async () => ({ ...tracking(), assessment: complete }) });
  await h.tracker.start(request);
  const stillActive = await h.tracker.refresh();
  assert.equal(stillActive.status, "active", "do not infer finality from journey_status");
  h.api.refresh = async () => ({ ...tracking(), assessment: complete,
    monitoring: { state: "final", reason: "journey_completed", session_closed: true } });
  const final = await h.tracker.refresh();
  assert.equal(final.status, "completed");
  assert.equal(h.calls.includes("DELETE"), false);
  assert.equal(h.tracker.read().assessment.journey_status, "completed");
  h.api.refresh = async () => { throw new Error("must not request a closed session"); };
  const restored = createTracker({ api: h.api, config, storage: h.storage, locks: h.locks });
  assert.equal((await restored.refresh()).status, "completed");
  assert.equal(h.calls.filter(c => c === "POST").length, 1);
  const immediate = harness({ create: async () => ({ ...tracking(), assessment: complete,
    monitoring: { state: "final", reason: "journey_completed", session_closed: true } }) });
  assert.equal((await immediate.tracker.start(request)).status, "completed");
  await immediate.tracker.refresh();
  assert.equal(immediate.calls.includes("GET"), false);
});

test("server final_by is retained, uncertain connection stays active until the server ends its window", async () => {
  const body = mapTrackingRequest(form);
  const response = tracking(body);
  response.assessment.journey_status = "completed";
  response.assessment.commitment.risk_level = "unknown";
  response.monitoring = { state: "active", reason: "connection_uncertain",
    final_by: "2026-12-19T17:00:00+05:30", session_closed: false };
  const h = harness({ create: async () => structuredClone(response) });
  await h.tracker.start(body);
  assert.equal(h.tracker.read().status, "active");
  assert.equal(h.tracker.read().monitoring.final_by, response.monitoring.final_by);
  h.api.refresh = async () => ({ ...response,
    monitoring: { ...response.monitoring, state: "final", reason: "monitoring_window_ended", session_closed: true } });
  assert.equal((await h.tracker.refresh()).status, "limit_reached");
  assert.equal(h.tracker.read().assessment.commitment.risk_level, "unknown");
  assert.equal(h.calls.includes("DELETE"), false);
});

test("structured POST503 is safe to retry after confirmed backend cleanup; lost responses are not", async () => {
  const h = harness({ create: async () => { throw new JourneyError("provider_unavailable", 503); } });
  await assert.rejects(h.tracker.start(request), /temporarily unavailable/);
  assert.equal(h.tracker.read(), null);
  h.api.create = async () => tracking();
  assert.equal((await h.tracker.start(request)).status, "active");
  const missing = harness({ create: async () => ({ ...tracking(), monitoring: null }) });
  await assert.rejects(missing.tracker.start(request), /tracking state/);
  assert.equal(missing.tracker.read().sessionId, "trk_offline_test");
  await missing.tracker.stop();
});
