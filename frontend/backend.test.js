import test from "node:test";
import assert from "node:assert/strict";
import { configuration, createBackendApi, downstreamDestinations, istToday, JourneyError, liveBoardingWindow,
  lookupTrain, mapTrackingRequest, passengerAssessment, validateSelection } from "./src/services/backend.js";
import { activeRecord, createTracker, TRACKING_KEY } from "./src/services/tracking.js";
import { assessment, inventory, request, tracking } from "./test-fixtures/backend.js";
import { liveInventory } from "./test-fixtures/live-inventory.js";
import { lookupSchedule } from "./test-fixtures/lookup.js";

test("lookup sends one unkeyed POST without a date and normalizes the ordered discovered route", async () => {
  const calls = [];
  const raw = lookupSchedule();
  const api = createBackendApi({ ...config, backendMode: "live" }, async (url, options) => {
    calls.push({ url, ...options });
    return Response.json(raw);
  });
  const found = await api.lookup("12309");
  assert.equal(calls.length, 1);
  assert.equal(calls[0].url, config.apiBase + "/api/v1/trains/lookup");
  assert.equal(calls[0].method, "POST");
  assert.deepEqual(JSON.parse(calls[0].body), { train_number: "12309" });
  assert.deepEqual(calls[0].headers, { "Content-Type": "application/json" });
  assert.deepEqual(found.stops, raw.stops.map(s => ({ ...s.station,
    coverage: s.coverage, boarding_day_offset: s.boarding_day_offset })));
  assert.equal(downstreamDestinations(found.stops, found.stops[0].code).at(-1).coverage, "terminal_carry_forward");
});

test("invalid lookup syntax and fixture/standalone modes never call the network", async () => {
  let calls = 0;
  const fetcher = () => { calls++; throw new Error("must not fetch"); };
  for (const number of ["", "1234", "123456", "12a09", "12309 ", "１２３０９"]) {
    await assert.rejects(createBackendApi({ ...config, backendMode: "live" }, fetcher).lookup(number),
      e => e.code === "invalid_request");
  }
  for (const c of [config, { ...config, mode: "standalone", backendMode: "live" }]) {
    await assert.rejects(createBackendApi(c, fetcher).lookup("12309"));
  }
  assert.equal(calls, 0);
});

test("malformed lookup metadata never fabricates a train or route", () => {
  const mutations = [raw => { raw.train.number = "12310"; }, raw => { raw.train.name = ""; },
    raw => { raw.stops = []; }, raw => { delete raw.stops[0].station.name; },
    raw => { delete raw.stops[0].boarding_day_offset; }, raw => { raw.stops[0].boarding_day_offset = -1; },
    raw => { delete raw.stops[0].coverage; }, raw => { raw.stops[0].coverage = "unknown"; },
    raw => { raw.stops[1].station = raw.stops[0].station; }, raw => { raw.train.stops++; },
    raw => { raw.train.origin = { code: "WRONG", name: "Wrong station" }; }];
  for (const mutate of mutations) {
    const raw = lookupSchedule();
    mutate(raw);
    assert.throws(() => lookupTrain(raw, "12309"), e => e.code === "malformed");
  }
  for (const raw of [null, {}, { train: {} }]) assert.throws(() => lookupTrain(raw, "12309"), /incomplete/);
});

test("lookup errors and lost responses have safe copy and are never retried", async () => {
  for (const [status, code] of [[404, "unsupported_train"], [409, "train_cancelled"], [400, "date_out_of_range"],
    [422, "invalid_request"], [503, "provider_unavailable"], [503, "provider_timeout"],
    [503, "provider_rate_limited"], [503, "quota_exhausted"], [502, "unknown"], [0, "network"]]) {
    let calls = 0;
    const api = createBackendApi({ ...config, backendMode: "live" }, async () => {
      calls++;
      if (!status) throw new TypeError("INTERNAL lost response");
      return Response.json({ error: { code, message: "INTERNAL secret" } }, { status });
    });
    await assert.rejects(api.lookup("12309"), error => {
      assert.doesNotMatch(error.message, /INTERNAL|quota|provider|model/i);
      return true;
    });
    assert.equal(calls, 1);
  }
});

test("lookup timeout and unmount abort cancel transport without retry", async t => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  for (const external of [false, true]) {
    let calls = 0;
    const controller = new AbortController();
    const api = createBackendApi({ ...config, backendMode: "live" }, async (_, options) => {
      calls++;
      return new Promise((_, reject) => options.signal.addEventListener("abort", () => reject(new Error("aborted"))));
    });
    const rejected = assert.rejects(api.lookup("12309", controller.signal), /not retried/);
    if (external) controller.abort();
    else t.mock.timers.tick(35000);
    await rejected;
    t.mock.timers.tick(120000);
    assert.equal(calls, 1);
  }
});

const config = { ...configuration(), mode: "backend" };
const connection = { type: "connection", date: "2026-12-19", time: "16:00", buffer: "45",
  train: "99999", station: "LJN", priority: 2 };
const form = { train: "12004", date: "2026-12-19", from: "NDLS", to: "CNB", commitment: connection };

test("all eight actual live routes retain every coverage value and ordered downstream defaults", async () => {
  const raw = liveInventory();
  const data = await createBackendApi({ ...config, backendMode: "live" }, async () =>
    new Response(JSON.stringify(raw))).inventory();
  assert.deepEqual(data.trains.map(t => t.number).sort(),
    ["12004", "12003", "12398", "12454", "12420", "12302", "12034", "12419"].sort());
  for (const train of data.trains) {
    assert.deepEqual(train.stops.map(s => s.coverage), raw.stops[train.number].map(s => s.coverage));
    for (const [index, from] of train.stops.entries()) {
      const choices = downstreamDestinations(train.stops, from.code);
      assert.deepEqual(choices, train.stops.slice(index + 1).filter(s => s.coverage !== "none"));
      for (const to of choices) validateSelection(train, from.code, to.code, "2026-12-19", false);
      assert.throws(() => validateSelection(train, from.code, from.code, "2026-12-19", false), /supported/);
    }
    if (["12398", "12454", "12302"].includes(train.number)) {
      assert.equal(train.stops.at(-1).coverage, "none");
      assert.notEqual(downstreamDestinations(train.stops, train.stops[0].code).at(-1).code, train.stops.at(-1).code);
    }
  }
  assert.equal(data.trains.find(t => t.number === "12004").stops.at(-1).code, "LJN");
  assert.equal(data.trains.find(t => t.number === "12419").stops[0].code, "LKO");
});

test("unknown or missing coverage never guesses eligibility; none still permits boarding", () => {
  const train = { stops: [
    { code: "A", coverage: "none" }, { code: "B" }, { code: "C", coverage: "future" },
    { code: "D", coverage: "baseline_only" }, { code: "E", coverage: "terminal_carry_forward" },
  ] };
  assert.deepEqual(downstreamDestinations(train.stops, "A").map(s => s.code), ["D", "E"]);
  validateSelection(train, "A", "E", "2026-12-19", false);
  assert.throws(() => validateSelection(train, "A", "B", "2026-12-19", false), /supported/);
  assert.deepEqual(downstreamDestinations(train.stops, "missing"), []);
  assert.deepEqual(downstreamDestinations(train.stops, "E"), []);
});

test("live date bounds use IST rollover and departure-day offset, never arrival-day offset", () => {
  const now = Date.parse("2026-12-19T18:29:59Z");
  const stop = { code: "A", coverage: "none", boarding_day_offset: 1, day_offset: 0 };
  assert.equal(istToday(now), "2026-12-19");
  assert.equal(istToday(now + 1000), "2026-12-20");
  assert.deepEqual(liveBoardingWindow(stop, now), { min: "2026-12-18", max: "2026-12-21" });
  const train = { stops: [stop, { code: "B", coverage: "ml" }] };
  for (const date of ["2026-12-18", "2026-12-21"]) validateSelection(train, "A", "B", date, true, now);
  for (const date of ["2026-12-17", "2026-12-22"]) {
    assert.throws(() => validateSelection(train, "A", "B", date, true, now), e => e.code === "date_out_of_range");
    validateSelection(train, "A", "B", date, false, now);
  }
  assert.throws(() => validateSelection(train, "A", "B", "2026-12-18", true, now + 1000), /boarding date/);
  delete stop.boarding_day_offset;
  assert.equal(liveBoardingWindow(stop, now), null);
  assert.throws(() => validateSelection(train, "A", "B", "2026-12-19", true, now), /Reload/);
});

test("structured train/date rejections clear initial operations only; refresh retains cancellation handle", async () => {
  for (const [code, status] of [["train_cancelled", 409], ["train_not_started", 409], ["date_out_of_range", 422]]) {
    const h = harness();
    let posts = 0;
    let oldKey;
    const failing = createBackendApi(config, async () => new Response(JSON.stringify({ error: { code } }), { status }));
    h.api.create = async (body, key) => { posts++; oldKey = key; return failing.create(body, key); };
    await assert.rejects(h.tracker.start(request), e => e.code === code);
    assert.equal(posts, 1);
    assert.equal(h.tracker.read(), null);
    h.api.create = async (body, key) => { assert.notEqual(key, oldKey); return tracking(body); };
    await h.tracker.start(request);
    const sessionId = h.tracker.read().sessionId;
    h.api.refresh = failing.refresh;
    await assert.rejects(h.tracker.refresh(), e => e.code === code);
    assert.equal(h.tracker.read().sessionId, sessionId);
    assert.equal(h.tracker.read().status, "paused");
    await h.tracker.stop();
    assert.equal(h.calls.at(-1), "DELETE");
  }
});

test("HTTP200 unsupported date response closes both initial and refreshed tracking without DELETE", async () => {
  const response = { ...tracking(), assessment: { ...assessment(), supported: false,
    unsupported_reason: { code: "date_out_of_range", message: "INTERNAL" } },
  monitoring: { state: "final", reason: "unsupported", session_closed: true } };
  for (const refresh of [false, true]) {
    const h = harness();
    if (refresh) { await h.tracker.start(request); h.api.refresh = async () => response; }
    else h.api.create = async () => response;
    const result = await (refresh ? h.tracker.refresh() : h.tracker.start(request));
    assert.equal(result.assessment.dateOutOfRange, true);
    assert.equal(h.tracker.read(), null);
    assert.equal(h.calls.includes("DELETE"), false);
  }
});

test("non-contract gateway503/504 remain ambiguous and preserve immutable same-key recovery", async () => {
  for (const [status, body] of [[503, '{"message":"Service Unavailable"}'], [504, "Gateway timeout"]]) {
    const api = createBackendApi(config, async () => new Response(body, { status }));
    const h = harness({ create: api.create });
    await assert.rejects(h.tracker.start(request), e => e.code === "retry_tracking");
    const saved = h.tracker.read();
    assert.equal(saved.status, "uncertain");
    h.api.create = async (body, key) => {
      assert.deepEqual(body, request); assert.equal(key, saved.idempotencyKey); return tracking(body);
    };
    await h.tracker.refresh();
  }
});

test("a definitive error during lost-response replay cannot prove the original session was never created", async () => {
  const h = harness({ create: async () => { throw new JourneyError("unavailable", 504); } });
  await assert.rejects(h.tracker.start(request));
  const key = h.tracker.read().idempotencyKey;
  h.api.create = async () => { throw new JourneyError("train_cancelled", 409); };
  await assert.rejects(h.tracker.refresh(), e => e.code === "train_cancelled");
  assert.equal(h.tracker.read().status, "uncertain");
  assert.equal(h.tracker.read().idempotencyKey, key);
  await assert.rejects(h.tracker.start(request), /Confirm replacement/);
  await assert.rejects(h.tracker.stop(), e => e.code === "train_cancelled");
  assert.equal(h.tracker.read().stopRequested, true);
  h.api.create = async (body, retryKey) => { assert.equal(retryKey, key); return tracking(body); };
  await h.tracker.refresh();
  assert.equal(h.tracker.read().status, "stopped");
  assert.equal(h.calls.at(-1), "DELETE");
});

test("GET and POST permit a slow30s response and both abort at35s", async context => {
  context.mock.timers.enable({ apis: ["setTimeout"] });
  const signals = [];
  const api = createBackendApi(config, async (_, options) => {
    signals.push(options.signal);
    await new Promise((resolve, reject) => {
      setTimeout(resolve, 30000);
      options.signal.addEventListener("abort", () => reject(new Error("aborted")));
    });
    return new Response(JSON.stringify(tracking()));
  });
  const get = api.refresh("one"), post = api.create(request, crypto.randomUUID());
  context.mock.timers.tick(30000);
  await Promise.all([get, post]);
  assert.ok(signals.every(signal => !signal.aborted));
  const hanging = createBackendApi(config, (_, options) => new Promise((_, reject) => {
    options.signal.addEventListener("abort", () => reject(new Error("aborted")));
  }));
  const rejected = [assert.rejects(hanging.refresh("one"), /temporarily/),
    assert.rejects(hanging.create(request, crypto.randomUUID()), /temporarily/)];
  context.mock.timers.tick(35000);
  await Promise.all(rejected);
});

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
  const tracker = createTracker({ api, config, storage, locks, wait: async () => {} });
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
  for (const priority of [1, 2, 3, 4, 5]) {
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
  const key = crypto.randomUUID();
  await api.create(request, key); await api.cancel("trk_one");
  assert.equal(seen[0].url, "http://127.0.0.1:8000/api/v1/tracking");
  assert.deepEqual(JSON.parse(seen[0].body), request);
  assert.equal(seen[0].headers["Idempotency-Key"], key);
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
  assert.deepEqual(h.tracker.read().assessment, JSON.parse(before).assessment);
  assert.equal(h.tracker.read().status, "stopping");
  assert.equal(h.tracker.read().stopRequested, true);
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

test("interrupted creation reuses its persisted request and key after reload; unsupported sessions are not saved", async () => {
  const h = harness({ create: async () => { throw new JourneyError("unavailable", 503); } });
  await assert.rejects(h.tracker.start(request), /could not be confirmed/);
  assert.equal(h.tracker.read().status, "uncertain");
  const key = h.tracker.read().idempotencyKey;
  h.api.create = async (body, retryKey) => {
    assert.equal(retryKey, key);
    assert.deepEqual(body, request);
    return { ...tracking(body), replayed: true, new_session: false };
  };
  const restored = createTracker({ api: h.api, config, storage: h.storage, locks: h.locks });
  assert.equal((await restored.refresh()).status, "active");
  assert.equal(restored.read().idempotencyKey, key);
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

test("structured POST503 preserves the operation for a same-key retry", async () => {
  const h = harness({ create: async () => { throw new JourneyError("provider_unavailable", 503); } });
  await assert.rejects(h.tracker.start(request), /could not be confirmed/);
  const key = h.tracker.read().idempotencyKey;
  h.api.create = async (_, retryKey) => { assert.equal(retryKey, key); return tracking(); };
  assert.equal((await h.tracker.refresh()).status, "active");
  const missing = harness({ create: async () => ({ ...tracking(), monitoring: null }) });
  await assert.rejects(missing.tracker.start(request), /tracking state/);
  assert.equal(missing.tracker.read().sessionId, "trk_offline_test");
  await missing.tracker.stop();
});

test("request and unique key are atomically saved before POST; new operations get fresh keys", async () => {
  const h = harness();
  const keys = [];
  h.api.create = async (body, key) => {
    assert.match(key, /^[A-Za-z0-9_-]{16,128}$/);
    assert.equal(h.tracker.read().idempotencyKey, key);
    assert.deepEqual(h.tracker.read().request, body);
    keys.push(key);
    return tracking(body);
  };
  await h.tracker.start(request);
  await h.tracker.start(request, true);
  assert.notEqual(keys[0], keys[1]);
});

test("in-progress retries are bounded, retain the key after exhaustion, and allow later recovery", async () => {
  const keys = [];
  const h = harness({ create: async (_, key) => {
    keys.push(key);
    throw new JourneyError("request_in_progress", 409);
  } });
  await assert.rejects(h.tracker.start(request), e => e.code === "request_in_progress");
  assert.equal(keys.length, 3);
  assert.equal(new Set(keys).size, 1);
  assert.equal(h.tracker.read().idempotencyKey, keys[0]);
  h.api.create = async (_, key) => {
    assert.equal(key, keys[0]);
    return { ...tracking(), replayed: true, assessment: { ...assessment(), alerts: { new: [], recent: [] } } };
  };
  assert.equal((await h.tracker.refresh()).assessment.alerts.new.length, 0);
});

test("stopped and finished keyed retries are final, including after a missing-session GET", async () => {
  for (const finished of [false, true]) {
    const h = harness();
    await h.tracker.start(request);
    const key = h.tracker.read().idempotencyKey;
    h.api.refresh = async () => { throw new JourneyError("tracking_session_not_found", 404); };
    h.api.create = async (_, retryKey) => {
      assert.equal(retryKey, key);
      if (!finished) throw new JourneyError("tracking_stopped", 409);
      return { ...tracking(), replayed: true,
        monitoring: { state: "final", reason: "journey_completed", session_closed: true } };
    };
    assert.equal((await h.tracker.refresh()).status, finished ? "completed" : "stopped");
    h.api.create = h.api.refresh = async () => assert.fail("must not restart");
    await h.tracker.refresh();
  }
});

test("key conflicts block retries and replacement without dropping or changing the operation", async () => {
  const h = harness({ create: async () => { throw new JourneyError("idempotency_key_conflict", 409); } });
  await assert.rejects(h.tracker.start(request), e => e.code === "idempotency_key_conflict");
  const before = h.storage.getItem(TRACKING_KEY);
  await assert.rejects(h.tracker.refresh(), e => e.code === "idempotency_key_conflict");
  await assert.rejects(h.tracker.start({ ...request, train_number: "12003" }, true));
  assert.equal(h.storage.getItem(TRACKING_KEY), before);
});

test("legacy ambiguous operations stay blocked; expires_at never ends server-active monitoring", async () => {
  const h = harness();
  h.storage.setItem(TRACKING_KEY, JSON.stringify({ apiBase: config.apiBase, request, status: "uncertain" }));
  await assert.rejects(h.tracker.refresh(), e => e.code === "uncertain");
  assert.equal(h.calls.length, 0);
  h.storage.removeItem(TRACKING_KEY);
  h.api.create = async () => ({ ...tracking(), expires_at: "2020-01-01T00:00:00+05:30" });
  assert.equal((await h.tracker.start(request)).status, "active");
  await h.tracker.refresh();
  assert.equal(h.calls.at(-1), "GET");
});

test("interrupted stop persists intent and repeats DELETE after reload, never POST or GET", async () => {
  const h = harness();
  await h.tracker.start(request);
  h.api.cancel = async () => { throw new JourneyError("unavailable"); };
  await assert.rejects(h.tracker.stop());
  assert.equal(h.tracker.read().status, "stopping");
  h.api.cancel = async () => h.calls.push("DELETE");
  h.api.create = h.api.refresh = async () => assert.fail("stop must not restart");
  const restored = createTracker({ api: h.api, config, storage: h.storage, locks: h.locks });
  assert.equal((await restored.refresh()).status, "stopped");
});

test("stop during pending recovery survives another lost response", async () => {
  const h = harness({ create: async () => { throw new JourneyError("unavailable"); } });
  await assert.rejects(h.tracker.start(request));
  await assert.rejects(h.tracker.stop());
  assert.equal(h.tracker.read().stopRequested, true);
  h.api.create = async () => tracking();
  assert.equal((await h.tracker.refresh()).status, "stopped");
  assert.equal(h.calls.at(-1), "DELETE");
});

function h6Raw(overrides = {}) {
  const body = mapTrackingRequest({ ...form, date: "2026-12-20",
    commitment: { ...connection, date: "2026-12-20", time: "18:15", buffer: "15" } });
  const base = assessment(body, "live_ml");
  base.generated_at = "2026-12-20T15:00:00+05:30";
  base.prediction_as_of = "2026-12-20T14:55:00+05:30";
  base.destination = {
    ...base.destination,
    prediction_status: "available",
    actual_arrival: null,
    model_arrival: "2026-12-20T17:30:00+05:30",
    predicted_arrival: "2026-12-20T17:30:00+05:30",
    prediction_interval: {
      lower: "2026-12-20T17:03:30.861082+05:30",
      upper: "2026-12-20T18:06:21.458145+05:30",
      nominal_coverage: 0.8,
      method: "h6_u1_duration",
    },
  };
  base.commitment = {
    ...base.commitment,
    type: "connection",
    available: true,
    priority: 5,
    buffer_minutes: 15,
    latest_safe_station_arrival: "2026-12-20T18:00:00+05:30",
    margin_minutes: 30.0,
    risk_level: "warning",
    miss_probability_percent: 13,
    probability_kind: "h6_empirical_fixed_deadline",
    risk_basis: "h6_empirical_fixed_deadline",
    calibrated: false,
    connection: {
      ...base.commitment.connection,
      departure: {
        ...base.commitment.connection.departure,
        used: "2026-12-20T18:15:00+05:30",
        used_source: "passenger_entered",
        departure_state: "pending",
      },
    },
  };
  base.alerts = {
    new: [{ level: "warning", at: "2026-12-20T15:00:00+05:30",
      probability_percent: 13, probability_kind: "h6_empirical_fixed_deadline" }],
    recent: [{ level: "warning", at: "2026-12-20T15:00:00+05:30",
      probability_percent: 13, probability_kind: "h6_empirical_fixed_deadline" }],
  };
  return { ...base, ...overrides };
}

test("H6 canonical live_ml assessment projects interval, empirical risk, and alerts without leaking risk_basis", () => {
  const raw = h6Raw();
  const projected = passengerAssessment(raw);
  assert.deepEqual(projected.destination.prediction_interval, {
    lower: "2026-12-20T17:03:30.861082+05:30",
    upper: "2026-12-20T18:06:21.458145+05:30",
    nominal_coverage: 0.8,
    method: "h6_u1_duration",
  });
  assert.equal(projected.destination.model_arrival, "2026-12-20T17:30:00+05:30");
  assert.equal(projected.commitment.miss_probability_percent, 13);
  assert.equal(projected.commitment.probability_kind, "h6_empirical_fixed_deadline");
  assert.equal(projected.commitment.risk_level, "warning");
  assert.equal(Object.hasOwn(projected.commitment, "risk_basis"), false);
  assert.deepEqual(projected.alerts.new, [{
    level: "warning", at: "2026-12-20T15:00:00+05:30",
    probability: 13, probability_kind: "h6_empirical_fixed_deadline",
  }]);
  assert.deepEqual(projected.alerts.recent, projected.alerts.new);
  assert.doesNotMatch(JSON.stringify(projected), /INTERNAL|risk_basis|debug|thresholds|sigma/);
});

test("H6 preserves server risk_level across priority 5 vs 1 for the same empirical percentage", () => {
  const p5 = passengerAssessment(h6Raw());
  const rawP1 = h6Raw();
  rawP1.commitment = {
    ...rawP1.commitment,
    type: "personal",
    priority: 1,
    risk_level: "normal",
    connection: null,
  };
  const p1 = passengerAssessment(rawP1);
  assert.equal(p5.commitment.miss_probability_percent, 13);
  assert.equal(p5.commitment.risk_level, "warning");
  assert.equal(p1.commitment.miss_probability_percent, 13);
  assert.equal(p1.commitment.risk_level, "normal");
  assert.equal(p1.commitment.probability_kind, "h6_empirical_fixed_deadline");
});

test("H6 preserves boundary percentages 0 and 100 on commitments and alerts", () => {
  for (const pct of [0, 100]) {
    const raw = h6Raw();
    raw.commitment.miss_probability_percent = pct;
    raw.alerts.new[0].probability_percent = pct;
    raw.alerts.recent[0].probability_percent = pct;
    const projected = passengerAssessment(raw);
    assert.equal(projected.commitment.miss_probability_percent, pct);
    assert.equal(projected.commitment.probability_kind, "h6_empirical_fixed_deadline");
    assert.equal(projected.alerts.new[0].probability, pct);
    assert.equal(projected.alerts.new[0].probability_kind, "h6_empirical_fixed_deadline");
    assert.equal(projected.alerts.recent[0].probability, pct);
    assert.equal(projected.alerts.recent[0].probability_kind, "h6_empirical_fixed_deadline");
  }
});

test("passengerAssessment is idempotent on saved H6 and fixture assessments", () => {
  const h6Once = passengerAssessment(h6Raw());
  const h6Twice = passengerAssessment(h6Once);
  assert.deepEqual(h6Twice, h6Once);
  assert.deepEqual(h6Twice.destination.prediction_interval, h6Once.destination.prediction_interval);
  assert.equal(h6Twice.commitment.probability_kind, "h6_empirical_fixed_deadline");
  assert.equal(h6Twice.alerts.recent[0].probability_kind, "h6_empirical_fixed_deadline");

  const fixtureBody = mapTrackingRequest(form);
  const fixOnce = passengerAssessment(assessment(fixtureBody, "fixture"));
  const fixTwice = passengerAssessment(fixOnce);
  assert.deepEqual(fixTwice, fixOnce);
  assert.equal(fixTwice.commitment.miss_probability_percent, 27);
  assert.equal(fixTwice.commitment.probability_kind, "demo_simulated");
  assert.equal(fixTwice.alerts.recent[0].probability, 27);
  assert.equal(fixTwice.alerts.recent[0].probability_kind, "demo_simulated");
});

test("H6 no-commitment live_ml response still preserves destination prediction_interval", () => {
  const raw = h6Raw({ commitment: null, alerts: { new: [], recent: [] } });
  const projected = passengerAssessment(raw);
  assert.equal(projected.commitment, null);
  assert.deepEqual(projected.destination.prediction_interval, {
    lower: "2026-12-20T17:03:30.861082+05:30",
    upper: "2026-12-20T18:06:21.458145+05:30",
    nominal_coverage: 0.8,
    method: "h6_u1_duration",
  });
});

test("H6 fail-closed cases drop invalid intervals, probabilities, and alert probabilities", () => {
  const probNullCases = [
    ["live_baseline", raw => { raw.data_mode = "live_baseline"; }],
    ["demo_simulated in live_ml", raw => {
      raw.commitment.probability_kind = "demo_simulated";
      raw.commitment.risk_basis = "demo_simulated";
      raw.alerts.recent[0].probability_kind = "demo_simulated";
    }],
    ["mismatched risk_basis", raw => { raw.commitment.risk_basis = "heuristic_margin"; }],
    ["unknown probability_kind", raw => {
      raw.commitment.probability_kind = "future_kind";
      raw.alerts.recent[0].probability_kind = "future_kind";
    }],
    ["non-integer percent", raw => {
      raw.commitment.miss_probability_percent = 13.5;
      raw.alerts.recent[0].probability_percent = 13.5;
    }],
    ["negative percent", raw => {
      raw.commitment.miss_probability_percent = -1;
      raw.alerts.recent[0].probability_percent = -1;
    }],
    ["percent above 100", raw => {
      raw.commitment.miss_probability_percent = 101;
      raw.alerts.recent[0].probability_percent = 101;
    }],
    ["stale=true", raw => { raw.stale = true; }],
    ["missing model_arrival", raw => { raw.destination.model_arrival = null; }],
    ["completed journey", raw => { raw.journey_status = "completed"; }],
    ["overdue destination", raw => { raw.destination.prediction_status = "overdue"; }],
    ["actual_arrival present", raw => { raw.destination.actual_arrival = "2026-12-20T17:35:00+05:30"; }],
    ["departed connection", raw => { raw.commitment.connection.departure.departure_state = "departed"; }],
    ["unconfirmed connection", raw => { raw.commitment.connection.departure.departure_state = "unconfirmed"; }],
    ["missing departure.used", raw => { raw.commitment.connection.departure.used = null; }],
    ["missing latest_safe_station_arrival", raw => { raw.commitment.latest_safe_station_arrival = null; }],
    ["settled risk level", raw => { raw.commitment.risk_level = "feasible"; }],
  ];
  for (const [label, mutate] of probNullCases) {
    const raw = h6Raw();
    mutate(raw);
    const projected = passengerAssessment(raw);
    assert.equal(projected.commitment.miss_probability_percent, null, `${label}: percent must be null`);
    assert.equal(projected.commitment.probability_kind, null, `${label}: kind must be null`);
  }

  const intervalNullCases = [
    ["live_baseline", raw => { raw.data_mode = "live_baseline"; }],
    ["stale=true", raw => { raw.stale = true; }],
    ["missing model_arrival", raw => { raw.destination.model_arrival = null; }],
    ["completed journey", raw => { raw.journey_status = "completed"; }],
    ["overdue destination", raw => { raw.destination.prediction_status = "overdue"; }],
    ["actual_arrival present", raw => { raw.destination.actual_arrival = "2026-12-20T17:35:00+05:30"; }],
    ["inverted lower > upper", raw => {
      raw.destination.prediction_interval.lower = "2026-12-20T18:30:00+05:30";
      raw.destination.prediction_interval.upper = "2026-12-20T17:30:00+05:30";
    }],
    ["wrong method", raw => { raw.destination.prediction_interval.method = "other"; }],
    ["wrong nominal_coverage", raw => { raw.destination.prediction_interval.nominal_coverage = 0.9; }],
  ];
  for (const [label, mutate] of intervalNullCases) {
    const raw = h6Raw();
    mutate(raw);
    const projected = passengerAssessment(raw);
    assert.equal(projected.destination.prediction_interval, null, `${label}: interval must be null`);
  }

  const missingAtRaw = h6Raw();
  missingAtRaw.alerts.recent[0].at = null;
  missingAtRaw.alerts.new[0].at = "not-a-timestamp";
  const missingAt = passengerAssessment(missingAtRaw);
  assert.equal(missingAt.alerts.recent[0].at, null);
  assert.equal(missingAt.alerts.recent[0].probability, null);
  assert.equal(missingAt.alerts.recent[0].probability_kind, null);
  assert.equal(missingAt.alerts.new[0].at, null);
  assert.equal(missingAt.alerts.new[0].probability, null);
  assert.equal(missingAt.alerts.new[0].probability_kind, null);

  const legacyRaw = assessment(mapTrackingRequest(form), "live_ml");
  delete legacyRaw.destination.model_arrival;
  delete legacyRaw.destination.prediction_interval;
  delete legacyRaw.commitment.probability_kind;
  delete legacyRaw.commitment.risk_basis;
  const legacy = passengerAssessment(legacyRaw);
  assert.equal(legacy.destination.model_arrival, null);
  assert.equal(legacy.destination.prediction_interval, null);
  assert.equal(legacy.commitment.miss_probability_percent, null);
  assert.equal(legacy.commitment.probability_kind, null);
});
