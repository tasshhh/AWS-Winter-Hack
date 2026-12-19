import { test, expect } from "@playwright/test";
import { readFile } from "node:fs/promises";
import { createServer } from "node:http";

const requestBody = { train_number: "12004", boarding_date: "2026-12-19",
  boarding_station: "NDLS", destination_station: "CNB", commitment: {
    type: "personal", date: "2026-12-19", time: "13:00", buffer_minutes: 15, priority: 5,
  } };

// This tests the actual native ES-module services in a clean browser, NOT the
// React application. The empty test page hosts the untransformed service modules.
// All railway HTTP calls go to the independently started fixture FastAPI server.
let host;
test.beforeAll(async () => {
  const modules = new Map();
  for (const name of ["backend.js", "tracking.js", "commitment.js"]) {
    modules.set(`/src/services/${name}`, await readFile(new URL(`../src/services/${name}`, import.meta.url), "utf8"));
  }
  host = createServer((req, res) => {
    if (req.url === "/") {
      res.writeHead(200, { "Content-Type": "text/html" });
      return res.end("<!doctype html><title>Fog Mode service contract test harness</title>");
    }
    if (!modules.has(req.url)) { res.writeHead(404); return res.end(); }
    res.writeHead(200, { "Content-Type": "application/javascript" });
    res.end(modules.get(req.url));
  });
  await new Promise((resolve, reject) => {
    host.once("error", reject);
    host.listen(5173, "localhost", resolve);
  });
});
test.afterAll(async () => { if (host?.listening) await new Promise(resolve => host.close(resolve)); });
test.beforeEach(async ({ request }) => {
  const health = await request.get("http://127.0.0.1:8000/health");
  expect(await health.json()).toMatchObject({ status: "ok", data_mode: "fixture", live_railway_configured: false });
});

async function open(page) {
  await page.goto("/");
  await page.evaluate(async () => {
    const { createBackendApi, configuration } = await import("/src/services/backend.js");
    const { createTracker } = await import("/src/services/tracking.js");
    const config = { ...configuration(), mode: "backend" };
    window.tracker = createTracker({ api: createBackendApi(config), config,
      storage: localStorage, locks: navigator.locks });
  });
}

test("real browser CORS, localStorage restoration, cross-tab Web Locks and shared stop", async ({ page, context }) => {
  await open(page);
  const other = await context.newPage();
  await open(other);
  let release;
  let arrived;
  const held = new Promise(resolve => { release = resolve; });
  const reached = new Promise(resolve => { arrived = resolve; });
  await page.route("http://127.0.0.1:8000/api/v1/tracking", async route => {
    arrived();
    await held;
    await route.continue();
  }, { times: 1 });
  const started = page.evaluate(body => window.tracker.start(body), requestBody);
  await reached;
  expect(await other.evaluate(async body => {
    try { await window.tracker.start(body); return "unexpected"; } catch (error) { return error.code; }
  }, requestBody)).toBe("busy");
  release();
  const first = await started;
  try {
    expect(first.status).toBe("active");
    expect(first.assessment.alerts.new).toHaveLength(1);
    const second = await other.evaluate(() => window.tracker.read());
    expect(second.sessionId).toBe(first.sessionId);
    expect(second.assessment.alerts.new).toHaveLength(0);
    await open(page);
    const restored = await page.evaluate(() => window.tracker.refresh());
    expect(restored.sessionId).toBe(first.sessionId);
    expect(restored.assessment.alerts.new).toHaveLength(0);
    expect(restored.assessment.alerts.recent).toHaveLength(1);
    await other.evaluate(() => window.tracker.stop());
    expect((await page.evaluate(() => window.tracker.refresh())).status).toBe("stopped");
  } finally { await page.evaluate(() => window.tracker.stop()); }
});

test("real POST accepted then browser response lost; reload recovers the same key/session without alert duplication", async ({ page }) => {
  await open(page);
  let accepted;
  let key;
  await page.route("http://127.0.0.1:8000/api/v1/tracking", async route => {
    key = route.request().headers()["idempotency-key"];
    const response = await route.fetch();
    accepted = await response.json();
    await route.abort("failed");
  }, { times: 1 });
  expect(await page.evaluate(async body => {
    try { await window.tracker.start(body); } catch (error) { return error.code; }
  }, requestBody)).toBe("retry_tracking");
  await open(page);
  const recovered = await page.evaluate(() => window.tracker.refresh());
  try {
    expect(recovered.idempotencyKey).toBe(key);
    expect(recovered.sessionId).toBe(accepted.session_id);
    expect(recovered.assessment.alerts.new).toHaveLength(0);
    expect(recovered.assessment.alerts.recent).toHaveLength(1);
  } finally { await page.evaluate(() => window.tracker.stop()); }
});

test("injected409 waits are bounded; retries use the same operation before a real backend POST", async ({ page }) => {
  await open(page);
  const keys = [];
  await page.route("http://127.0.0.1:8000/api/v1/tracking", async route => {
    keys.push(route.request().headers()["idempotency-key"]);
    await route.fulfill({ status: 409, contentType: "application/json",
      headers: { "Access-Control-Allow-Origin": "http://localhost:5173" },
      body: JSON.stringify({ error: { code: "request_in_progress" } }) });
  }, { times: 3 });
  expect(await page.evaluate(async body => {
    try { await window.tracker.start(body); } catch (error) { return error.code; }
  }, requestBody)).toBe("request_in_progress");
  expect(keys).toHaveLength(3);
  expect(new Set(keys).size).toBe(1);
  const result = await page.evaluate(() => window.tracker.refresh());
  try {
    expect(result.status).toBe("active");
    expect(result.idempotencyKey).toBe(keys[0]);
  } finally { await page.evaluate(() => window.tracker.stop()); }
});

test("real POST response held past the 35-second client timeout recovers after reload (browser clock controlled)", async ({ page }) => {
  await open(page);
  await page.clock.install();
  let accepted;
  let reached;
  let release;
  const received = new Promise(resolve => { reached = resolve; });
  const held = new Promise(resolve => { release = resolve; });
  await page.route("http://127.0.0.1:8000/api/v1/tracking", async route => {
    accepted = await (await route.fetch()).json();
    reached();
    await held;
    await route.abort("failed");
  }, { times: 1 });
  const starting = page.evaluate(async body => {
    try { await window.tracker.start(body); } catch (error) { return error.code; }
  }, requestBody);
  await received;
  await page.clock.fastForward(35000);
  expect(await starting).toBe("retry_tracking");
  release();
  await open(page);
  const recovered = await page.evaluate(() => window.tracker.refresh());
  try {
    expect(recovered.sessionId).toBe(accepted.session_id);
    expect(recovered.assessment.alerts.new).toHaveLength(0);
    expect(recovered.assessment.alerts.recent).toHaveLength(1);
  } finally { await page.evaluate(() => window.tracker.stop()); }
});
