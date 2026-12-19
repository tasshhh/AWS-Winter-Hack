import { test, expect } from "@playwright/test";
import { mkdir } from "node:fs/promises";
import { join } from "node:path";
import { tracking } from "../test-fixtures/backend.js";

const apiBase = "http://127.0.0.1:8000";
const postTracking = r => r.url() === `${apiBase}/api/v1/tracking` && r.request().method() === "POST";
const requestBody = { train_number: "12004", boarding_date: "2026-12-19",
  boarding_station: "NDLS", destination_station: "CNB", commitment: { type: "none" } };

test.beforeEach(async ({ page, context, request }) => {
  await context.route("**/*", route => ["http://localhost:5173", apiBase].includes(new URL(route.request().url()).origin) ?
    route.continue() : route.abort("blockedbyclient"));
  expect(await (await request.get("http://127.0.0.1:8000/health")).json())
    .toMatchObject({ status: "ok", data_mode: "fixture", live_railway_configured: false });
  await page.goto("/");
  await expect(page.getByText("Backend fixture", { exact: false }).first()).toBeVisible();
  await expect(page.getByRole("option", { name: /12004/ })).toBeAttached();
  await expect(page.getByRole("button", { name: "Look up train", exact: true })).toHaveCount(0);
  await expect(page.getByLabel("Train name or number").locator("option")).toHaveCount(8);
});

async function capture(page, testInfo, name) {
  const dir = process.env.FOG_EVIDENCE_DIR;
  if (dir) await mkdir(dir, { recursive: true });
  await page.evaluate(() => document.fonts.ready);
  await page.screenshot({ path: dir ? join(dir, `${name}.png`) : testInfo.outputPath(`${name}.png`), fullPage: true });
}

async function journey(page, train = "12004", from = "NDLS", to = "CNB") {
  await page.getByLabel("Train name or number").selectOption(train);
  await page.getByLabel("Boarding date").fill("2026-12-19");
  await page.getByLabel("From", { exact: true }).selectOption(from);
  await page.getByLabel("To", { exact: true }).selectOption(to);
}

async function start(page) {
  const response = page.waitForResponse(postTracking);
  await page.getByRole("button", { name: "Start tracking", exact: true }).click();
  const result = await (await response).json();
  await expect(page.getByRole("heading", { name: "Predicted arrival", exact: true })).toBeVisible();
  return result;
}

async function stop(page) {
  const response = page.waitForResponse(r => r.url().includes("/api/v1/tracking/") && r.request().method() === "DELETE");
  await page.getByRole("button", { name: "Stop tracking", exact: true }).click();
  expect((await response).status()).toBe(204);
  await expect(page.getByRole("button", { name: "Stop tracking", exact: true })).toHaveCount(0);
}

test("input, real arrival result, manual refresh, page restoration, and desktop screenshot", async ({ page }, testInfo) => {
  await journey(page);
  await page.getByLabel("No time-sensitive plans").check();
  await capture(page, testInfo, "integrated-input-desktop");
  const first = await start(page);
  try {
    expect(first.assessment.destination.scheduled_arrival).toBe("2026-12-19T14:00:00+05:30");
    expect(first.assessment.destination.predicted_arrival).toBe("2026-12-19T15:00:00+05:30");
    await expect(page.getByText("60 min delay", { exact: false })).toBeVisible();
    await capture(page, testInfo, "integrated-results-desktop");
    const get = page.waitForResponse(r => r.url().endsWith(`/tracking/${first.session_id}`));
    await page.getByRole("button", { name: "Refresh now" }).click();
    expect((await (await get).json()).session_id).toBe(first.session_id);
    const restored = page.waitForResponse(r => r.url().endsWith(`/tracking/${first.session_id}`));
    await page.reload();
    expect((await (await restored).json()).session_id).toBe(first.session_id);
    await expect(page.getByRole("heading", { name: "Predicted arrival", exact: true })).toBeVisible();
  } finally { await stop(page); }
});

test("real connection, fresh different-station buffer and mobile layout", async ({ page }, testInfo) => {
  await journey(page);
  await page.getByLabel("Connecting train", { exact: true }).check();
  await page.getByLabel("Connecting train number").fill("99999");
  await page.getByLabel("Departure time (IST)").fill("16:00");
  await expect(page.getByLabel("Transfer buffer (minutes)")).toHaveValue("15");
  await page.getByLabel("Connecting station code").fill("LJN");
  await expect(page.getByLabel("Transfer buffer (minutes)")).toHaveValue("");
  await page.getByLabel("Transfer buffer (minutes)").fill("65");
  const first = await start(page);
  try {
    expect(first.assessment.commitment.priority).toBe(5);
    expect(first.assessment.commitment.buffer_minutes).toBe(65);
    await expect(page.getByRole("heading", { name: "Connection assessment" })).toBeVisible();
    await capture(page, testInfo, "integrated-connection-desktop");
    await page.setViewportSize({ width: 390, height: 844 });
    expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
    await capture(page, testInfo, "integrated-connection-mobile");
  } finally { await stop(page); }
});

test("600-second client timer triggers a real GET (browser clock only, not accelerated fixture data)", async ({ page }) => {
  await page.clock.install();
  await journey(page);
  await page.getByLabel("No time-sensitive plans").check();
  const first = await start(page);
  let gets = 0;
  page.on("request", r => { if (r.method() === "GET" && r.url().endsWith(`/tracking/${first.session_id}`)) gets++; });
  try {
    await page.clock.fastForward(599000);
    expect(gets).toBe(0);
    const refreshed = page.waitForResponse(r => r.url().endsWith(`/tracking/${first.session_id}`));
    await page.clock.fastForward(1000);
    expect((await (await refreshed).json()).session_id).toBe(first.session_id);
    expect(gets).toBe(1);
  } finally { await stop(page); }
});

test("real personal priorities1-5, backend risk and alert history remain consistent after UI refresh", async ({ page }) => {
  for (const priority of [1, 2, 3, 4, 5]) {
    if (priority > 1) await page.getByRole("button", { name: "New search" }).click();
    await journey(page);
    await page.getByLabel("Personal commitment", { exact: true }).check();
    await page.getByLabel("Commitment time (IST)").fill("13:00");
    await page.getByRole("slider").fill(String(priority));
    const first = await start(page);
    expect(first.assessment.commitment.priority).toBe(priority);
    expect(first.assessment.commitment.risk_level).toBe("critical");
    await expect(page.locator(".risk-top").getByText(`Priority ${priority}/5`)).toBeVisible();
    await expect(page.locator(".new-alert")).toHaveCount(1);
    const refresh = page.waitForResponse(r => r.url().endsWith(`/tracking/${first.session_id}`));
    await page.getByRole("button", { name: "Refresh now" }).click();
    expect((await (await refresh).json()).assessment.alerts.new).toHaveLength(0);
    await expect(page.locator(".new-alert")).toHaveCount(0);
    await expect(page.locator(".risk-alerts > p .risk-level")).toHaveCount(1);
    await stop(page);
  }
});

test("real overnight selection and same-station connection keep boarding/origin dates and automatic priority5", async ({ page }) => {
  await journey(page, "12230", "MB", "LKO");
  await page.getByLabel("Connecting train", { exact: true }).check();
  await page.getByLabel("Connecting train number").fill("99999");
  await page.getByLabel("Departure date").fill("2026-12-20");
  await page.getByLabel("Departure time (IST)").fill("00:30");
  await expect(page.getByLabel("Connecting station code")).toHaveValue("LKO");
  await expect(page.getByLabel("Transfer buffer (minutes)")).toHaveValue("15");
  const first = await start(page);
  expect(first.assessment.origin_date).toBe("2026-12-18");
  expect(first.assessment.boarding_date).toBe("2026-12-19");
  expect(first.assessment.commitment.priority).toBe(5);
  await expect(page.getByText("Train origin date 2026-12-18", { exact: false })).toBeVisible();
  await expect(page.locator(".risk-panel").getByText("Priority 5/5", { exact: false })).toBeVisible();
  await stop(page);
});

test("actual app tabs restore without POST; replacement requires confirmation and stop synchronizes across tabs", async ({ page, context }) => {
  const posts = [];
  context.on("request", r => { if (r.method() === "POST" && r.url() === `${apiBase}/api/v1/tracking`) posts.push(r); });
  await journey(page);
  await page.getByLabel("No time-sensitive plans").check();
  const first = await start(page);
  const other = await context.newPage();
  await other.goto("/");
  await expect(other.getByRole("heading", { name: "Predicted arrival", exact: true })).toBeVisible();
  expect(posts).toHaveLength(1);
  await page.getByRole("button", { name: "New search" }).click();
  await journey(page, "12004", "NDLS", "LKO");
  await page.getByLabel("No time-sensitive plans").check();
  await page.getByRole("button", { name: "Start tracking", exact: true }).click();
  await expect(page.getByRole("button", { name: "Stop and replace" })).toBeVisible();
  await page.getByRole("button", { name: "Keep current journey" }).click();
  expect(posts).toHaveLength(1);
  await page.getByRole("button", { name: "Start tracking", exact: true }).click();
  const replace = page.waitForResponse(postTracking);
  await page.getByRole("button", { name: "Stop and replace" }).click();
  const next = await (await replace).json();
  expect(next.session_id).not.toBe(first.session_id);
  expect(posts[0].headers()["idempotency-key"]).not.toBe(posts[1].headers()["idempotency-key"]);
  await expect(other.getByRole("heading", { name: /New Delhi.*Lucknow/ })).toBeVisible();
  await stop(other);
  await expect(page.getByRole("button", { name: "Stop tracking", exact: true })).toHaveCount(0);
  await page.reload();
  await expect(page.getByText("Tracking stopped", { exact: false })).toBeVisible();
  expect(posts).toHaveLength(2);
});

test("actual app recovers a lost real POST response using Retry tracking, same session and no repeated alert", async ({ page }) => {
  await journey(page);
  await page.getByLabel("Personal commitment", { exact: true }).check();
  await page.getByLabel("Commitment time (IST)").fill("13:00");
  let accepted;
  let key;
  await page.route(`${apiBase}/api/v1/tracking`, async route => {
    key = route.request().headers()["idempotency-key"];
    accepted = await (await route.fetch()).json();
    await route.abort("failed");
  }, { times: 1 });
  await page.getByRole("button", { name: "Start tracking", exact: true }).click();
  await expect(page.getByRole("alert")).toContainText("Retry tracking");
  const replay = page.waitForResponse(postTracking);
  await page.getByRole("button", { name: "Retry tracking", exact: true }).click();
  const response = await replay;
  expect(response.request().headers()["idempotency-key"]).toBe(key);
  const result = await response.json();
  expect(result.session_id).toBe(accepted.session_id);
  expect(result.replayed).toBe(true);
  await expect(page.getByRole("heading", { name: "Predicted arrival", exact: true })).toBeVisible();
  await expect(page.locator(".new-alert")).toHaveCount(0);
  await expect(page.locator(".risk-alerts > p .risk-level")).toHaveCount(1);
  await stop(page);
});

test("actual app reload recovers after client timeout on a successful real POST (browser clock controlled)", async ({ page }) => {
  await page.clock.install();
  await journey(page);
  await page.getByLabel("No time-sensitive plans").check();
  let accepted;
  let arrived;
  let release;
  const received = new Promise(resolve => { arrived = resolve; });
  const held = new Promise(resolve => { release = resolve; });
  await page.route(`${apiBase}/api/v1/tracking`, async route => {
    accepted = await (await route.fetch()).json();
    arrived();
    await held;
    await route.abort("failed");
  }, { times: 1 });
  await page.getByRole("button", { name: "Start tracking", exact: true }).click();
  await received;
  await page.clock.fastForward(35000);
  await expect(page.getByRole("alert")).toContainText("Retry tracking");
  release();
  const replay = page.waitForResponse(postTracking);
  await page.reload();
  expect((await (await replay).json()).session_id).toBe(accepted.session_id);
  await expect(page.getByRole("heading", { name: "Predicted arrival", exact: true })).toBeVisible();
  await stop(page);
});

test("actual app bounded injected409 retries preserve operation before real recovery", async ({ page }) => {
  await journey(page);
  await page.getByLabel("No time-sensitive plans").check();
  const keys = [];
  await page.route(`${apiBase}/api/v1/tracking`, async route => {
    keys.push(route.request().headers()["idempotency-key"]);
    await route.fulfill({ status: 409, contentType: "application/json",
      headers: { "Access-Control-Allow-Origin": "http://localhost:5173" },
      body: JSON.stringify({ error: { code: "request_in_progress" } }) });
  }, { times: 3 });
  await page.getByRole("button", { name: "Start tracking", exact: true }).click();
  await expect(page.getByRole("alert")).toContainText("Retry tracking");
  expect(keys).toHaveLength(3);
  expect(new Set(keys).size).toBe(1);
  const response = page.waitForResponse(postTracking);
  await page.getByRole("button", { name: "Retry tracking", exact: true }).click();
  expect((await response).request().headers()["idempotency-key"]).toBe(keys[0]);
  await expect(page.getByRole("heading", { name: "Predicted arrival", exact: true })).toBeVisible();
  await stop(page);
});

test("real externally stopped journey and interrupted DELETE never restart in the app", async ({ page, request }) => {
  await journey(page);
  await page.getByLabel("No time-sensitive plans").check();
  const first = await start(page);
  await request.delete(`${apiBase}/api/v1/tracking/${first.session_id}`);
  const replay = page.waitForResponse(postTracking);
  await page.getByRole("button", { name: "Refresh now" }).click();
  expect((await replay).status()).toBe(409);
  await expect(page.getByRole("button", { name: "Stop tracking", exact: true })).toHaveCount(0);
  await page.getByRole("button", { name: "New search" }).click();
  await journey(page);
  await page.getByLabel("No time-sensitive plans").check();
  const second = await start(page);
  await page.route(`${apiBase}/api/v1/tracking/${second.session_id}`, async route => {
    expect(route.request().method()).toBe("DELETE");
    await route.fetch();
    await route.abort("failed");
  }, { times: 1 });
  await page.getByRole("button", { name: "Stop tracking", exact: true }).click();
  await expect(page.locator(".tracking-bar")).toContainText("Confirming stop");
  let posts = 0;
  page.on("request", r => { if (r.method() === "POST") posts++; });
  const deleted = page.waitForResponse(r => r.request().method() === "DELETE");
  await page.reload();
  expect((await deleted).status()).toBe(204);
  await expect(page.getByRole("button", { name: "Stop tracking", exact: true })).toHaveCount(0);
  expect(posts).toBe(0);
});

test("real unsupported backend response via changed transit payload stays unsupported; injected503 keeps last result private", async ({ page }) => {
  await journey(page);
  await page.getByLabel("No time-sensitive plans").check();
  await page.route(`${apiBase}/api/v1/tracking`, async route => {
    const body = route.request().postDataJSON();
    const response = await route.fetch({ postData: { ...body, destination_station: "ZZZ" } });
    await route.fulfill({ response });
  }, { times: 1 });
  await page.getByRole("button", { name: "Start tracking", exact: true }).click();
  await expect(page.getByText("No tracking session remains active.", { exact: false })).toBeVisible();
  await expect(page.getByRole("button", { name: "Stop tracking", exact: true })).toHaveCount(0);
  await page.getByRole("button", { name: "New search" }).click();
  await journey(page);
  await page.getByLabel("No time-sensitive plans").check();
  const first = await start(page);
  await page.route(`${apiBase}/api/v1/tracking/${first.session_id}`, route => route.fulfill({
    status: 503, contentType: "application/json",
    headers: { "Access-Control-Allow-Origin": "http://localhost:5173" },
    body: JSON.stringify({ error: { code: "provider_unavailable", message: "INTERNAL quota model trace" } }),
  }), { times: 1 });
  await page.getByRole("button", { name: "Refresh now" }).click();
  await expect(page.getByRole("alert")).toContainText("temporarily unavailable");
  await expect(page.getByRole("heading", { name: "Predicted arrival", exact: true })).toBeVisible();
  await expect(page.locator("body")).not.toContainText("INTERNAL");
  await stop(page);
});

test("mobile input and tablet results retain usable controls and no horizontal page overflow", async ({ page }, testInfo) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await journey(page);
  await page.getByLabel("Connecting train", { exact: true }).check();
  await page.getByLabel("Connecting train number").fill("99999");
  await page.getByLabel("Departure time (IST)").fill("16:00");
  await capture(page, testInfo, "integrated-input-mobile");
  for (const width of [320, 390, 768, 1024, 1440]) {
    await page.setViewportSize({ width, height: 900 });
    expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
    await expect(page.getByRole("button", { name: "Start tracking", exact: true })).toBeEnabled();
  }
  await start(page);
  await page.setViewportSize({ width: 768, height: 1024 });
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
  await capture(page, testInfo, "integrated-results-tablet");
  await stop(page);
});

test("mocked final monitoring stops component polling and restores retained final result without GET", async ({ page }) => {
  await page.clock.install();
  await journey(page);
  await page.getByLabel("No time-sensitive plans").check();
  const first = await start(page);
  const final = tracking(requestBody);
  final.session_id = first.session_id;
  final.assessment.journey_status = "completed";
  final.assessment.destination.actual_arrival = "2026-12-19T15:15:00+05:30";
  final.assessment.destination.prediction_status = "completed";
  final.monitoring = { state: "final", reason: "journey_completed", session_closed: true };
  await page.route(`${apiBase}/api/v1/tracking/${first.session_id}`, route => route.fulfill({
    contentType: "application/json", json: final,
    headers: { "Access-Control-Allow-Origin": "http://localhost:5173" },
  }), { times: 1 });
  await page.getByRole("button", { name: "Refresh now" }).click();
  await expect(page.getByRole("heading", { name: "Actual arrival", exact: true })).toBeVisible();
  await expect(page.getByText("Final journey result", { exact: false })).toBeVisible();
  await expect(page.getByRole("button", { name: "Refresh now" })).toHaveCount(0);
  let calls = 0;
  page.on("request", r => { if (r.url().includes("/api/v1/tracking")) calls++; });
  await page.clock.fastForward(3600000);
  await page.reload();
  await expect(page.getByRole("heading", { name: "Actual arrival", exact: true })).toBeVisible();
  expect(calls).toBe(0);
  await page.request.delete(`${apiBase}/api/v1/tracking/${first.session_id}`);
});
