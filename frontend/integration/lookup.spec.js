import { test, expect } from "@playwright/test";
import { mkdir } from "node:fs/promises";
import { join } from "node:path";
import { liveInventory } from "../test-fixtures/live-inventory.js";
import { lookupSchedule } from "../test-fixtures/lookup.js";
import { tracking } from "../test-fixtures/backend.js";

const api = "http://127.0.0.1:8000";
let state;
test.beforeEach(async ({ context, page }) => {
  state = { lookup: [], tracking: [], deletes: 0, reply: lookupSchedule(), error: null, hold: null, lose: false };
  await page.clock.install({ time: new Date("2026-12-19T06:30:00Z") });
  await context.route("**/*", async route => {
    const r = route.request();
    const url = new URL(r.url());
    if (url.origin === "http://localhost:5173") return route.continue();
    if (url.origin !== api) return route.abort("blockedbyclient");
    if (url.pathname === "/api/v1/trains") {
      if (state.inventoryHold) await state.inventoryHold;
      return route.fulfill({ json: liveInventory() });
    }
    if (url.pathname === "/api/v1/stations") return route.fulfill({ json: { stations: [] } });
    if (url.pathname === "/api/v1/trains/lookup") {
      state.lookup.push({ body: r.postDataJSON(), key: r.headers()["idempotency-key"], method: r.method() });
      if (state.hold) await state.hold;
      if (state.lose) return route.abort("failed");
      return route.fulfill(state.error ? { status: state.error[0],
        json: { error: { code: state.error[1], message: "INTERNAL provider quota model diagnostics" } } } : { json: state.reply });
    }
    if (url.pathname.startsWith("/api/v1/tracking")) {
      if (r.method() === "DELETE") { state.deletes++; return route.fulfill({ status: 204 }); }
      if (r.method() === "POST") state.tracking.push({ body: r.postDataJSON(), key: r.headers()["idempotency-key"] });
      return route.fulfill({ json: tracking(state.tracking.at(-1).body, "live_baseline") });
    }
    throw new Error(`Unexpected local mock request: ${r.method()} ${url.pathname}`);
  });
  await page.goto("/");
  await expect(page.getByRole("option", { name: /12004/ })).toBeAttached();
});
const input = page => page.getByLabel("Five-digit train number");
const button = page => page.getByRole("button", { name: "Look up train", exact: true });
const train = page => page.getByLabel("Train name or number");
const from = page => page.getByLabel("From", { exact: true });
const to = page => page.getByLabel("To", { exact: true });
const start = page => page.getByRole("button", { name: "Start tracking", exact: true });
const saved = page => page.evaluate(() => localStorage.getItem("fog-mode.backend.tracking.v1"));
async function lookup(page) {
  await input(page).fill("12309");
  await button(page).click();
  await expect(train(page)).toHaveValue("12309");
}
async function capture(page, info, name) {
  const dir = process.env.FOG_EVIDENCE_DIR;
  if (dir) await mkdir(dir, { recursive: true });
  await page.evaluate(() => document.fonts.ready);
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
  expect(await page.locator("img").evaluateAll(items => items.every(i => i.complete && i.naturalWidth > 0))).toBe(true);
  await page.screenshot({ path: dir ? join(dir, `${name}.png`) : info.outputPath(`${name}.png`), fullPage: true });
}

for (const [layout, width, height] of [["desktop", 1440, 1000], ["tablet", 768, 1024], ["mobile", 390, 844]]) {
  test(`explicit discovered route and unchanged tracking payload: ${layout} offline mock`, async ({ page }, info) => {
    await page.setViewportSize({ width, height });
    await train(page).selectOption("12004");
    await input(page).fill("12309");
    await input(page).press("Enter");
    await input(page).blur();
    expect(state.lookup).toHaveLength(0);
    expect(state.tracking).toHaveLength(0);
    await expect(train(page)).toHaveValue("12004");
    await button(page).focus();
    await page.keyboard.press("Enter");
    await expect(train(page)).toHaveValue("12309");
    expect(state.lookup).toEqual([{ body: { train_number: "12309" }, key: undefined, method: "POST" }]);
    expect(state.tracking).toHaveLength(0);
    expect(await saved(page)).toBeNull();
    await expect(from(page)).toHaveValue(state.reply.stops[0].station.code);
    await expect(to(page)).toHaveValue(state.reply.stops.at(-1).station.code);
    await expect(train(page).locator("option")).toHaveCount(10);
    await page.getByLabel("Boarding date").fill("2026-12-20");
    await page.getByLabel("No time-sensitive plans").check();
    await capture(page, info, `lookup-mock-${layout}-controls`);
    await start(page).click();
    await expect(page.getByRole("heading", { name: "Predicted arrival", exact: true })).toBeVisible();
    expect(state.tracking).toHaveLength(1);
    expect(state.tracking[0].key).toBeTruthy();
    expect(state.tracking[0].body).toEqual({ train_number: "12309", boarding_date: "2026-12-20",
      boarding_station: state.reply.stops[0].station.code, destination_station: state.reply.stops.at(-1).station.code,
      commitment: { type: "none" } });
    await expect(page.getByRole("heading", { name: "Weather ahead" })).toBeVisible();
    await capture(page, info, `lookup-mock-${layout}-result`);
  });
}

test("manual syntax errors never submit or alter the selected journey", async ({ page }) => {
  await train(page).selectOption("12004");
  for (const number of ["", "1234", "123456", "abcde", "12309 "]) {
    await input(page).fill(number);
    await button(page).click();
    await expect(page.getByRole("alert")).toContainText("five-digit");
    await expect(train(page)).toHaveValue("12004");
  }
  expect(state.lookup).toHaveLength(0);
  expect(state.tracking).toHaveLength(0);
});

test("rapid activation is serialized, duplicate lookups do not duplicate inventory", async ({ page }) => {
  let release;
  state.hold = new Promise(resolve => { release = resolve; });
  await input(page).fill("12309");
  await button(page).evaluate(el => { el.click(); el.click(); el.click(); });
  await expect(page.getByRole("button", { name: "Looking up..." })).toBeDisabled();
  await expect.poll(() => state.lookup.length).toBe(1);
  release();
  await expect(train(page)).toHaveValue("12309");
  await button(page).click();
  await expect(page.getByRole("status")).toContainText("Loaded 12309");
  await expect(train(page).locator('option[value="12309"]')).toHaveCount(1);
  expect(state.lookup).toHaveLength(2);
  state.reply = lookupSchedule("12004");
  await input(page).fill("12004");
  await button(page).click();
  await expect(train(page)).toHaveValue("12004");
  await expect(train(page).locator('option[value="12004"]')).toHaveCount(1);
  await expect(train(page).locator("option")).toHaveCount(10);
});

test("an older inventory reload must finish before another lookup can select its route", async ({ page }) => {
  await train(page).selectOption("12004");
  await input(page).fill("12309");
  let release;
  state.inventoryHold = new Promise(resolve => { release = resolve; });
  await page.getByRole("button", { name: "Reload available trains" }).click();
  await expect(button(page)).toBeDisabled();
  await button(page).evaluate(el => el.click());
  expect(state.lookup).toHaveLength(0);
  release();
  await expect(button(page)).toBeEnabled();
  await button(page).click();
  await expect(train(page)).toHaveValue("12309");
});

for (const edit of ["train", "route", "number", "date", "commitment", "reload"]) {
  test(`late lookup cannot overwrite newer ${edit} choice`, async ({ page }) => {
    await train(page).selectOption("12004");
    let release;
    state.hold = new Promise(resolve => { release = resolve; });
    await input(page).fill("12309");
    await button(page).click();
    await expect.poll(() => state.lookup.length).toBe(1);
    if (edit === "train") await train(page).selectOption("12003");
    if (edit === "route") await from(page).selectOption("GZB");
    if (edit === "number") await input(page).fill("12310");
    if (edit === "date") await page.getByLabel("Boarding date").fill("2026-12-20");
    if (edit === "commitment") await page.getByLabel("No time-sensitive plans").check();
    if (edit === "reload") await page.getByRole("button", { name: "Reload available trains" }).click();
    release();
    await expect(button(page)).toBeEnabled();
    await expect(train(page)).toHaveValue(edit === "train" ? "12003" : "12004");
    await expect(train(page).locator('option[value="12309"]')).toHaveCount(0);
    if (edit === "route") await expect(from(page)).toHaveValue("GZB");
    expect(state.lookup).toHaveLength(1);
    expect(state.tracking).toHaveLength(0);
  });
}

for (const [status, code, message] of [[404, "unsupported_train", "route is unavailable"],
  [409, "train_cancelled", "cancelled"], [400, "date_out_of_range", "origin date"],
  [422, "invalid_request", "five-digit"], [503, "provider_unavailable", "not retried"],
  [503, "provider_timeout", "not retried"], [503, "provider_rate_limited", "not retried"],
  [503, "quota_exhausted", "not retried"]]) {
  test(`safe lookup error ${status} ${code} preserves selection without retry`, async ({ page }) => {
    await train(page).selectOption("12004");
    state.error = [status, code];
    await input(page).fill("12309");
    await button(page).click();
    await expect(page.getByRole("alert")).toContainText(message);
    await expect(page.locator("main")).not.toContainText(/INTERNAL|quota|model|provider/i);
    await page.clock.fastForward(120000);
    expect(state.lookup).toHaveLength(1);
    await expect(train(page)).toHaveValue("12004");
    expect(state.tracking).toHaveLength(0);
  });
}

for (const failure of ["lost response", "timeout", "malformed", "missing response"]) {
  test(`${failure} preserves selection and never retries lookup`, async ({ page }) => {
    await train(page).selectOption("12004");
    if (failure === "lost response") state.lose = true;
    if (failure === "malformed") delete state.reply.stops[1].boarding_day_offset;
    if (failure === "missing response") state.reply = null;
    let release;
    if (failure === "timeout") state.hold = new Promise(resolve => { release = resolve; });
    await input(page).fill("12309");
    await button(page).click();
    await expect.poll(() => state.lookup.length).toBe(1);
    if (failure === "timeout") await page.clock.fastForward(35001);
    await expect(page.getByRole("alert")).toContainText(["lost response", "timeout"].includes(failure) ?
      "not retried" : "incomplete");
    if (release) release();
    await page.clock.fastForward(120000);
    expect(state.lookup).toHaveLength(1);
    await expect(train(page)).toHaveValue("12004");
  });
}

test("coverage and ordering block unsupported submits without excluding boarding stops", async ({ page }) => {
  state.reply.stops.forEach(s => { s.coverage = "none"; });
  await lookup(page);
  await expect(page.getByRole("alert")).toContainText("No supported destination");
  await expect(start(page)).toBeDisabled();
  const stops = state.reply.stops;
  stops[1].coverage = "baseline_only";
  stops.at(-1).coverage = "terminal_carry_forward";
  await button(page).click();
  await expect(to(page)).toHaveValue(stops.at(-1).station.code);
  await expect(from(page)).toHaveValue(stops[0].station.code);
  expect(await to(page).locator("option:not([disabled])").evaluateAll(options => options.map(o => o.value)))
    .toEqual([stops[1].station.code, stops.at(-1).station.code]);
  await from(page).selectOption(stops[1].station.code);
  await expect(to(page).locator(`option[value="${stops[1].station.code}"]`)).toHaveCount(0);
  expect(state.tracking).toHaveLength(0);
});

test("discovered departure offsets use IST midnight without changing passenger date", async ({ page }) => {
  state.reply.stops[0].boarding_day_offset = 0;
  state.reply.stops[1].boarding_day_offset = 1;
  await lookup(page);
  const date = page.getByLabel("Boarding date");
  await expect(date).toHaveAttribute("min", "2026-12-17");
  await date.fill("2026-12-17");
  await from(page).selectOption(state.reply.stops[1].station.code);
  await expect(date).toHaveValue("2026-12-17");
  await expect(date).toHaveAttribute("min", "2026-12-18");
  await expect(start(page)).toBeDisabled();
  await date.fill("2026-12-18");
  await page.clock.fastForward(12 * 60 * 60 * 1000);
  await expect(date).toHaveAttribute("min", "2026-12-19");
  await expect(date).toHaveAttribute("max", "2026-12-22");
  await expect(start(page)).toBeDisabled();
  expect(state.lookup).toHaveLength(1);
});

test("lookup success/failure and form unmount leave active journey and pending replacement untouched", async ({ page }) => {
  await train(page).selectOption("12004");
  await page.getByLabel("No time-sensitive plans").check();
  await start(page).click();
  await expect(page.getByRole("button", { name: "New search" })).toBeVisible();
  const active = await saved(page);
  await page.getByRole("button", { name: "New search" }).click();
  await lookup(page);
  expect(await saved(page)).toBe(active);
  await page.getByLabel("No time-sensitive plans").check();
  await start(page).click();
  await expect(page.getByRole("button", { name: "Stop and replace" })).toBeVisible();
  state.error = [503, "provider_timeout"];
  await button(page).click();
  await expect(page.getByRole("alert").filter({ hasText: "not retried" })).toBeVisible();
  await expect(page.getByRole("button", { name: "Stop and replace" })).toBeVisible();
  let release;
  state.hold = new Promise(resolve => { release = resolve; });
  state.error = null;
  await button(page).click();
  await expect.poll(() => state.lookup.length).toBe(3);
  await page.getByRole("button", { name: "Resume 12004" }).click();
  release();
  await expect(page.getByRole("button", { name: "New search" })).toBeVisible();
  expect(await saved(page)).toBe(active);
  expect(state.tracking).toHaveLength(1);
  expect(state.deletes).toBe(0);
});
