import { test, expect } from "@playwright/test";
import { mkdir } from "node:fs/promises";
import { join } from "node:path";
import { liveInventory } from "../test-fixtures/live-inventory.js";
import { tracking } from "../test-fixtures/backend.js";

const api = "http://127.0.0.1:8000";
const key = "fog-mode.backend.tracking.v1";
let state;
test.beforeEach(async ({ context, page }) => {
  state = { inventory: liveInventory(), posts: [], deletes: 0, error: null, refreshError: null, unsupported: false };
  await page.clock.install({ time: new Date("2026-12-19T06:30:00Z") });
  await context.route("**/*", async route => {
    const request = route.request();
    const url = new URL(request.url());
    if (url.origin === api) {
      let body;
      let status = 200;
      if (url.pathname === "/api/v1/trains") body = state.inventory;
      else if (url.pathname === "/api/v1/stations") body = { stations: [] };
      else if (request.method() === "DELETE") { state.deletes++; status = 204; }
      else if (url.pathname.startsWith("/api/v1/tracking")) {
        const create = request.method() === "POST";
        if (create) state.posts.push({ body: request.postDataJSON(), key: request.headers()["idempotency-key"] });
        const error = create ? state.error : state.refreshError;
        if (error) { body = { error: { code: error } }; status = 409; }
        else {
          body = tracking(state.posts.at(-1).body, "live_baseline");
          if (state.unsupported) {
            body.assessment.supported = false;
            body.assessment.unsupported_reason = { code: "date_out_of_range" };
            body.monitoring = { state: "final", reason: "unsupported", session_closed: true };
          }
        }
      } else throw new Error(`Unexpected mock API path: ${url.pathname}`);
      await route.fulfill({ status, json: status === 204 ? undefined : body });
    } else if (url.origin === "http://localhost:5173") await route.continue();
    else await route.abort("blockedbyclient");
  });
  await page.goto("/");
  await expect(page.getByText("Backend live · No demo fallback", { exact: true })).toBeVisible();
  await expect(page.getByRole("option", { name: /12004/ })).toBeAttached();
});

async function select(page, number = "12398") {
  await page.getByLabel("Train name or number").selectOption(number);
  await page.getByLabel("No time-sensitive plans").check();
}
const saved = page => page.evaluate(key => JSON.parse(localStorage.getItem(key)), key);
async function start(page) {
  await page.getByRole("button", { name: "Start tracking", exact: true }).click();
}
async function capture(page, info, name) {
  const dir = process.env.FOG_EVIDENCE_DIR;
  if (dir) await mkdir(dir, { recursive: true });
  await page.evaluate(() => document.fonts.ready);
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
  expect(await page.locator("img").evaluateAll(images => images.every(image => image.complete && image.naturalWidth > 0))).toBe(true);
  await page.screenshot({ path: dir ? join(dir, `${name}.png`) : info.outputPath(`${name}.png`), fullPage: true });
}

for (const [layout, width, height] of [["desktop", 1440, 1000], ["tablet", 768, 1024], ["mobile", 390, 844]]) {
  test(`actual eight-train metadata: eligible defaults, ordering and ${layout} layout (mock live)`, async ({ page }, info) => {
    await page.setViewportSize({ width, height });
    for (const train of state.inventory.trains) {
      await select(page, train.number);
      const stops = state.inventory.stops[train.number];
      const eligible = stops.slice(1).filter(s => s.coverage !== "none");
      await expect(page.getByLabel("To", { exact: true })).toHaveValue(eligible.at(-1).station.code);
      expect(await page.getByLabel("From", { exact: true }).locator("option:not([disabled])").evaluateAll(options =>
        options.map(option => option.value))).toEqual(stops.slice(0, -1).map(s => s.station.code));
      expect(await page.getByLabel("To", { exact: true }).locator("option:not([disabled])").evaluateAll(options =>
        options.map(option => option.value))).toEqual(eligible.map(s => s.station.code));
      await start(page);
      await expect(page.getByRole("heading", { name: "Predicted arrival", exact: true })).toBeVisible();
      expect(state.posts.at(-1).body.destination_station).toBe(eligible.at(-1).station.code);
      expect(state.posts.at(-1).body).not.toHaveProperty("origin_date");
      await expect(page.getByRole("heading", { name: "Weather ahead" })).toBeVisible();
      await expect(page.getByText("Weather information is unavailable. No sample weather is substituted.")).toBeVisible();
      await expect(page.locator("main")).not.toContainText(/INTERNAL|model|quota/i);
      if (train.number === "12398") await capture(page, info, `mock-live-${layout}`);
      await page.getByRole("button", { name: "Stop tracking", exact: true }).click();
      await expect(page.getByRole("button", { name: "Stop tracking", exact: true })).toHaveCount(0);
      await page.getByRole("button", { name: "New search" }).click();
    }
    expect(state.posts).toHaveLength(8);
    expect(state.deletes).toBe(8);
  });
}

test("long-distance uncovered tails have no downstream destination; missing metadata is not guessed", async ({ page }, info) => {
  for (const number of ["12398", "12454", "12302"]) {
    await select(page, number);
    const stops = state.inventory.stops[number];
    await page.getByLabel("From", { exact: true }).selectOption(stops.at(-2).station.code);
    await expect(page.getByRole("alert")).toContainText("No supported destination");
    await expect(page.getByRole("button", { name: "Start tracking", exact: true })).toBeDisabled();
  }
  const stops = state.inventory.stops["12004"];
  stops[0].coverage = "none";
  stops[1].coverage = "future";
  delete stops[2].coverage;
  await page.getByRole("button", { name: "Reload available trains" }).click();
  await select(page, "12004");
  await expect(page.getByLabel("From", { exact: true })).toHaveValue(stops[0].station.code);
  await expect(page.getByLabel("To", { exact: true }).locator(`option[value="${stops[1].station.code}"]`)).toHaveCount(0);
  await expect(page.getByLabel("To", { exact: true }).locator(`option[value="${stops[2].station.code}"]`)).toHaveCount(0);
  await start(page);
  await expect(page.getByRole("heading", { name: "Predicted arrival", exact: true })).toBeVisible();
  expect(state.posts.at(-1).body.boarding_station).toBe(stops[0].station.code);
  await page.getByRole("button", { name: "Stop tracking", exact: true }).click();
  await expect(page.getByRole("button", { name: "Stop tracking", exact: true })).toHaveCount(0);
  await page.getByRole("button", { name: "New search" }).click();
  await select(page, "12004");
  delete stops[0].boarding_day_offset;
  await page.getByRole("button", { name: "Reload available trains" }).click();
  await expect(page.getByRole("alert")).toContainText("Boarding-date information is unavailable");
  expect(state.posts).toHaveLength(1);
  await capture(page, info, "mock-live-missing-metadata");
});

for (const [code, message] of [["train_cancelled", "cancelled for the selected journey date"],
  ["train_not_started", "available after departure"]]) {
  test(`${code}: initial rejection clears operation, refresh pauses but keeps cancellation (mock live)`, async ({ page }, info) => {
    await select(page);
    state.error = code;
    await start(page);
    await expect(page.getByRole("alert")).toContainText(message);
    await capture(page, info, `mock-live-${code}`);
    expect(await saved(page)).toBeNull();
    expect(state.posts).toHaveLength(1);
    await expect(page.getByRole("button", { name: "Retry tracking", exact: true })).toHaveCount(0);
    state.error = null;
    await start(page);
    await expect(page.getByRole("heading", { name: "Predicted arrival", exact: true })).toBeVisible();
    expect(state.posts[0].key).not.toBe(state.posts[1].key);
    state.refreshError = code;
    await page.getByRole("button", { name: "Refresh now" }).click();
    await expect(page.getByRole("alert")).toContainText(message);
    expect((await saved(page)).status).toBe("paused");
    await page.clock.fastForward(600000);
    expect(state.posts).toHaveLength(2);
    await page.getByRole("button", { name: "Stop tracking", exact: true }).click();
    await expect(page.getByRole("button", { name: "Stop tracking", exact: true })).toHaveCount(0);
    expect(state.deletes).toBe(1);
  });
}

test("live date limits change with boarding departure offset and IST midnight, without silently changing date", async ({ page }, info) => {
  await select(page, "12454");
  const date = page.getByLabel("Boarding date");
  await expect(date).toHaveAttribute("min", "2026-12-17");
  await expect(date).toHaveAttribute("max", "2026-12-20");
  await date.fill("2026-12-17");
  await page.getByLabel("From", { exact: true }).selectOption("SBDR");
  await expect(date).toHaveValue("2026-12-17");
  await expect(date).toHaveAttribute("min", "2026-12-18");
  await expect(page.getByRole("alert").filter({ hasText: "Check your boarding date" })).toBeVisible();
  await expect(page.getByRole("button", { name: "Start tracking", exact: true })).toBeDisabled();
  await date.fill("2026-12-18");
  await page.clock.fastForward(12 * 60 * 60 * 1000);
  await expect(date).toHaveAttribute("min", "2026-12-19");
  await expect(page.getByRole("button", { name: "Start tracking", exact: true })).toBeDisabled();
  expect(state.posts).toHaveLength(0);
  await capture(page, info, "mock-live-date-and-uncovered-tail");
});

test("actual HTTP200 date_out_of_range shape has meaningful copy and no saved session on create or refresh", async ({ page }) => {
  await select(page);
  state.unsupported = true;
  await start(page);
  await expect(page.locator(".risk-panel").filter({ hasText: "Check your boarding date" })).toBeVisible();
  expect(await saved(page)).toBeNull();
  await page.getByRole("button", { name: "New search" }).click();
  await select(page);
  state.unsupported = false;
  await start(page);
  await expect(page.getByRole("button", { name: "Refresh now" })).toBeVisible();
  state.unsupported = true;
  await page.getByRole("button", { name: "Refresh now" }).click();
  await expect(page.locator(".risk-panel").filter({ hasText: "Check your boarding date" })).toBeVisible();
  expect(await saved(page)).toBeNull();
  expect(state.deletes).toBe(0);
  expect(state.posts[0].key).not.toBe(state.posts[1].key);
});

test("live personal commitment and manual connecting train preserve privacy and fresh transfer buffer", async ({ page }) => {
  for (const type of ["personal", "connection"]) {
    await select(page, "12004");
    if (type === "personal") {
      await page.getByLabel("Personal commitment", { exact: true }).check();
      await page.getByLabel("Commitment time (IST)").fill("16:00");
    } else {
      await page.getByLabel("Connecting train", { exact: true }).check();
      await page.getByLabel("Connecting train number").fill("99999");
      await page.getByLabel("Departure time (IST)").fill("16:00");
      await page.getByLabel("Connecting station code").fill("LKO");
      await expect(page.getByLabel("Transfer buffer (minutes)")).toHaveValue("");
      await page.getByLabel("Transfer buffer (minutes)").fill("65");
    }
    await start(page);
    await expect(page.getByRole("heading", { name: type === "personal" ? "Personal commitment" : "Connection assessment" })).toBeVisible();
    await expect(page.locator("main")).not.toContainText(/27%|INTERNAL|model|quota/i);
    expect(state.posts.at(-1).body.commitment.type).toBe(type);
    if (type === "connection") expect(state.posts.at(-1).body.commitment).toMatchObject({
      connecting_train: "99999", connecting_station: "LKO", buffer_minutes: 65,
    });
    await page.getByRole("button", { name: "Stop tracking", exact: true }).click();
    await expect(page.getByRole("button", { name: "Stop tracking", exact: true })).toHaveCount(0);
    await page.getByRole("button", { name: "New search" }).click();
  }
});
