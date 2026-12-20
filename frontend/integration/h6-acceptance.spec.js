import { test, expect } from "@playwright/test";
import { existsSync, readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { join } from "node:path";
import { liveInventory } from "../test-fixtures/live-inventory.js";

test.use({ timezoneId: "America/Los_Angeles" });

const API_ORIGIN = "http://127.0.0.1:8000";
const APP_ORIGIN = "http://localhost:5173";
const TRACKING_KEY = "fog-mode.backend.tracking.v1";
const EVIDENCE_DIR = process.env.TRANSITQ_EVIDENCE_DIR ||
  fileURLToPath(new URL("../../backend/dist/evidence/", import.meta.url));
const REAL_TRACKING_PATH = join(EVIDENCE_DIR, "real_h4_h6_tracking.json");

function liveMlInventory() {
  const inv = liveInventory();
  inv.data_mode = "live_ml";
  return inv;
}

/**
 * Deterministic canonical H6 TrackingState:
 *   D=180, M=30 -> p=12.79% -> 13%, warning (priority 5)
 *   H4 ETA = 17:30:00 IST -> offsets (-26.48564863874527, +36.35763574609552)
 *   lower = 17:03:30.861082 IST (~17:04), upper = 18:06:21.458145 IST (~18:06)
 *   connecting departure = 18:15 IST, buffer = 15 minutes -> latest safe = 18:00 IST
 */
function canonicalH6Tracking(overrides = {}) {
  const base = {
    session_id: "trk_h6_canonical",
    created_at: "2026-12-20T15:00:00+05:30",
    expires_at: "2026-12-21T15:00:00+05:30",
    refresh_after_seconds: 600,
    new_session: true,
    replayed: false,
    monitoring: {
      state: "active",
      reason: "journey_in_progress",
      final_by: null,
      session_closed: false,
    },
    assessment: {
      supported: true,
      train_number: "12004",
      train_name: "Lucknow Shatabdi Express",
      journey_id: "12004-2026-12-20",
      origin_date: "2026-12-20",
      boarding_date: "2026-12-20",
      boarding_station: { code: "NDLS", name: "New Delhi" },
      destination_station: { code: "CNB", name: "Kanpur Central" },
      generated_at: "2026-12-20T15:00:00+05:30",
      prediction_as_of: "2026-12-20T14:55:00+05:30",
      data_mode: "live_ml",
      journey_status: "in_progress",
      current: {
        last_station: { code: "GZB", name: "Ghaziabad" },
        last_reported_at: "2026-12-20T14:55:00+05:30",
        delay_minutes: 30,
      },
      destination: {
        station: { code: "CNB", name: "Kanpur Central" },
        scheduled_arrival: "2026-12-20T16:45:00+05:30",
        carry_forward_arrival: "2026-12-20T17:15:00+05:30",
        predicted_arrival: "2026-12-20T17:30:00+05:30",
        predicted_delay_minutes: 45,
        model_arrival: "2026-12-20T17:30:00+05:30",
        prediction_interval: {
          lower: "2026-12-20T17:03:30.861082+05:30",
          upper: "2026-12-20T18:06:21.458145+05:30",
          nominal_coverage: 0.8,
          method: "h6_u1_duration",
        },
        actual_arrival: null,
        prediction_status: "available",
      },
      predictions: [
        {
          station: { code: "CNB", name: "Kanpur Central" },
          scheduled_arrival: "2026-12-20T16:45:00+05:30",
          predicted_arrival: "2026-12-20T17:30:00+05:30",
          predicted_delay_minutes: 45,
          state: "upcoming",
          basis: "trained_model",
        },
      ],
      weather: {
        source: { mode: "live", source: "unavailable", freshness: "unavailable" },
        points: [],
      },
      commitment: {
        type: "connection",
        available: true,
        priority: 5,
        commitment_time: "2026-12-20T18:15:00+05:30",
        buffer_minutes: 15,
        latest_safe_station_arrival: "2026-12-20T18:00:00+05:30",
        predicted_arrival: "2026-12-20T17:30:00+05:30",
        margin_minutes: 30.0,
        risk_level: "warning",
        connection_status: "pending",
        actual_arrival: null,
        risk_basis: "h6_empirical_fixed_deadline",
        calibrated: false,
        sigma_minutes: 30.0,
        thresholds: {
          warning_percent: 10,
          critical_percent: 30,
          warning_margin_minutes: 38.4,
          critical_margin_minutes: 15.7,
          basis: "h6_empirical_fixed_deadline",
        },
        miss_probability_percent: 13,
        probability_kind: "h6_empirical_fixed_deadline",
        advice: "INTERNAL_MODEL_QUOTA_ADVICE_SENTINEL",
        connection: {
          train_number: "99999",
          boarding_station: { code: "CNB", name: "Kanpur Central" },
          boarding_station_text: "CNB",
          departure: {
            passenger_entered: "2026-12-20T18:15:00+05:30",
            departure_state: "not_checked",
            entered_time_suspect: false,
            already_departed: false,
            scheduled_verified: false,
            used: "2026-12-20T18:15:00+05:30",
            used_source: "passenger_entered",
            model_support: { supported: false, reason: "INTERNAL_MODEL_QUOTA_SENTINEL" },
          },
        },
      },
      alerts: {
        tracking_session: "trk_h6_canonical",
        deduplicated: true,
        new: [
          {
            level: "warning",
            probability_percent: 13,
            probability_kind: "h6_empirical_fixed_deadline",
            message: "INTERNAL_QUOTA_MODEL_MESSAGE",
            at: "2026-12-20T15:00:00+05:30",
          },
        ],
        recent: [
          {
            level: "warning",
            probability_percent: 13,
            probability_kind: "h6_empirical_fixed_deadline",
            message: "INTERNAL_QUOTA_MODEL_MESSAGE",
            at: "2026-12-20T15:00:00+05:30",
          },
        ],
      },
      stale: false,
      refresh_after_seconds: 600,
      warnings: ["INTERNAL_QUOTA_WARNING_FOR_MODEL_CHECK"],
      debug: {
        prediction_method: "trained_model",
        model_version: "H4_s1_k10:fe262467bc76",
        requested_mode: "live_ml",
        effective_mode: "live_ml",
        diagnostics: ["INTERNAL_MODEL_QUOTA_DIAGNOSTIC"],
      },
    },
  };
  return structuredClone({ ...base, ...overrides });
}

async function setupOfflineRoutes(context, page, { clockIso, getTracking, refreshStatus = 200 }) {
  const stats = { posts: 0, gets: 0, deletes: 0, blockedExternal: 0 };
  await page.clock.install({ time: new Date(clockIso) });
  await context.route("**/*", async route => {
    const req = route.request();
    const url = new URL(req.url());
    if (url.origin === API_ORIGIN) {
      if (url.pathname === "/api/v1/trains") {
        await route.fulfill({ status: 200, json: liveMlInventory() });
        return;
      }
      if (url.pathname === "/api/v1/stations") {
        await route.fulfill({ status: 200, json: { stations: [{ code: "CNB", name: "Kanpur Central" }] } });
        return;
      }
      if (req.method() === "DELETE" && url.pathname.startsWith("/api/v1/tracking/")) {
        stats.deletes++;
        await route.fulfill({ status: 204 });
        return;
      }
      if (req.method() === "POST" && url.pathname === "/api/v1/tracking") {
        stats.posts++;
        const payload = getTracking(req.postDataJSON(), "POST");
        await route.fulfill({ status: 200, json: payload });
        return;
      }
      if (req.method() === "GET" && url.pathname.startsWith("/api/v1/tracking/")) {
        stats.gets++;
        const status = typeof refreshStatus === "function" ? refreshStatus() : refreshStatus;
        if (status !== 200) {
          await route.fulfill({ status, json: { error: { code: "provider_unavailable" } } });
          return;
        }
        const payload = getTracking(null, "GET");
        await route.fulfill({ status: 200, json: payload });
        return;
      }
      throw new Error(`Unexpected API path: ${req.method()} ${url.pathname}`);
    }
    if (url.origin === APP_ORIGIN) {
      await route.continue();
      return;
    }
    stats.blockedExternal++;
    await route.abort("blockedbyclient");
  });
  await page.goto("/");
  await expect(page.getByText("Backend live · No demo fallback", { exact: true })).toBeVisible();
  await expect(page.getByRole("option", { name: /12004/ })).toBeAttached();
  return stats;
}

async function submitConnectionForm(page, { date, time, buffer = "15", train = "99999", station = "CNB" }) {
  await page.getByLabel("Train name or number").selectOption("12004");
  await page.getByLabel("Boarding date").fill(date);
  await page.getByLabel("From", { exact: true }).selectOption("NDLS");
  await page.getByLabel("To", { exact: true }).selectOption("CNB");
  await page.getByLabel("Connecting train", { exact: true }).check();
  await page.getByLabel("Connecting train number").fill(train);
  await page.getByLabel("Connecting station code").fill(station);
  await page.getByLabel("Departure date").fill(date);
  await page.getByLabel("Departure time (IST)").fill(time);
  await page.getByLabel("Transfer buffer (minutes)").fill(buffer);
  await page.getByRole("button", { name: "Start tracking", exact: true }).click();
}

async function submitPersonalForm(page, { date, time, buffer = "15", priority = "5" }) {
  await page.getByLabel("Train name or number").selectOption("12004");
  await page.getByLabel("Boarding date").fill(date);
  await page.getByLabel("From", { exact: true }).selectOption("NDLS");
  await page.getByLabel("To", { exact: true }).selectOption("CNB");
  await page.getByLabel("Personal commitment", { exact: true }).check();
  await page.getByLabel("Commitment date").fill(date);
  await page.getByLabel("Commitment time (IST)").fill(time);
  await page.getByLabel("Travel buffer (minutes)").fill(buffer);
  await page.locator("#priority").fill(priority);
  await page.getByRole("button", { name: "Start tracking", exact: true }).click();
}

async function assertNoForbiddenWords(page) {
  await expect(page.locator("main")).not.toContainText(/\b(model|quota)\b/i);
  await expect(page.locator("main")).not.toContainText(/model|quota/i);
}

test("@private real serialized H4+H6 TrackingState renders interval, empirical risk, and clean layout", async ({ context, page }) => {
  expect(existsSync(REAL_TRACKING_PATH), `Missing real H4+H6 evidence JSON at ${REAL_TRACKING_PATH}`).toBe(true);
  const realState = JSON.parse(readFileSync(REAL_TRACKING_PATH, "utf-8"));
  expect(realState.assessment.data_mode).toBe("live_ml");
  expect(realState.assessment.destination.prediction_interval).toBeTruthy();
  expect(realState.assessment.commitment.probability_kind).toBe("h6_empirical_fixed_deadline");

  await setupOfflineRoutes(context, page, {
    clockIso: realState.assessment.generated_at,
    getTracking: () => realState,
  });

  await submitConnectionForm(page, {
    date: realState.assessment.boarding_date,
    time: "12:55",
    buffer: String(realState.assessment.commitment.buffer_minutes),
    train: realState.assessment.commitment.connection.train_number,
    station: realState.assessment.commitment.connection.boarding_station_text,
  });

  await expect(page.getByRole("heading", { name: "Predicted arrival", exact: true })).toBeVisible();
  await expect(page.getByText("Historical 80% arrival range", { exact: true })).toBeVisible();
  const pct = realState.assessment.commitment.miss_probability_percent;
  const pctLabel = pct === 0 ? "<1%" : pct === 100 ? ">99%" : `${pct}%`;
  await expect(page.getByText(`Estimated connection risk · ${pctLabel}`, { exact: true })).toBeVisible();
  await assertNoForbiddenWords(page);
});

test("canonical 17:04–18:06 IST, 13% warning, connection copy, desktop & mobile screenshots", async ({ context, page }, testInfo) => {
  const canonical = canonicalH6Tracking();
  await setupOfflineRoutes(context, page, {
    clockIso: "2026-12-20T09:30:00Z", // 15:00 IST
    getTracking: () => canonical,
  });

  await page.setViewportSize({ width: 1440, height: 1000 });
  await submitConnectionForm(page, { date: "2026-12-20", time: "18:15", buffer: "15" });

  await expect(page.getByRole("heading", { name: "Predicted arrival", exact: true })).toBeVisible();
  await expect(page.locator(".arrival-interval-label")).toHaveText("Historical 80% arrival range");
  await expect(page.locator(".arrival-interval-range")).toHaveText("17:04–18:06 IST");
  await expect(page.locator(".empirical-risk-headline")).toHaveText("Estimated connection risk · 13%");
  await expect(page.locator(".empirical-risk-copy")).toContainText("18:15 IST (passenger-entered time)");
  await expect(page.locator(".empirical-risk-copy")).toContainText("15 minutes to transfer");
  await expect(page.locator(".risk-top .risk-level")).toHaveText("Early warning");
  await expect(page.locator(".risk-alerts")).toContainText("13% historical estimate");
  await assertNoForbiddenWords(page);

  await page.evaluate(() => document.fonts.ready);
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
  await page.screenshot({ path: testInfo.outputPath("h6-acceptance-desktop.png"), fullPage: true });

  await page.setViewportSize({ width: 390, height: 844 });
  await page.evaluate(() => document.fonts.ready);
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
  await page.screenshot({ path: testInfo.outputPath("h6-acceptance-mobile.png"), fullPage: true });
});

test("connection live_estimate vs personal copy (no train wording) and priority 5 vs 1 tier badge", async ({ context, page }) => {
  let current = canonicalH6Tracking();
  current.assessment.commitment.connection.departure.used_source = "live_estimate";
  current.assessment.commitment.connection.departure.departure_state = "pending";

  await setupOfflineRoutes(context, page, {
    clockIso: "2026-12-20T09:30:00Z",
    getTracking: () => current,
  });

  // 1) Connection with live_estimate
  await submitConnectionForm(page, { date: "2026-12-20", time: "18:15", buffer: "15" });
  await expect(page.locator(".empirical-risk-headline")).toHaveText("Estimated connection risk · 13%");
  await expect(page.locator(".empirical-risk-copy")).toContainText("18:15 IST (live railway estimate)");
  await expect(page.locator(".risk-top .risk-level")).toHaveText("Early warning");
  await assertNoForbiddenWords(page);

  await page.getByRole("button", { name: "Stop tracking", exact: true }).click();
  await page.getByRole("button", { name: "New search" }).click();

  // 2) Personal priority 1: same 13%, server tier "normal", no train wording in personal copy
  current = canonicalH6Tracking();
  current.session_id = "trk_h6_personal_p1";
  current.assessment.commitment = {
    ...current.assessment.commitment,
    type: "personal",
    priority: 1,
    risk_level: "normal",
    connection: null,
    connection_status: null,
  };
  await submitPersonalForm(page, { date: "2026-12-20", time: "18:15", buffer: "15", priority: "1" });
  await expect(page.locator(".empirical-risk-headline")).toHaveText("Risk of arriving too late for your plans · 13%");
  await expect(page.locator(".empirical-risk-copy")).toContainText("15-minute travel allowance");
  await expect(page.locator(".empirical-risk-copy")).not.toContainText(/train|transfer/i);
  await expect(page.locator(".risk-top .risk-level")).toHaveText("Below alert threshold");
  await assertNoForbiddenWords(page);
});

test("boundary percentages 0% -> <1% and 100% -> >99% on risk panel and alerts", async ({ context, page }) => {
  let current = canonicalH6Tracking();
  await setupOfflineRoutes(context, page, {
    clockIso: "2026-12-20T09:30:00Z",
    getTracking: () => current,
  });

  for (const [pct, tier, expected] of [
    [0, "normal", "<1%"],
    [100, "critical", ">99%"],
  ]) {
    current = canonicalH6Tracking();
    current.session_id = `trk_h6_pct_${pct}`;
    current.assessment.commitment.miss_probability_percent = pct;
    current.assessment.commitment.risk_level = tier;
    current.assessment.alerts.new[0].probability_percent = pct;
    current.assessment.alerts.new[0].level = tier;
    current.assessment.alerts.recent[0].probability_percent = pct;
    current.assessment.alerts.recent[0].level = tier;

    await submitConnectionForm(page, { date: "2026-12-20", time: "18:15", buffer: "15" });
    await expect(page.locator(".empirical-risk-headline")).toHaveText(`Estimated connection risk · ${expected}`);
    await expect(page.locator(".risk-alerts")).toContainText(`${expected} historical estimate`);
    await assertNoForbiddenWords(page);

    await page.getByRole("button", { name: "Stop tracking", exact: true }).click();
    await page.getByRole("button", { name: "New search" }).click();
  }
});

test("midnight rollover shows IST dates in America/Los_Angeles and past lower bound stays unclipped", async ({ context, page }) => {
  // 1) Midnight rollover in America/Los_Angeles timezone
  let current = canonicalH6Tracking();
  current.assessment.generated_at = "2026-12-20T21:00:00+05:30";
  current.assessment.prediction_as_of = "2026-12-20T20:55:00+05:30";
  current.assessment.destination.predicted_arrival = "2026-12-20T23:50:00+05:30";
  current.assessment.destination.model_arrival = "2026-12-20T23:50:00+05:30";
  current.assessment.destination.prediction_interval = {
    lower: "2026-12-20T23:23:30.861082+05:30",
    upper: "2026-12-21T00:26:21.458145+05:30",
    nominal_coverage: 0.8,
    method: "h6_u1_duration",
  };
  current.assessment.commitment.commitment_time = "2026-12-21T00:35:00+05:30";
  current.assessment.commitment.latest_safe_station_arrival = "2026-12-21T00:20:00+05:30";
  current.assessment.commitment.connection.departure.used = "2026-12-21T00:35:00+05:30";

  await setupOfflineRoutes(context, page, {
    clockIso: "2026-12-20T15:30:00Z", // 21:00 IST (07:30 PST)
    getTracking: () => current,
  });

  await submitConnectionForm(page, { date: "2026-12-20", time: "23:55", buffer: "15" });
  const rangeText = await page.locator(".arrival-interval-range").textContent();
  expect(rangeText).toContain("20 Dec, 23:24");
  expect(rangeText).toContain("21 Dec, 00:26 IST");
  await expect(page.locator(".empirical-risk-copy")).toContainText("21 Dec, 00:35 IST");
  await expect(page.locator(".arrival-interval-note")).toHaveCount(0);

  await page.getByRole("button", { name: "Stop tracking", exact: true }).click();
  await page.getByRole("button", { name: "New search" }).click();

  // 2) Past lower bound keeps unclipped bound and qualifies as historical
  current = canonicalH6Tracking();
  current.session_id = "trk_h6_past_lower";
  current.assessment.generated_at = "2026-12-20T17:10:00+05:30";
  current.assessment.prediction_as_of = "2026-12-20T17:08:00+05:30";
  await submitConnectionForm(page, { date: "2026-12-20", time: "18:15", buffer: "15" });
  await expect(page.locator(".arrival-interval-range")).toHaveText("17:04–18:06 IST");
  await expect(page.locator(".arrival-interval-note")).toContainText(/historical/i);
  await assertNoForbiddenWords(page);
});

test("reload and restore from localStorage retains interval and empirical provenance", async ({ context, page }) => {
  const canonical = canonicalH6Tracking();
  let failGet = false;
  await setupOfflineRoutes(context, page, {
    clockIso: "2026-12-20T09:30:00Z",
    getTracking: () => canonical,
    refreshStatus: () => (failGet ? 503 : 200),
  });

  await submitConnectionForm(page, { date: "2026-12-20", time: "18:15", buffer: "15" });
  await expect(page.locator(".arrival-interval-range")).toHaveText("17:04–18:06 IST");
  await expect(page.locator(".empirical-risk-headline")).toHaveText("Estimated connection risk · 13%");

  // Verify persisted localStorage record contains interval & empirical provenance
  const persisted = await page.evaluate(k => JSON.parse(localStorage.getItem(k)), TRACKING_KEY);
  expect(persisted.assessment.destination.prediction_interval).toEqual({
    lower: "2026-12-20T17:03:30.861082+05:30",
    upper: "2026-12-20T18:06:21.458145+05:30",
    nominal_coverage: 0.8,
    method: "h6_u1_duration",
  });
  expect(persisted.assessment.commitment.probability_kind).toBe("h6_empirical_fixed_deadline");
  expect(persisted.assessment.commitment.miss_probability_percent).toBe(13);

  // Reload while GET refresh fails (503) -> UI must restore interval & empirical risk directly from localStorage
  failGet = true;
  await page.reload();
  await expect(page.locator(".arrival-interval-range")).toHaveText("17:04–18:06 IST");
  await expect(page.locator(".empirical-risk-headline")).toHaveText("Estimated connection risk · 13%");
  await assertNoForbiddenWords(page);

  // Reload while GET refresh succeeds -> still retains interval & empirical provenance
  failGet = false;
  await page.reload();
  await expect(page.locator(".arrival-interval-range")).toHaveText("17:04–18:06 IST");
  await expect(page.locator(".empirical-risk-headline")).toHaveText("Estimated connection risk · 13%");
  await assertNoForbiddenWords(page);
});

test("stale, missing model_arrival, unknown probability_kind, departed, and completed hide percentage and interval cleanly", async ({ context, page }) => {
  let current = canonicalH6Tracking();
  await setupOfflineRoutes(context, page, {
    clockIso: "2026-12-20T09:30:00Z",
    getTracking: () => current,
  });

  const cases = [
    {
      name: "stale",
      mutate: s => {
        s.assessment.stale = true;
      },
      expectInterval: false,
      expectPct: false,
    },
    {
      name: "missing_model_arrival",
      mutate: s => {
        s.assessment.destination.model_arrival = null;
      },
      expectInterval: false,
      expectPct: false,
    },
    {
      name: "unknown_probability_kind",
      mutate: s => {
        s.assessment.commitment.probability_kind = "unexpected_kind";
      },
      expectInterval: true,
      expectPct: false,
    },
    {
      name: "departed",
      mutate: s => {
        s.assessment.commitment.connection.departure.departure_state = "departed";
        s.assessment.commitment.risk_level = "missed";
      },
      expectInterval: true,
      expectPct: false,
    },
    {
      name: "completed",
      mutate: s => {
        s.assessment.journey_status = "completed";
        s.assessment.destination.actual_arrival = "2026-12-20T17:25:00+05:30";
        s.assessment.destination.prediction_status = "completed";
        s.assessment.commitment.risk_level = "feasible";
        s.monitoring = { state: "final", reason: "journey_completed", final_by: null, session_closed: true };
      },
      expectInterval: false,
      expectPct: false,
    },
  ];

  for (const tc of cases) {
    current = canonicalH6Tracking();
    current.session_id = `trk_gate_${tc.name}`;
    tc.mutate(current);

    await submitConnectionForm(page, { date: "2026-12-20", time: "18:15", buffer: "15" });
    await expect(page.locator(".risk-panel").first()).toBeVisible();

    if (tc.expectInterval) {
      await expect(page.locator(".arrival-interval")).toHaveCount(1);
    } else {
      await expect(page.locator(".arrival-interval")).toHaveCount(0);
    }

    if (tc.expectPct) {
      await expect(page.locator(".empirical-risk")).toHaveCount(1);
    } else {
      await expect(page.locator(".empirical-risk")).toHaveCount(0);
      await expect(page.locator(".risk-probability")).not.toContainText(/%/);
    }
    await assertNoForbiddenWords(page);

    if (tc.name !== "completed") {
      await page.getByRole("button", { name: "Stop tracking", exact: true }).click();
    }
    await page.getByRole("button", { name: "New search" }).click();
  }
});
