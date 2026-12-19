import { test, expect } from "@playwright/test";

const api = "http://127.0.0.1:8000";
test.beforeEach(async ({ page, request }) => {
  const clock = await request.post(`${api}/__test__/clock?minutes=0`);
  expect(await clock.json()).toMatchObject({ test_harness: "fixture-clock-only" });
  expect(await (await request.get(`${api}/health`)).json()).toMatchObject({ data_mode: "fixture", live_railway_configured: false });
  await page.goto("/");
  await expect(page.getByRole("option", { name: /12004/ })).toBeAttached();
  await page.getByLabel("Train name or number").selectOption("12004");
  await page.getByLabel("Boarding date").fill("2026-12-19");
  await page.getByLabel("From", { exact: true }).selectOption("NDLS");
  await page.getByLabel("To", { exact: true }).selectOption("CNB");
});

async function start(page) {
  const created = page.waitForResponse(r => r.url() === `${api}/api/v1/tracking` && r.request().method() === "POST");
  await page.getByRole("button", { name: "Start tracking", exact: true }).click();
  const response = await created;
  return { key: response.request().headers()["idempotency-key"], body: response.request().postDataJSON(),
    result: await response.json() };
}

async function advance(page, request, minutes, id) {
  await request.post(`${api}/__test__/clock?minutes=${minutes}`);
  const updated = page.waitForResponse(r => r.url().endsWith(`/tracking/${id}`));
  await page.getByRole("button", { name: "Refresh now" }).click();
  return (await updated).json();
}

for (const type of ["none", "personal"]) {
  test(`real clock-controlled fixture ${type} journey completes and app retains final result without polling`, async ({ page, request }) => {
    await page.getByLabel(type === "none" ? "No time-sensitive plans" : "Personal commitment", { exact: true }).check();
    if (type === "personal") await page.getByLabel("Commitment time (IST)").fill("16:00");
    const { result } = await start(page);
    const final = await advance(page, request, 240, result.session_id);
    expect(final.assessment.journey_status).toBe("completed");
    expect(final.assessment.destination.actual_arrival).toBe("2026-12-19T15:15:00+05:30");
    expect(final.monitoring).toMatchObject({ state: "final", session_closed: true,
      reason: type === "none" ? "journey_completed" : "commitment_assessed" });
    await expect(page.getByRole("heading", { name: "Actual arrival", exact: true })).toBeVisible();
    await expect(page.getByRole("button", { name: "Refresh now" })).toHaveCount(0);
    let trackingCalls = 0;
    page.on("request", r => { if (r.url().includes("/api/v1/tracking")) trackingCalls++; });
    await page.reload();
    await expect(page.getByText("Final journey result", { exact: false })).toBeVisible();
    expect(trackingCalls).toBe(0);
    expect((await request.get(`${api}/api/v1/tracking/${result.session_id}`)).status()).toBe(404);
  });
}

test("real clock-controlled fixture uncertain connection remains active until backend monitoring window ends", async ({ page, request }) => {
  await page.getByLabel("Connecting train", { exact: true }).check();
  await page.getByLabel("Connecting train number").fill("99999");
  await page.getByLabel("Departure time (IST)").fill("16:00");
  const { result } = await start(page);
  const uncertain = await advance(page, request, 241, result.session_id);
  expect(uncertain.monitoring).toMatchObject({ state: "active", reason: "connection_uncertain" });
  expect(uncertain.assessment.commitment.risk_level).toBe("unknown");
  await expect(page.getByRole("button", { name: "Refresh now" })).toBeVisible();
  await expect(page.getByText("Outcome unconfirmed", { exact: true })).toBeVisible();
  const final = await advance(page, request, 360, result.session_id);
  expect(final.monitoring).toMatchObject({ state: "final", reason: "monitoring_window_ended", session_closed: true });
  await expect(page.getByText("Monitoring limit reached", { exact: false })).toBeVisible();
  await expect(page.getByRole("button", { name: "Refresh now" })).toHaveCount(0);
});
