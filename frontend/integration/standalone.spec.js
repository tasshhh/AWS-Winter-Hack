import { test, expect } from "@playwright/test";
import { pathToFileURL } from "node:url";
import { resolve } from "node:path";

test("standalone production singlefile runs fully offline, restores and stops without backend calls", async ({ page, context }) => {
  await context.setOffline(true);
  const network = [];
  page.on("request", r => { if (/^https?:/.test(r.url())) network.push(r.url()); });
  await page.goto(pathToFileURL(resolve("dist/index.html")).href);
  await expect(page.getByRole("heading", { name: "See through the fog." })).toBeVisible();
  await expect(page.getByRole("button", { name: "Look up train", exact: true })).toHaveCount(0);
  await expect(page.getByRole("combobox", { name: "Train name or number" })).toHaveAttribute("type", "text");
  await page.getByRole("combobox", { name: "Train name or number" }).fill("Lucknow Mail");
  await expect(page.getByLabel("From", { exact: true })).toBeEnabled();
  await page.getByRole("button", { name: /Try sample/ }).click();
  await page.getByLabel("No time-sensitive plans").check();
  await page.getByRole("button", { name: "Predict arrival", exact: true }).click();
  await expect(page.getByRole("heading", { name: "Predicted arrival", exact: true })).toBeVisible();
  await expect(page.locator(".tracking-bar")).toContainText("Standalone demo");
  await page.reload();
  await expect(page.getByRole("heading", { name: "Predicted arrival", exact: true })).toBeVisible();
  await page.getByRole("button", { name: "Stop tracking", exact: true }).click();
  await expect(page.locator(".tracking-bar")).toContainText("Demo tracking stopped");
  await page.setViewportSize({ width: 390, height: 844 });
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
  await page.evaluate(() => document.fonts.ready);
  expect(await page.locator("img").evaluateAll(images => images.every(image => image.complete && image.naturalWidth > 0))).toBe(true);
  expect(network).toEqual([]);
});

test("standalone production replay reaches and retains its final simulated result offline", async ({ page, context }) => {
  await context.setOffline(true);
  await page.clock.install();
  await page.goto(pathToFileURL(resolve("dist/index.html")).href);
  await page.getByRole("button", { name: /Try sample/ }).click();
  await page.getByLabel("Personal commitment", { exact: true }).check();
  await page.getByLabel("Commitment time (IST)").fill("23:00");
  await page.getByRole("button", { name: "Predict arrival", exact: true }).click();
  await expect(page.getByRole("heading", { name: "Predicted arrival", exact: true })).toBeVisible();
  await page.clock.fastForward(6 * 3600000);
  await expect(page.getByRole("heading", { name: "Simulated arrival" })).toBeVisible();
  await expect(page.getByRole("heading", { name: "Final demo assessment" })).toBeVisible();
  await expect(page.getByRole("button", { name: "Stop tracking", exact: true })).toHaveCount(0);
  await page.reload();
  await expect(page.getByRole("heading", { name: "Final demo assessment" })).toBeVisible();
});
