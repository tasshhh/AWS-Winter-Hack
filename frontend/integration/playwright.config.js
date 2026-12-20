import { defineConfig } from "@playwright/test";

export default defineConfig({
  testDir: ".",
  workers: 1,
  timeout: 60000,
  reporter: "list",
  outputDir: "../test-results",
  use: { baseURL: "http://localhost:5173", viewport: { width: 1440, height: 1000 },
    trace: "retain-on-failure" },
  projects: [
    { name: "h6-mocked", testMatch: "h6-acceptance.spec.js", grepInvert: /@private/ },
    { name: "service-contract", testMatch: "browser-contract.spec.js" },
    { name: "app", testMatch: "app.spec.js" },
    { name: "fixture-clock", testMatch: "app-clock.spec.js" },
    { name: "standalone", testMatch: "standalone.spec.js" },
    { name: "live-mocked", testMatch: "live.spec.js", use: { timezoneId: "America/Los_Angeles" } },
    { name: "lookup-mocked", testMatch: "lookup.spec.js", use: { timezoneId: "America/Los_Angeles" } },
  ],
});
