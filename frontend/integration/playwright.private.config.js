import { defineConfig } from "@playwright/test";
import base from "./playwright.config.js";

export default defineConfig({
  ...base,
  projects: [{ name: "h6-serialized", testMatch: "h6-acceptance.spec.js", grep: /@private/ }],
});
