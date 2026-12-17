import { defineConfig } from "@playwright/test";
export default defineConfig({
  testMatch: "*.spec.ts",
  workers: 1,
  expect: { timeout: 15000 },
  timeout: 65000,
  use: { baseURL: "http://127.0.0.1:4173" },
  webServer: {
    command: "python scripts/serve.py",
    port: 4173,
    reuseExistingServer: true,
  },
});
