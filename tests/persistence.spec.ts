import { expect, test } from "@playwright/test";

test("backup, invalid import, cancelled reset and restoration", async ({
  page,
}) => {
  await page.goto("/lessons/curvature/");
  await expect(page.getByLabel("Dark theme")).toBeEnabled();
  await page.getByLabel("Bookmark lesson").click();
  await page.getByRole("radio").nth(1).check();
  await page.getByRole("button", { name: "Mark complete" }).click();
  await page.goto("/progress/");
  await expect(page.getByText(/1 of \d+ lessons completed/)).toBeVisible();
  const download = page.waitForEvent("download");
  await page.getByRole("link", { name: "Export progress" }).click();
  const backup = await (await download).path();
  const input = page.locator("input[type=file]");
  await input.setInputFiles({
    name: "broken.json",
    mimeType: "application/json",
    buffer: Buffer.from('{"saved":false}'),
  });
  await expect(page.getByText(/Invalid progress file/)).toBeVisible();
  const clear = page.getByRole("button", { name: "Reset progress" });
  page.once("dialog", (d) => d.dismiss());
  await clear.click();
  await expect(page.getByText(/1 of \d+ lessons completed/)).toBeVisible();
  page.once("dialog", (d) => d.accept());
  await clear.click();
  await expect(page.getByText(/0 of \d+ lessons completed/)).toBeVisible();
  page.once("dialog", (d) => d.accept());
  await input.setInputFiles(backup);
  await expect(page.getByText("Backup restored.")).toBeVisible();
  await page.goto("/lessons/curvature/");
  await expect(page.getByLabel("Bookmark lesson")).toHaveAttribute(
    "aria-pressed",
    "true",
  );
  await expect(page.getByRole("radio").nth(1)).toBeChecked();
  await expect(page.getByText("Completed · Undo")).toBeVisible();
});

test("worker reports exceptions, limits output and discards interpreter state", async ({
  page,
}) => {
  await page.goto("/lessons/backprop/#code");
  await expect(page.getByLabel("Dark theme")).toBeEnabled();
  await page.getByRole("button", { name: "Edit", exact: true }).click();
  const source = page.getByLabel("Python code");
  const run = page.getByRole("button", { name: "Run Python" });
  const output = page.locator(".output");
  await source.fill("saved_in_run_one = 7\nprint('a' * 13000)");
  await run.click();
  await expect(output).toContainText("Output limited to 12,000 characters.", {
    timeout: 31000,
  });
  expect((await output.textContent())?.length).toBeLessThan(12100);
  await source.fill("print(saved_in_run_one)");
  await run.click();
  await expect(output).toContainText("NameError", { timeout: 31000 });
  await page.getByLabel("Reset code").click();
  await expect(output).toHaveCount(0);
});
