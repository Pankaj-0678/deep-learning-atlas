import { test, expect } from "@playwright/test";
test("learn, search and persist", async ({ page }) => {
  const missing: string[] = [];
  page.on("response", (response) => {
    if (response.status() >= 400) missing.push(response.url());
  });
  await page.goto("/");
  const loss = page.locator("output");
  const initial = await loss.textContent();
  await page.getByLabel("Step forward").click();
  await expect(loss).not.toHaveText(initial!);
  await page.getByRole("link", { name: "Start learning" }).click();
  await page.getByLabel("Bookmark lesson").click();
  await page.getByRole("radio").nth(1).check();
  await expect(page.getByText("Correct.", { exact: true })).toBeVisible();
  await page.getByRole("button", { name: "Mark complete" }).click();
  await page.getByLabel("Dark theme").click();
  await expect(page.locator("html")).toHaveClass(/dark/);
  await page.reload();
  await expect(page.locator("html")).toHaveClass(/dark/);
  await expect(page.getByLabel("Bookmark lesson")).toHaveAttribute(
    "aria-pressed",
    "true",
  );
  await expect(page.getByRole("radio").nth(1)).toBeChecked();
  await expect(page.getByText("Completed · Undo")).toBeVisible();
  await page.keyboard.press("Control+k");
  await page.getByRole("searchbox").fill("dh_next");
  await expect(page.locator('dialog a[href="/lessons/bptt/"]')).toBeVisible();
  await page.keyboard.press("Escape");
  await page.goto("/bookmarks/");
  await expect(page.locator('main a[href="/lessons/intro/"]')).toBeVisible();
  expect(missing).toEqual([]);
});
test("isolated Python", async ({ page }) => {
  await page.goto("/lessons/backprop/");
  await expect(page.locator(".source .active")).toHaveCount(1);
  await page.getByRole("button", { name: "Run Python" }).click();
  await expect(page.locator(".output")).not.toHaveText(/Starting/, {
    timeout: 30000,
  });
  await expect(page.locator(".output")).not.toHaveText(
    /Error|Stopped|Could not|without printed/i,
  );
  await page.getByRole("button", { name: "Edit", exact: true }).click();
  await page.locator("textarea").fill("while True: pass");
  await page.getByRole("button", { name: "Run Python" }).click();
  await page.getByRole("button", { name: "Cancel", exact: true }).click();
  await expect(page.locator(".output")).toHaveText("Cancelled.");
  await page.getByRole("button", { name: "NumPy", exact: true }).click();
  await page.getByRole("button", { name: "Run Python" }).click();
  await expect(page.locator(".output")).not.toHaveText(/Starting/, {
    timeout: 30000,
  });
  await expect(page.locator(".output")).not.toHaveText(
    /Error|Stopped|Could not|without printed/i,
  );
});
for (const width of [360, 390, 768, 1024, 1440, 1920])
  test("layouts " + width, async ({ page }) => {
    await page.setViewportSize({ width, height: 960 });
    for (const url of [
      "/",
      "/lessons/attention/",
      "/curriculum/",
      "/labs/14/",
    ]) {
      await page.goto(url);
      await page.evaluate(() => document.fonts.ready);
      expect(
        await page.evaluate(() => document.documentElement.scrollWidth),
      ).toBeLessThanOrEqual(width);
      await page.screenshot({
        path: "artifacts/" + width + url.replaceAll("/", "-") + ".png",
      });
    }
    if (width < 800) {
      await page.getByLabel("Navigation", { exact: true }).click();
      await page.locator(".drawer").getByText("Curriculum").click();
      await expect(page).toHaveURL(/curriculum/);
    }
  });
