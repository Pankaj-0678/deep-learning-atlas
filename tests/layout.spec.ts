import { test, expect } from "@playwright/test";
import { labs } from "../components/labs/catalog";

test("every lab opens with real controls and resets at phone width", async ({
  page,
}) => {
  await page.setViewportSize({ width: 360, height: 860 });
  const errors: string[] = [];
  page.on("pageerror", (error) => errors.push(error.message));
  for (const lab of labs) {
    await page.goto("/labs/" + lab.id + "/");
    await expect(page.getByLabel("Dark theme")).toBeEnabled();
    await expect(page.getByRole("heading", { level: 1 })).toHaveText(lab.title);
    const main = page.locator("main");
    const reset = main.getByRole("button", { name: "Reset lab" });
    await expect(reset).toBeVisible();
    const count = await main.locator("button,input,select").count();
    expect(count, lab.title).toBeGreaterThan(1);
    await reset.click();
    await expect(main).not.toContainText(/\bNaN\b|undefined/);
    expect(
      await page.evaluate(() => document.documentElement.scrollWidth),
      lab.title,
    ).toBeLessThanOrEqual(360);
  }
  expect(errors).toEqual([]);
});

for (const width of [360, 390, 768, 1024, 1440, 1920]) {
  test("worked lessons and labs at " + width, async ({ page }) => {
    await page.setViewportSize({ width, height: 940 });
    await page.emulateMedia({ reducedMotion: "reduce" });
    const errors: string[] = [];
    page.on("pageerror", (error) => errors.push(error.message));
    for (const slug of [
      "lessons/curvature",
      "lessons/batched-dense",
      "mastery",
      "labs/5",
      "labs/10",
      "labs/23",
      "labs/24",
    ]) {
      await page.goto("/" + slug + "/");
      if (width === 390 || width === 1024) {
        if (slug === "lessons/curvature") {
          await page.getByLabel("Dark theme").click();
        }
        await expect(page.locator("html")).toHaveClass(/dark/);
      }
      await page.evaluate(() => document.fonts.ready);
      if (slug.startsWith("labs/")) {
        await page.getByText("Reset lab").click();
        await expect(page.locator("main")).not.toContainText("NaN");
      }
      expect(
        await page.evaluate(() => document.documentElement.scrollWidth),
        slug,
      ).toBeLessThanOrEqual(width);
      if (slug === "labs/23" || slug === "labs/24") {
        await page.evaluate(() =>
          window.scrollTo({ top: 0, behavior: "instant" }),
        );
        await page.screenshot({
          fullPage: true,
          path: "artifacts/" + width + "-" + slug.replace("/", "-") + ".png",
        });
      }
    }
    expect(errors).toEqual([]);
  });
}
