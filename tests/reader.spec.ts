import { test, expect } from "@playwright/test";

test("module questions preserve answers and scope retries", async ({
  page,
}) => {
  await page.goto("/mastery/");
  await expect(page.getByLabel("Dark theme")).toBeEnabled();
  const m = page.locator("#practice-8"),
    first = m.locator("fieldset").first();
  await first.getByText("Second hint").click();
  await expect(first.getByText(/two separate operand edges/)).toBeVisible();
  await first.getByRole("radio").first().check();
  await expect(first.getByText("Try again.")).toBeVisible();
  await first.getByRole("radio").nth(1).check();
  await expect(m.getByText("1 of 4 attempted · 1 correct")).toBeVisible();
  await page.locator("#practice-4").getByRole("radio").nth(2).check();
  await page.reload();
  await expect(first.getByRole("radio").nth(1)).toBeChecked();
  await m.getByText("Retry this module").click();
  await expect(m.getByText("0 of 4 attempted · 0 correct")).toBeVisible();
  await expect(
    page.locator("#practice-4").getByText("1 of 3 attempted · 1 correct"),
  ).toBeVisible();
  await first.getByRole("link").click();
  await expect(page).toHaveURL(/lessons\/autograd\//);
});

for (const [id, needle] of [
  ["backprop", "dw · 1 × 1"],
  ["rnn", "Time 3"],
  ["bptt", "dh_next · 1 × 1"],
  ["attention", "dx · 3 × 2"],
  ["embeddings", "dE · 3 × 2"],
  ["batched-dense", "dw · 3 × 2"],
]) {
  test("walk through real NumPy values in " + id, async ({ page }) => {
    await page.setViewportSize({ width: 390, height: 850 });
    await page.goto("/lessons/" + id + "/#code");
    await expect(page.locator(".source .active")).toHaveCount(1);
    await page.getByRole("button", { name: "NumPy", exact: true }).click();
    await expect(
      page.getByRole("button", { name: "NumPy", exact: true }),
    ).toHaveAttribute("aria-pressed", "true");
    const selector = page.getByLabel("Explained line");
    await page.getByRole("button", { name: "Run Python" }).click();
    const output = page.locator(".output");
    await expect(output).not.toContainText("Starting", { timeout: 31000 });
    await expect(output).not.toContainText(
      /Error|Stopped|Could not|without printed/i,
    );
    const lines = await selector.locator("option").count();
    let found = false;
    for (let i = 0; i < lines; i++) {
      await selector.selectOption({ index: i });
      const snapshot = page.locator(".snapshots");
      await expect(snapshot).toContainText("·");
      await expect(page.locator(".source .active")).toHaveCount(1);
      const code = await page.locator(".walkthrough code").innerText();
      await expect(page.locator(".source .active")).toContainText(code);
      if ((await snapshot.innerText()).includes(needle)) found = true;
    }
    expect(found).toBe(true);
    if (id === "bptt") {
      await expect(page.locator(".snapshots b")).toHaveText([
        "Time 3",
        "Time 2",
        "Time 1",
      ]);
      await page
        .locator(".walkthrough")
        .screenshot({ path: "artifacts/bptt-reader.png" });
      await page.getByRole("button", { name: "Edit", exact: true }).click();
      await page.getByLabel("Python code").fill("print('custom program')");
      await page.getByRole("button", { name: "View original" }).click();
      await expect(page.locator(".snapshots")).toHaveCount(0);
      await page.getByRole("button", { name: "Run Python" }).click();
      await expect(output).toHaveText("custom program", { timeout: 30000 });
      await page.getByLabel("Reset code").click();
      await expect(output).toHaveCount(0);
    }
    expect(
      await page.evaluate(() => document.documentElement.scrollWidth),
    ).toBeLessThanOrEqual(390);
  });
}

test("shared weights and signed curvature", async ({ page }) => {
  await page.goto("/labs/23/");
  await expect(
    page.getByText("Weighted gradient 1 · equal average 1.5"),
  ).toBeVisible();
  await page.getByLabel("Weight row 3 column 1").click();
  await expect(
    page.getByText("Weighted gradient -0.5 · equal average -1.125"),
  ).toBeVisible();
  await page.getByLabel("Split after").selectOption("Reading 1");
  await expect(
    page.getByText(/Weighted gradient -0.5 · equal average 0/),
  ).toBeVisible();
  await page.getByText("Reset lab").click();
  await expect(
    page.getByText("Weighted gradient 1 · equal average 1.5"),
  ).toBeVisible();
  await page.goto("/labs/24/");
  await expect(
    page.getByText(/Initial slope -13.6 · directional curvature 19.28/),
  ).toBeVisible();
  await page.getByText("Saddle · descending").click();
  await expect(page.getByText(/directional curvature -16/)).toBeVisible();
  await page
    .getByRole("slider", { name: "Rotate direction in degrees" })
    .fill("45");
  await expect(page.getByText(/quadratic correction vanishes/)).toBeVisible();
  await expect(page.locator("polyline[points*=NaN]")).toHaveCount(0);
  await page.getByText("Saddle · ascending").click();
  await expect(page.getByText(/directional curvature 16/)).toBeVisible();
  await page.getByText("Minimum · tangent").click();
  await expect(page.getByText(/quadratic correction vanishes/)).toBeVisible();
});

test("follow one update, truncated history and masked keys", async ({
  page,
}) => {
  await page.goto("/labs/5/");
  await page.getByRole("button", { name: "Apply update", exact: true }).click();
  await expect(page.getByText(/Mean loss 0.141246/)).toBeVisible();
  await page.goto("/labs/10/");
  await page.getByLabel("Gradient history").selectOption("2");
  await expect(
    page.getByText(/Total loss 3.228872 · dWhh -0.664096/),
  ).toBeVisible();
  await page.getByText(/Apply update to Whh/).click();
  await expect(page.getByText(/Total loss 3.228872/)).toHaveCount(0);
  await page.getByText("Try exploding gradients").click();
  await page.getByText("Reset lab").click();
  await page.goto("/labs/14/");
  await page.getByText(/Trace the gradient from/).click();
  await page.getByLabel("Differentiate").selectOption({ index: 1 });
  await expect(page.getByText(/Loss 0.321782 → 0.315164/)).toBeVisible();
  await page.getByLabel("Differentiate").selectOption({ index: 0 });
  await page.getByLabel("Sentence").fill("red blue red");
  await expect(page.getByText(/1.026604/).first()).toBeVisible();
  await page.getByLabel("Inspect key and input").selectOption({ index: 2 });
  await page.getByText("Causal mask off").click();
  await expect(page.getByText(/This key is masked/)).toBeVisible();
});
