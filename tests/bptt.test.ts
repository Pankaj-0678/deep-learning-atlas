import { expect, it } from "vitest";
import { sequence } from "../components/labs/math";
import { compareGradients, sequenceLoss } from "../components/labs/bpttMath";

it("keeps the forward forecast while cutting only the return message", () => {
  const xs = [1, -1, 1];
  const { full, rows } = compareGradients(xs, 0.8, 0.5, 2);
  expect(sequenceLoss(rows)).toBeCloseTo(3.228872, 6);
  expect(rows.map((v) => v.p)).toEqual(full.map((v) => v.p));
  expect(rows.map((v) => v.cutBefore)).toEqual([false, false, true]);
  expect(full[1].future).toBeCloseTo(0.933473, 6);
  expect(rows[1].future).toBe(0);
  expect(rows[2].dw).toBeCloseTo(-0.151192, 6);
  expect(rows[1].dw).toBeCloseTo(-0.512904, 6);
  expect(rows[0].future).toBeCloseTo(-0.887921, 6);
  expect(rows[0].total).toBeCloseTo(-0.664096, 6);
  expect(full[0].total).toBeCloseTo(-0.239964644, 9);
  const updated = sequence(xs, 0.8 - 0.01 * full[0].total);
  expect(sequenceLoss(updated)).toBeCloseTo(3.22829962, 8);
});

it("checks every chunk size against perturbations with frozen boundary states", () => {
  for (const xs of [[1], [-1, 1], [1, 0, -1, 1, 0, -1, -1, 1]]) {
    for (const wh of [-1.4, 0, 0.7, 1.5]) {
      for (let k = 1; k <= xs.length; k++) {
        const { checks, rows } = compareGradients(xs, wh, -0.4, k);
        expect(checks).toHaveLength(k === xs.length ? 2 : 4);
        for (const [analytic, numerical] of checks) {
          expect(analytic).toBeCloseTo(numerical, 7);
        }
        rows.forEach((v, j) => {
          if (j > 0 && j % k === 0) expect(rows[j - 1].future).toBe(0);
          expect(v.total).toBeCloseTo(v.dw + (rows[j + 1]?.total ?? 0), 12);
        });
      }
    }
  }
});

it("detects a cut that affects only the input weight in the lesson fixture", () => {
  const xs = [1, -1, 1];
  const pairs = compareGradients(xs, 0.8, 0.5, 2).checks;
  const singles = compareGradients(xs, 0.8, 0.5, 1).checks;
  expect(pairs[2][0]).toEqual(singles[2][0]);
  expect(pairs[3][0]).toBeCloseTo(2.704481, 6);
  expect(singles[3][0]).toBeCloseTo(3.402785, 6);
});

it("isolates the final loss in a nonlinear recurrent path", () => {
  const xs = [1, -1, 1, -1, 1];
  const { rows } = compareGradients(xs, -0.7, 0.5, 3);
  // Restart from the selected h. Only the final chunk can affect the last loss.
  rows.forEach((row, i) => {
    if (i < 3) {
      expect(Math.abs(row.lastSignal)).toBe(0);
      return;
    }
    const lastLoss = (state: number) => {
      for (const x of xs.slice(i + 1)) state = Math.tanh(0.5 * x - 0.7 * state);
      return Math.log1p(Math.exp(2 * state));
    };
    const diff = (lastLoss(row.h + 1e-5) - lastLoss(row.h - 1e-5)) / 2e-5;
    expect(row.lastSignal).toBeCloseTo(diff, 8);
  });
});

it("distinguishes a growing state gradient from a zero parameter gradient", () => {
  for (const wh of [0.5, 2]) {
    const rows = sequence([1, -1, 1, -1, 1, -1, 1, -1], wh, 0);
    expect(rows[0].lastSignal).toBe(wh ** 7);
    expect(rows[0].total).toBe(0);
  }
});
