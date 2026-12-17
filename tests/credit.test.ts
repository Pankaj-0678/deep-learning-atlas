import { expect, it } from "vitest";
import { credit, weights, taylor } from "../components/labs/creditMath";
import { guideFor } from "../scripts/guides.mjs";
import { stageSegments } from "../scripts/export.mjs";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";

it("stages static navigation payloads without overwriting conflicting files", () => {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), "atlas-export-"));
  const nested = path.join(root, "intro", "__next.lessons", "$d$id");
  const flat = path.join(root, "intro", "__next.lessons.$d$id.__PAGE__.txt");
  try {
    fs.mkdirSync(nested, { recursive: true });
    fs.writeFileSync(path.join(nested, "__PAGE__.txt"), "example");
    expect(stageSegments(root)).toBe(1);
    expect(fs.readFileSync(flat, "utf8")).toBe("example");
    expect(stageSegments(root)).toBe(0);
    fs.writeFileSync(flat, "different");
    expect(() => stageSegments(root)).toThrow(/Conflicting/);
    expect(fs.readFileSync(flat, "utf8")).toBe("different");
  } finally {
    fs.rmSync(root, { recursive: true, force: true });
  }
});

it("accounts for two output paths, gate blocking and unequal batches", () => {
  const batch = credit(0, 0, 1, 2);
  expect(batch.loss).toBe(0.75);
  expect(batch.prediction).toEqual([
    [2, 3.5, 4],
    [0, 3, 4],
  ]);
  expect(batch.columns.map((c) => c.contribution)).toEqual([0, 0, 1]);
  expect(batch.columns[0].paths).toEqual([1 / 6, -1 / 6]);
  expect(batch.columns[1].dh).toBeCloseTo(-1 / 3);
  expect(batch.columns[1].dz).toBe(0);
  expect(batch.weighted).toBe(1);
  expect(batch.naive).toBe(1.5);
  expect(credit(2, 0, 1, 2).naive).toBe(-1.125);
});

it("all six derivatives match independent perturbations under both splits", () => {
  weights.forEach((r, i) =>
    r.forEach((w, j) => {
      for (const split of [1, 2])
        for (const change of [-0.13, 0, 0.18]) {
          const v = w + change;
          const f = (u: number) => credit(i, j, u, split);
          const estimate = (f(v + 1e-5).loss - f(v - 1e-5).loss) / 2e-5;
          expect(f(v).dw[i][j]).toBeCloseTo(estimate, 8);
          expect(f(v).weighted).toBeCloseTo(estimate, 8);
        }
    }),
  );
});

it("checks directional rates against symmetric differences beyond the presets", () => {
  for (const [x, y] of [
    [2, 3],
    [0, 0],
    [2, 4],
    [-1, 3],
  ])
    for (const [a, b] of [
      [3, 4],
      [1, 1],
      [1, -1],
      [1, -2],
    ]) {
      const { actual, loss, curvature, slope } = taylor(x, y, a, b);
      const h = 0.001;
      expect((actual(h) - actual(-h)) / (2 * h)).toBeCloseTo(slope, 4);
      expect((actual(h) + actual(-h) - 2 * loss) / h ** 2).toBeCloseTo(
        curvature,
        4,
      );
    }
  expect(taylor(2, 3, 3, 4).quadratic(0.1)).toBeCloseTo(2.7364);
  expect(taylor(2, 4, 1, -2).actual(0.5)).toBeCloseTo(0.01);
  expect(() => taylor(2, 3, 0, 0)).toThrow();
});

it("fails the build on missing or ambiguous walkthrough statements", () => {
  expect(() => guideFor("backprop-numpy", "")).toThrow(/guide anchor/);
  expect(() =>
    guideFor("backprop-numpy", "z = w @ x + b\nz = w @ x + b"),
  ).toThrow(/guide anchor/);
});
