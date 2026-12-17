import { expect, it } from "vitest";
import {
  batchTrace,
  checkParameter,
  gradientStep,
  initialParameters as initial,
} from "../components/labs/backpropMath";

it("updates all four parameters simultaneously using the original weights", () => {
  const { loss, gradient, rows } = batchTrace(initial, [2]);
  expect(loss).toBe(0.5);
  expect(rows[0]).toMatchObject({ dx: 1.5, dz: 3, dh: 3, dy: 1 });
  expect(gradient).toEqual({ w: 6, b: 3, u: 1, c: 1 });
  const next = gradientStep(initial, gradient, 0.01, true);
  expect(next).toEqual({ w: 0.44, b: -0.03, u: 2.99, c: -1.01 });
  expect(batchTrace(next, [2]).loss).toBeCloseTo(0.141246125, 10);
  const wOnly = gradientStep(initial, gradient, 0.01, false);
  expect(wOnly).toEqual({ ...initial, w: 0.44 });
  expect(batchTrace(wOnly, [2]).loss).toBeCloseTo(0.2048, 10);
  expect(initial.w).toBe(0.5);
});

it("retains the output bias path when the hidden unit closes", () => {
  const next = gradientStep(
    initial,
    batchTrace(initial, [2]).gradient,
    1,
    true,
  );
  const { loss, gradient } = batchTrace(next, [2]);
  expect(loss).toBe(4.5);
  expect(gradient).toEqual({ w: 0, b: 0, u: 0, c: -3 });
});

it("averages two losses once and verifies all four gradients", () => {
  const xs = [2, -2];
  const { loss, rows, gradient } = batchTrace(initial, xs);
  expect(loss).toBe(1.25);
  expect(rows[1].dy).toBe(-1);
  expect(rows[1].contribution.c).toBe(-1);
  expect(gradient).toEqual({ w: 3, b: 1.5, u: 0.5, c: -0.5 });
  for (const key of ["w", "b", "u", "c"] as const) {
    const check = checkParameter(initial, xs, key, 1e-5);
    expect(check.crosses).toBe(false);
    expect(check.numerical).toBeCloseTo(gradient[key], 8);
  }
});

it("detects only perturbations which can switch the gate", () => {
  const atCorner = { ...initial, w: 0 };
  expect(checkParameter(initial, [2], "w", 1).crosses).toBe(true);
  expect(checkParameter(initial, [2], "w", 0.5).crosses).toBe(true);
  expect(checkParameter(atCorner, [2], "w", 0.001).crosses).toBe(true);
  expect(checkParameter(atCorner, [2], "c", 0.001).crosses).toBe(false);
  expect(checkParameter(initial, [0], "w", 0.001).crosses).toBe(false);
  expect(checkParameter(initial, [0], "b", 0.001).crosses).toBe(true);
  expect(checkParameter(initial, [2], "w", 0.001).numerical).toBeCloseTo(6, 10);
});
