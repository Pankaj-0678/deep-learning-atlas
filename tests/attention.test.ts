import { expect, it } from "vitest";
import {
  checkEmbedding,
  previewStep,
  traceHead,
  type Head,
} from "../components/labs/attentionMath";
import type { Matrix } from "../components/labs/math";

const identity = [
  [1, 0],
  [0, 1],
];
const example: Head = {
  x: [
    [1, 0],
    [0, 1],
    [1, 1],
  ],
  w: [identity, identity, identity],
  probe: 0,
  causal: false,
  training: false,
};

it("reproduces the three-word NumPy probe and its first training step", () => {
  const trace = traceHead(example);
  expect(trace.z).toBeCloseTo(0.80222418536, 10);
  expect(trace.paths.map((path) => +path[0][0].toFixed(6))).toEqual([
    0.11219, 0.056095, 0.401112,
  ]);
  expect(trace.dx[0][0]).toBeCloseTo(0.56939701, 8);
  const head = { ...example, training: true };
  const { objective, dw } = traceHead(head);
  expect(objective).toBeCloseTo(0.32178182179, 10);
  expect(previewStep(head, dw, 0).objective).toBe(objective);
  expect(previewStep(head, dw, 0.01).objective).toBeCloseTo(0.31516403029, 10);
  expect(previewStep(head, dw, 3).objective).toBeGreaterThan(objective);
  expect(traceHead(head).dw).toEqual(dw);
});

it("distinguishes a masked weight's partial from its score derivative", () => {
  const trace = traceHead({ ...example, causal: true });
  expect(trace.dp[0][2]).toBe(1);
  expect(trace.ds[0][2]).toBe(0);
  expect(trace.dx[2]).toEqual([0, 0]);
  expect(trace.dw[0].flat().every((g) => g === 0)).toBe(true);
  expect(trace.dw[1].flat().every((g) => g === 0)).toBe(true);
  expect(trace.dw[2][0][0]).toBe(1);
});

it.each([true, false])(
  "checks repeated embeddings with causal mask %s",
  (causal) => {
    const head = {
      ...example,
      x: [
        [1, 0],
        [0, 1],
        [1, 0],
      ],
      causal,
    };
    const { dx } = traceHead(head);
    const check = checkEmbedding(head, dx, ["red", "blue", "red"], "red");
    expect(check.positions).toEqual([0, 2]);
    expect(check.gradient).toBeCloseTo(causal ? 1 : 1.02660408, 8);
    expect(check.numerical).toBeCloseTo(check.gradient, 9);
    if (causal) expect(dx[2][0]).toBe(0);
  },
);

function checkMatrix(matrix: Matrix, gradient: Matrix, evaluate: () => number) {
  const h = 1e-5;
  matrix.forEach((row, i) =>
    row.forEach((value, j) => {
      row[j] = value + h;
      const plus = evaluate();
      row[j] = value - h;
      const minus = evaluate();
      row[j] = value;
      expect(gradient[i][j]).toBeCloseTo((plus - minus) / (2 * h), 8);
    }),
  );
}

it.each([false, true])(
  "checks every projection and input for training=%s",
  (training) => {
    // Non-identity matrices exercise transposes. Value width differs from key width.
    for (const causal of [false, true]) {
      const head: Head = {
        x: [
          [1, 0],
          [0.5, -1],
          [-1, 0.5],
        ],
        w: [
          [
            [1, 0.2],
            [0.3, -1],
          ],
          [
            [0.2, 0.4],
            [-0.25, 0.5],
          ],
          [[-0.4], [0.8]],
        ],
        probe: 1,
        causal,
        training,
      };
      const { dx, dw, z } = traceHead(head);
      expect(z).toBeLessThan(0);
      const evaluate = () => traceHead(head).objective;
      checkMatrix(head.x, dx, evaluate);
      head.w.forEach((w, i) => checkMatrix(w, dw[i], evaluate));
    }
  },
);
