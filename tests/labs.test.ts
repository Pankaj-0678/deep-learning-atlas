import { expect, it } from "vitest";
import { labs } from "../components/labs/catalog";
import {
  attention,
  backprop,
  list,
  mm,
  sequence,
  softmax,
  sum,
  tr,
  type Matrix,
} from "../components/labs/math";
import {
  activation,
  convolution,
  optimize,
} from "../components/labs/classicMath";
import { batch, init, train } from "../components/labs/denseMath";
import { gateCell } from "../components/labs/gatesMath";
import {
  distribution,
  embeddingStep,
  positional,
  tokenize,
  trainEmbedding,
  initial,
} from "../components/labs/languageMath";
import {
  normalize,
  transformer,
  embedding,
  costs,
} from "../components/labs/transformerMath";
import {
  cloud,
  corrupt,
  reverseStep,
  scalarTrace,
  schedule,
} from "../components/labs/diffusionMath";

const diff = (fn: (v: number) => number, x: number) =>
  (fn(x + 1e-5) - fn(x - 1e-5)) / 2e-5;
function check(x: Matrix, gradient: Matrix, fn: (m: Matrix) => number) {
  x.forEach((row, i) =>
    row.forEach((v, j) => {
      const numerical = diff(
        (u) =>
          fn(x.map((r, a) => r.map((w, b) => (i === a && j === b ? u : w)))),
        v,
      );
      expect(gradient[i][j]).toBeCloseTo(numerical, 6);
    }),
  );
}

it("lists the 24 experiments once in numeric order", () => {
  expect(labs.map((l) => l.id)).toEqual(list(24, (i) => i + 1));
});

it("transposes and multiplies rectangular matrices", () => {
  const x = [
    [1, 2, 3],
    [3, 2, 1],
  ];
  expect(mm(x, tr(x))).toEqual([
    [14, 10],
    [10, 14],
  ]);
});
it("scales softmax without overflow", () => {
  expect(softmax([12345, -12345, 12345])).toEqual([0.5, 0, 0.5]);
  expect(softmax([-10, -10, -Infinity])).toEqual([0.5, 0.5, 0]);
});
it("differentiates scalar backprop and avoids a ReLU kink", () => {
  expect(backprop(0.5)).toMatchObject({ L: 0.5, dw: 6, du: 1, db: 3, dc: 1 });
  for (const x of [-1, 2])
    expect(backprop(0.5, x).dw).toBeCloseTo(
      diff((w) => backprop(w, x).L, 0.5),
      7,
    );
});
it("matches central differences through activations", () => {
  for (const name of ["Sigmoid", "Tanh", "ReLU", "Leaky ReLU"])
    for (const x of [-1, 0.0001, 2])
      expect(activation(name, x)[1]).toBeCloseTo(
        diff((u) => activation(name, u)[0], x),
        7,
      );
});
it("converges or overshoots depending on step size", () => {
  expect(optimize("Quadratic", 0.5, 1, "Gradient descent")[1].L).toBe(0);
  expect(
    optimize("Quadratic", 1.2, 3, "Gradient descent")[3].L,
  ).toBeGreaterThan(4);
  expect(optimize("Quadratic", 0.1, 1, "Adam")[1].x).toBeCloseTo(1.9, 7);
});
it("backpropagates and trains the two-hidden-layer XOR model", () => {
  const model = init(2, 4, 0.5, 0.3),
    name = "Tanh";
  const { loss, grad } = batch(model, name);
  for (const [i, layer] of model.entries())
    check(
      layer,
      grad[i],
      (r) =>
        batch(
          model.map((m, j) => (i === j ? r : m)),
          name,
        ).loss,
    );
  expect(train(model, name, 100).losses[100]).toBeLessThan(loss);
});
it("sums convolution gradients for overlapping, padded and strided patches", () => {
  const x = [
      [1, 2, 3],
      [4, 5, 6],
      [7, 8, 9],
    ],
    k = [
      [1, 0],
      [0.5, -0.5],
    ];
  for (const stride of [1, 2])
    for (const p of [0, 1]) {
      const { dx, dk } = convolution(x, k, stride, p);
      const loss = (a: Matrix, b: Matrix) =>
        sum(convolution(a, b, stride, p).out.flat());
      check(x, dx, (m) => loss(m, k));
      check(k, dk, (m) => loss(x, m));
    }
});
it("accumulates repeated word gradients in both tables and learns", () => {
  const x = initial,
    y = tr([initial.map((v) => -v[0]), initial.map((v) => v[1])]);
  const { dx, dy } = embeddingStep(x, y);
  check(x, dx, (m) => embeddingStep(m, y).loss);
  check(y, dy, (m) => embeddingStep(x, m).loss);
  expect(trainEmbedding(100).loss).toBeLessThan(trainEmbedding(0).loss);
});
it("differentiates a shared RNN weight over variable lengths", () => {
  for (const xs of [[1], [1, -1, 1], [0, 1, 1, -1, 0]]) {
    const f = (w: number) => sum(sequence(xs, w).map((v) => v.loss));
    expect(sequence(xs, 0.8)[0].total).toBeCloseTo(diff(f, 0.8), 7);
  }
});
it.each([true, false])("validates gate sensitivities with GRU=%s", (gru) => {
  const input = [0.8, 0.7, 0.4, -0.5, 0.9];
  check(
    [input.slice(0, gru ? 4 : 5)],
    [gateCell(gru, input).gradients],
    (v) => gateCell(gru, v[0]).h,
  );
});
it("applies pair merges in order without overlapping", () => {
  expect(tokenize("ooooo", "o+o, oo+oo")).toEqual(["oooo", "o"]);
});
it.each([true, false])("checks Q K V gradients for causal=%s", (causal) => {
  const q = [
      [1, 0],
      [0, 1],
      [1, 1],
    ],
    k = [
      [1, -1],
      [1, 0],
      [0.2, 0.3],
    ],
    v = [
      [0.5, 1],
      [0, 1],
      [1, -0.5],
    ];
  for (const i of [0, 1, 2]) {
    const { dq, dk, dv, weights } = attention(q, k, v, i, causal);
    check(q, dq, (m) => attention(m, k, v, i, causal).out[i][0]);
    check(k, dk, (m) => attention(q, m, v, i, causal).out[i][0]);
    check(v, dv, (m) => attention(q, k, m, i, causal).out[i][0]);
    if (causal) expect(weights[0]).toEqual([1, 0, 0]);
  }
});
it("matches gradients through layer normalization and a whole decoder", () => {
  const x = [0.3, -0.7, 1, 0.4];
  check(
    [x],
    [normalize(x).backward([0, 0, 1, 0])],
    (m) => normalize(m[0]).y[2],
  );
  check(
    embedding,
    transformer(embedding, 1).gradients[0],
    (m) => transformer(m, 1).loss,
  );
});
it("normalizes truncated distributions and produces unit position pairs", () => {
  expect(distribution([1, 2, 3], 0.1, 1, 1)).toEqual([0, 0, 1]);
  expect(sum(distribution([0, 1, 0.5, 2], 1, 3, 0.9))).toBeCloseTo(1, 8);
  expect(Math.hypot(...positional(7, 6).slice(2, 4))).toBeCloseTo(1, 8);
});
it("checks forward marginal, DDPM posterior variance and deterministic DDIM", () => {
  const a = schedule(2, 0.2, true);
  expect(a[2]).toBeCloseTo(0.72, 8);
  const x = corrupt(2, 0.72, -0.4);
  const ddpm = reverseStep(x, 2, 0.72, 0.9, 1, true);
  expect(ddpm.noise).toBeCloseTo(-0.4, 8);
  expect(ddpm.sigma2).toBeCloseTo((0.1 / 0.28) * 0.2, 8);
  expect(reverseStep(x, 2, 0.72, 0.9, 1, false).sample).toBeCloseTo(
    corrupt(2, 0.9, -0.4),
    8,
  );
  expect(reverseStep(x, 2, 0.72, 1, 1, true).sample).toBe(2);
  expect(scalarTrace(1, a, 39)).toEqual(scalarTrace(1, a, 39));
});
it("fits and applies the toy denoiser on independent samples", () => {
  const a = schedule(16, 0.25, true);
  const sim = cloud(a, 39);
  const err = (pred: Matrix) =>
    sum(
      pred.flatMap((r, i) => r.map((v, j) => (sim.forward[0][i][j] - v) ** 2)),
    );
  expect(err(sim.forward[4].map((x) => sim.predict(x, 4)))).toBeLessThan(
    err(sim.forward[4]),
  );
  expect(sim.reverse.flat(2).every(Number.isFinite)).toBe(true);
  expect(costs(32, 16, 4)[3][0]).toBe(3072);
});
