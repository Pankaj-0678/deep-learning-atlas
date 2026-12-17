import { dot, list, mm, softmax, sum, tr, type Matrix } from "./math";
import { positional } from "./languageMath";

export function normalize(row: number[]) {
  const avg = sum(row) / row.length,
    center = row.map((v) => v - avg);
  const std = Math.sqrt(dot(center, center) / row.length + 0.00001);
  const y = center.map((v) => v / std);
  function backward(g: number[]) {
    return g.map((v, i) => (v - (sum(g) + dot(y, g) * y[i]) / g.length) / std);
  }
  return { y, backward };
}

const readout = [
  [1, 0, -0.5],
  [0, 1, 0],
  [0.5, 0, 1],
  [-0.5, 0.5, 0.5],
];
export const embedding = [
  [1, 0, 0.5, 0],
  [0, 1, 0, 0.5],
  [1, 1, 0, 0],
];
const add = (x: Matrix, y: Matrix) =>
  x.map((r, i) => r.map((v, j) => v + y[i][j]));
const cat = (x: Matrix, y: Matrix) => x.map((r, i) => r.concat(y[i]));

// A pair of heads with identity projection on disjoint channel pairs.
function head(x: Matrix) {
  const s = Math.sqrt(2);
  const p = mm(x, tr(x)).map((r, i) =>
    softmax(r.map((v, j) => (j > i ? -Infinity : v / s))),
  );
  const out = mm(p, x);
  function backward(g: Matrix) {
    const dp = mm(g, tr(x));
    const dr = p.map((r, i) =>
      r.map((v, j) => (v * (dp[i][j] - dot(r, dp[i]))) / s),
    );
    return add(mm(tr(p), g), mm(add(dr, tr(dr)), x));
  }
  return { out, backward };
}

export function transformer(e: Matrix, scale: number) {
  const x = add(
    e,
    list(3, (i) => positional(i, 4).map((v) => v * scale)),
  );
  const first = (x: Matrix) => x.map((r) => r.slice(0, 2));
  const last = (x: Matrix) => x.map((r) => r.slice(2));
  const a = head(first(x)),
    b = head(last(x)),
    h = cat(a.out, b.out);
  const r = add(x, h);
  const norm = r.map(normalize),
    z = norm.map((v) => v.y);
  const f = z.map((row) => row.map(Math.tanh)),
    y = add(z, f);
  const logits = mm(y, readout),
    p = logits.map(softmax);
  const loss = -Math.log(p[2][0]);
  const dp = p.map((row, i) =>
    row.map((v, j) => (i === 2 && j === 0 ? -1 / v : 0)),
  );
  const dl = p.map((row, i) =>
    row.map((v, j) => (i === 2 ? v - Number(j === 0) : 0)),
  );
  const dy = mm(dl, tr(readout));
  const dz = dy.map((row, i) => row.map((v, j) => v * (2 - f[i][j] ** 2)));
  const dr = dz.map((row, i) => norm[i].backward(row));
  const dx = add(dr, cat(a.backward(first(dr)), b.backward(last(dr))));
  return {
    loss,
    values: [e, x, h, r, z, f, y, logits, p],
    gradients: [dx, dx, dr, dr, dz, dy, dy, dl, dp],
  };
}

export function costs(n: number, d: number, heads: number) {
  // Matrix multiply-accumulate counts, excluding bias, elementwise operations and normalization.
  const recurrent = [1, 3, 4].map((g) => [
    2 * g * d * d,
    2 * g * d * d * n,
    n * d,
    n,
  ]);
  return [
    ...recurrent,
    [12 * d * d, 12 * d * d * n + 2 * n * n * d, 4 * n * d + heads * n * n, 1],
  ];
}
