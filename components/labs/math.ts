export const list = <T>(length: number, fn: (i: number) => T) =>
  Array.from({ length }, (_, i) => fn(i));
export const sum = (x: number[]) => x.reduce((a, b) => a + b, 0);
export const dot = (x: number[], y: number[]) => sum(x.map((a, i) => a * y[i]));
export type Matrix = number[][];
export const tr = (x: Matrix) => x[0].map((_, j) => x.map((row) => row[j]));
export const mm = (x: Matrix, y: Matrix) => {
  const cols = tr(y);
  return x.map((row) => cols.map((col) => dot(row, col)));
};
export const softmax = (x: number[]) => {
  const max = Math.max(...x);
  const z = x.map((a) => Math.exp(a - max));
  const total = sum(z);
  return z.map((v) => v / total);
};
export const sigmoid = (x: number) => 1 / (1 + Math.exp(-x));
export function backprop(w: number, x = 2, b = 0, u = 3, c = -1, target = 1) {
  const z = w * x + b,
    h = Math.max(0, z),
    p = u * h + c,
    g = p - target,
    dz = z > 0 ? g * u : 0;
  return { z, h, p, g, L: g ** 2 / 2, dw: dz * x, db: dz, du: g * h, dc: g };
}

export function sequence(
  xs: number[],
  wh: number,
  wx = 0.5,
  last = 1,
  { chunkSize = xs.length, fixedStarts }: {
    chunkSize?: number;
    fixedStarts?: number[];
  } = {},
) {
  let h = 0;
  const rows = xs.map((x, i) => {
    const cutBefore = i > 0 && i % chunkSize === 0;
    // During a numerical check only, reuse nominal boundary states on both sides.
    const prev = cutBefore && fixedStarts ? fixedStarts[i] : h;
    const a = wx * x + wh * prev;
    h = Math.tanh(a);
    const p = softmax([h, -h]);
    const target = i === xs.length - 1 ? last : xs[i + 1] < 0 ? 1 : 0;
    const dy = p.map((v, j) => v - Number(j === target));
    return {
      x,
      a,
      h,
      prev,
      cutBefore,
      p,
      dy,
      target,
      loss: -Math.log(p[target]),
      now: dy[0] - dy[1],
      future: 0,
      da: 0,
      dh: 0,
      dw: 0,
      total: 0,
      lastSignal: 0,
    };
  });
  let future = 0,
    lastSignal = rows.at(-1)?.now ?? 0,
    total = 0;
  for (const row of [...rows].reverse()) {
    row.future = future;
    row.dh = row.now + future;
    row.da = (1 - row.h ** 2) * row.dh;
    row.dw = row.da * row.prev;
    row.total = total += row.dw;
    // Isolate the last forecast's contribution, without intermediate losses.
    row.lastSignal = lastSignal;
    lastSignal = row.cutBefore ? 0 : lastSignal * (1 - row.h ** 2) * wh;
    future = row.cutBefore ? 0 : row.da * wh;
  }
  return rows;
}

// Probe one coordinate of the weighted sum. The other query rows have zero upstream gradient.
export function attention(
  q: Matrix,
  k: Matrix,
  v: Matrix,
  probe = 0,
  causal = false,
) {
  const product = mm(q, tr(k)),
    scale = Math.sqrt(k[0].length);
  const scores = product.map((row, i) =>
    row.map((a, j) => (causal && j > i ? -Infinity : a / scale)),
  );
  const weights = scores.map(softmax),
    out = mm(weights, v);
  const grad = out.map((r, i) =>
    r.map((_, j) => Number(i === probe && j === 0)),
  );
  const dv = mm(tr(weights), grad);
  const dp = mm(grad, tr(v));
  const ds = weights.map((r, i) =>
    r.map((p, j) => p * (dp[i][j] - dot(r, dp[i]))),
  );
  const dr = ds.map((row) => row.map((a) => a / scale));
  const dq = mm(dr, k),
    dk = mm(tr(dr), q);
  return { product, scores, weights, out, dv, dp, ds, dq, dk };
}
