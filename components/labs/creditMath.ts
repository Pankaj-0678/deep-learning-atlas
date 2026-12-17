import { dot, list, mm, sum, tr } from "./math";

// Match the standalone batched-dense fixture. Columns correspond to readings.
export const weights = [
  [1, -1],
  [-1, 2],
  [1, 1],
];
const bias = [0.5, -0.5, -0.5],
  readout = [
    [1, 2, 1],
    [-1, 1, 2],
  ],
  offset = [0, 0.5];
const inputs = [
    [1, 0, 2],
    [0, 1, 1],
  ],
  target = [
    [1, 4.5, 3],
    [-1, 2, 6],
  ];

export function credit(row: number, col: number, value: number, split: number) {
  const w = weights.map((r) => [...r]);
  w[row][col] = value;
  const z = mm(w, inputs).map((r, i) => r.map((v) => v + bias[i]));
  const h = z.map((r) => r.map((v) => Math.max(v, 0)));
  const prediction = mm(readout, h).map((r, i) => r.map((v) => v + offset[i]));
  const error = prediction.map((r, i) => r.map((v, k) => v - target[i][k]));
  const elements = error.flat().length;
  const loss = sum(error.flat().map((e) => e * e)) / (2 * elements);
  const dz = mm(tr(readout), error).map((r, i) =>
    r.map((v, k) => (z[i][k] > 0 ? v / elements : 0)),
  );
  const dw = mm(dz, tr(inputs));
  const columns = list(3, (k) => {
    const paths = error.map((r, i) => (r[k] * readout[i][row]) / elements);
    const x = inputs[col][k];
    return {
      paths,
      dh: sum(paths),
      score: z[row][k],
      dz: dz[row][k],
      x,
      contribution: x * dz[row][k],
    };
  });
  // Recover the gradient each chunk would yield with its OWN mean.
  const chunks = [columns.slice(0, split), columns.slice(split)].map(
    (group) => {
      const fraction = group.length / columns.length;
      return {
        fraction,
        mean: sum(group.map((c) => c.contribution)) / fraction,
      };
    },
  );
  const weighted = sum(chunks.map((c) => c.mean * c.fraction));
  const naive = sum(chunks.map((c) => c.mean)) / chunks.length;
  return { loss, prediction, columns, dw, weighted, naive, chunks };
}

export function taylor(x: number, y: number, a: number, b: number) {
  const norm = Math.hypot(a, b);
  if (!norm) throw Error("A direction needs a nonzero vector");
  const v = [a / norm, b / norm];
  const loss = (x * y - 8) ** 2;
  const gradient = [2 * y * (x * y - 8), 2 * x * (x * y - 8)];
  const hessian = [
    [2 * y * y, 4 * x * y - 16],
    [4 * x * y - 16, 2 * x * x],
  ];
  const hv = hessian.map((r) => dot(r, v));
  const slope = dot(gradient, v),
    curvature = dot(v, hv);
  const actual = (t: number) => ((x + t * v[0]) * (y + t * v[1]) - 8) ** 2;
  const linear = (t: number) => loss + t * slope;
  const quadratic = (t: number) => linear(t) + 0.5 * t * t * curvature;
  return {
    loss,
    gradient,
    hessian,
    v,
    hv,
    slope,
    curvature,
    actual,
    linear,
    quadratic,
  };
}
