import { backprop, sum } from "./math";

export const initialParameters = { w: 0.5, b: 0, u: 3, c: -1 };
type Parameters = typeof initialParameters;
export type Parameter = keyof Parameters;

export function batchTrace({ w, b, u, c }: Parameters, xs: number[]) {
  const size = xs.length;
  const rows = xs.map((x) => {
    const { z, h, p, L, g, dw, db, du, dc } = backprop(w, x, b, u, c);
    // Seed each path with 1/B so its backward values refer to the mean loss.
    const dy = g / size;
    return {
      x,
      z,
      h,
      p,
      loss: L,
      dy,
      dh: u * dy,
      dz: db / size,
      dx: (w * db) / size,
      contribution: { w: dw / size, b: db / size, u: du / size, c: dc / size },
    };
  });
  const total = (key: Parameter) => sum(rows.map((r) => r.contribution[key]));
  return {
    rows,
    loss: sum(rows.map((r) => r.loss)) / size,
    gradient: { w: total("w"), b: total("b"), u: total("u"), c: total("c") },
  };
}

export function gradientStep(
  current: Parameters,
  gradient: Parameters,
  rate: number,
  trainAll: boolean,
) {
  const next = { ...current, w: current.w - rate * gradient.w };
  if (trainAll) {
    next.b -= rate * gradient.b;
    next.u -= rate * gradient.u;
    next.c -= rate * gradient.c;
  }
  return next;
}

export function checkParameter(
  current: Parameters,
  xs: number[],
  key: Parameter,
  epsilon: number,
) {
  const trial = (delta: number) =>
    batchTrace({ ...current, [key]: current[key] + delta }, xs);
  const plus = trial(epsilon);
  const minus = trial(-epsilon);
  // A fixed z=0 (e.g. when changing only c) does not cross the ReLU corner.
  const crosses = plus.rows.some(({ z }, i) => {
    const other = minus.rows[i].z;
    return z !== other && Math.min(z, other) <= 0 && Math.max(z, other) >= 0;
  });
  return {
    plus: plus.loss,
    minus: minus.loss,
    numerical: (plus.loss - minus.loss) / (2 * epsilon),
    crosses,
  };
}
