import { attention, mm, sum, tr, type Matrix } from "./math";

type Projections = [Matrix, Matrix, Matrix];
export type Head = {
  x: Matrix;
  w: Projections;
  probe: number;
  causal: boolean;
  training: boolean;
};

// The shared attention kernel differentiates one output coordinate z.
// For the training objective z²/2, every return path picks up a factor z.
export function traceHead({ x, w, probe, causal, training }: Head) {
  const [q, k, v] = w.map((matrix) => mm(x, matrix));
  const read = attention(q, k, v, probe, causal);
  const z = read.out[probe][0];
  const objective = training ? z ** 2 / 2 : z;
  const seed = training ? z : 1;
  const pullback = (g: Matrix) => g.map((row) => row.map((u) => seed * u));
  const dq = pullback(read.dq);
  const dk = pullback(read.dk);
  const dv = pullback(read.dv);
  const branches = [dq, dk, dv];
  const paths = branches.map((g, i) => mm(g, tr(w[i])));
  const dx = x.map((row, i) =>
    row.map((_, j) => sum(paths.map((path) => path[i][j]))),
  );
  const xt = tr(x);
  const dw = branches.map((g) => mm(xt, g));
  return {
    ...read,
    q,
    k,
    v,
    z,
    seed,
    objective,
    dq,
    dk,
    dv,
    dp: pullback(read.dp),
    ds: pullback(read.ds),
    paths,
    dx,
    dw,
  };
}

// A perturbation of one embedding entry must change *all* its uses together.
export function checkEmbedding(
  head: Head,
  dx: Matrix,
  tokens: string[],
  token: string,
  epsilon = 1e-5,
) {
  const positions = tokens.flatMap((t, i) => (t === token ? [i] : []));
  const gradient = sum(positions.map((i) => dx[i][0]));
  function evaluate(delta: number) {
    const x = head.x.map((row, i) =>
      tokens[i] === token ? [row[0] + delta, ...row.slice(1)] : row,
    );
    return traceHead({ ...head, x }).objective;
  }
  const plus = evaluate(epsilon);
  const minus = evaluate(-epsilon);
  const numerical = (plus - minus) / (2 * epsilon);
  return { positions, gradient, plus, minus, epsilon, numerical };
}

// Update all three matrices from the same forward pass. X stays fixed.
export function previewStep(head: Head, dw: Matrix[], rate: number) {
  function update(index: number) {
    return head.w[index].map((row, i) =>
      row.map((value, j) => value - rate * dw[index][i][j]),
    );
  }
  return traceHead({ ...head, w: [update(0), update(1), update(2)] });
}
