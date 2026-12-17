import { sequence, sum } from "./math";

type Trace = ReturnType<typeof sequence>;

export const sequenceLoss = (rows: Trace) => sum(rows.map((r) => r.loss));

// Use a single nominal pass for both sides of the frozen-state check.
// Each candidate changes every copy of just one shared weight at once.
export function compareGradients(
  xs: number[],
  wh: number,
  wx: number,
  chunkSize: number,
) {
  const full = sequence(xs, wh, wx);
  const rows =
    chunkSize < xs.length ? sequence(xs, wh, wx, 1, { chunkSize }) : full;
  const check = (trace: Trace, fixedStarts?: number[]) => {
    const loss = (h: number, x: number) =>
      sequenceLoss(sequence(xs, h, x, 1, { chunkSize, fixedStarts }));
    const epsilon = 1e-6;
    return [
      [
        trace[0].total,
        (loss(wh + epsilon, wx) - loss(wh - epsilon, wx)) / (2 * epsilon),
      ],
      [
        sum(trace.map((v) => v.da * v.x)),
        (loss(wh, wx + epsilon) - loss(wh, wx - epsilon)) / (2 * epsilon),
      ],
    ];
  };
  const checks = check(full);
  if (rows !== full) {
    checks.push(
      ...check(
        rows,
        full.map((v) => v.prev),
      ),
    );
  }
  return { full, rows, checks };
}
