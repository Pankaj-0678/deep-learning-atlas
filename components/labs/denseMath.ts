import { dot, list, sigmoid, sum, type Matrix } from "./math";
import { activation } from "./classicMath";

export const xor = [
  [-1, -1],
  [-1, 1],
  [1, -1],
  [1, 1],
];
export function init(layers: number, width: number, w: number, b: number) {
  let n = 1;
  return list(layers + 1, (i) =>
    list(i === layers ? 1 : width, (j) =>
      list((i === 0 ? 2 : width) + 1, (k) =>
        i === 0 && j === 0 && k === 0
          ? w
          : i === 0 && j === 0 && k === 2
            ? b
            : Math.sin(++n * 178.32) * 0.8,
      ),
    ),
  );
}
export function predict(model: Matrix[], x: number[], name: string) {
  const states = [x],
    slopes: Matrix = [];
  for (const layer of model) {
    const prev = [...states[states.length - 1], 1];
    const pre = layer.map((row) => dot(row, prev));
    const output = layer.length === 1;
    const pair = pre.map((z) =>
      output ? [sigmoid(z), 1] : activation(name, z),
    );
    states.push(pair.map((a) => a[0]));
    slopes.push(pair.map((a) => a[1]));
  }
  return { states, slopes, p: states[states.length - 1][0] };
}
export function batch(model: Matrix[], name: string) {
  const grad = model.map((layer) => layer.map((r) => r.map(() => 0)));
  const losses = xor.map((x, j) => {
    const { states, slopes, p } = predict(model, x, name);
    const y = Number(j === 1 || j === 2);
    let g = [(p - y) / 4];
    for (let l = model.length - 1; l >= 0; l--) {
      const incoming = states[l].map(() => 0);
      model[l].forEach((row, i) => {
        const d = g[i] * slopes[l][i];
        row.forEach((w, k) => {
          grad[l][i][k] += d * (states[l][k] ?? 1);
          if (k < incoming.length) incoming[k] += d * w;
        });
      });
      g = incoming;
    }
    return -Math.log(Math.max(1e-15, y ? p : 1 - p));
  });
  return { loss: sum(losses) / 4, grad };
}
export function train(model: Matrix[], name: string, n: number) {
  const losses: number[] = [];
  let current = model;
  for (let i = 0; i <= n; i++) {
    const { loss, grad } = batch(current, name);
    losses.push(loss);
    if (i < n)
      current = current.map((layer, l) =>
        layer.map((row, j) => row.map((v, k) => v - 0.2 * grad[l][j][k])),
      );
  }
  return { model: current, losses };
}
