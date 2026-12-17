import { list, sigmoid, sum, type Matrix } from "./math";
export function activation(name: string, x: number) {
  if (name === "Tanh") {
    const v = Math.tanh(x);
    return [v, 1 - v * v];
  }
  if (name === "Sigmoid") {
    const v = sigmoid(x);
    return [v, v * (1 - v)];
  }
  const leak = name === "Leaky ReLU" ? 0.1 : 0;
  return x > 0 ? [x, 1] : [leak * x, leak];
}
export function optimize(
  name: string,
  rate: number,
  n: number,
  method: string,
) {
  let x = 2,
    m = 0,
    v = 0;
  const rows = [{ x, L: objective(x, name)[0] }];
  for (let i = 1; i <= n; i++) {
    const g = objective(x, name)[1];
    m =
      method === "Adam"
        ? 0.9 * m + 0.1 * g
        : method === "Momentum"
          ? 0.9 * m + g
          : g;
    v = 0.999 * v + 0.001 * g * g;
    const delta =
      method === "Adam"
        ? m / (1 - 0.9 ** i) / (Math.sqrt(v / (1 - 0.999 ** i)) + 1e-8)
        : m;
    x -= rate * delta;
    if (Math.abs(x) > 1e4) break;
    rows.push({ x, L: objective(x, name)[0] });
  }
  return rows;
}
export function objective(x: number, name: string) {
  return name === "Quadratic"
    ? [x * x, 2 * x]
    : [(x * x - 1) ** 2 / 4, x * (x * x - 1)];
}

export function convolution(
  input: Matrix,
  kernel: Matrix,
  stride: number,
  pad: number,
) {
  const size =
    Math.floor((input.length + 2 * pad - kernel.length) / stride) + 1;
  const dx = input.map((r) => r.map(() => 0)),
    dk = kernel.map((r) => r.map(() => 0));
  const windowAt = (i: number, j: number) =>
    kernel.map((row, u) =>
      row.map(
        (_, v) => input[i * stride + u - pad]?.[j * stride + v - pad] ?? 0,
      ),
    );
  const out = list(size, (i) =>
    list(size, (j) => {
      const patch = windowAt(i, j);
      return sum(
        kernel.map((row, u) =>
          sum(
            row.map((w, v) => {
              const a = i * stride + u - pad,
                b = j * stride + v - pad;
              if (input[a]?.[b] !== undefined) dx[a][b] += w;
              dk[u][v] += patch[u][v];
              return patch[u][v] * w;
            }),
          ),
        ),
      );
    }),
  );
  return { out, dx, dk, windowAt };
}
