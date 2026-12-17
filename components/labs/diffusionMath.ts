import { list, sum, type Matrix } from "./math";

export function normal(seed: number) {
  let state = seed >>> 0;
  function random() {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return (state + 0.5) / 4294967296;
  }
  return () =>
    Math.sqrt(-2 * Math.log(random())) * Math.cos(2 * Math.PI * random());
}

export function schedule(steps: number, end: number, linear: boolean) {
  let a = 1;
  return [
    1,
    ...list(steps, (i) => (a *= 1 - end * (linear ? (i + 1) / steps : 1))),
  ];
}
export const corrupt = (x: number, a: number, noise: number) =>
  Math.sqrt(a) * x + Math.sqrt(1 - a) * noise;
export function reverseStep(
  x: number,
  clean: number,
  a: number,
  prev: number,
  z: number,
  stochastic: boolean,
) {
  const noise = (x - Math.sqrt(a) * clean) / Math.sqrt(1 - a);
  const sigma2 = stochastic ? ((1 - prev) / (1 - a)) * (1 - a / prev) : 0;
  const sample =
    Math.sqrt(prev) * clean +
    Math.sqrt(Math.max(0, 1 - prev - sigma2)) * noise +
    Math.sqrt(sigma2) * z;
  return { noise, sample, sigma2 };
}

// Equal prior mass at -1 and +1. Bayes reduces to tanh of half the log odds.
export const estimate = (x: number, a: number) =>
  Math.tanh((Math.sqrt(a) * x) / (1 - a));
export function scalarTrace(x0: number, alphas: number[], seed: number) {
  const n = alphas.length - 1,
    rng = normal(seed);
  const forward = [x0];
  for (let i = 1; i <= n; i++)
    forward.push(corrupt(forward[i - 1], alphas[i] / alphas[i - 1], rng()));
  const walk = (stochastic: boolean) => {
    const path = [...forward];
    for (let i = n; i > 0; i--) {
      const x = path[i],
        a = alphas[i];
      path[i - 1] = reverseStep(
        x,
        estimate(x, a),
        a,
        alphas[i - 1],
        rng(),
        stochastic,
      ).sample;
    }
    return path;
  };
  return { forward, ddpm: walk(true), ddim: walk(false) };
}

// Fit an independent least-squares head at each time using a fixed nonlinear feature.
export function feature(x: number[], a: number) {
  return Math.tanh((Math.sqrt(a) * (x[0] + 0.5 * x[1])) / (1 - a + 0.03));
}
export function fit(a: number, clean: Matrix, observed: Matrix) {
  const phi = observed.map((x) => feature(x, a));
  const denominator = sum(phi.map((v) => v * v)) + 0.001;
  return [0, 1].map(
    (j) => sum(phi.map((v, i) => v * clean[i][j])) / denominator,
  );
}
export function cloud(alphas: number[], seed: number) {
  const rng = normal(seed),
    trainNoise = normal(459);
  const data = (n: number, draw: () => number) =>
    list(n, (i) => {
      const sign = i % 2 ? 1 : -1;
      return [sign * 1.5 + draw() * 0.2, sign * 0.75 + draw() * 0.2];
    });
  const clean = data(512, trainNoise);
  const weights = alphas.map((a, i) =>
    i
      ? fit(
          a,
          clean,
          clean.map((x) => x.map((v) => corrupt(v, a, trainNoise()))),
        )
      : [0, 0],
  );
  const predict = (x: number[], t: number) =>
    weights[t].map((v) => v * feature(x, alphas[t]));
  const n = alphas.length - 1;
  const forward = [data(100, rng)];
  for (let i = 1; i <= n; i++)
    forward.push(
      forward[i - 1].map((x) =>
        x.map((v) => corrupt(v, alphas[i] / alphas[i - 1], rng())),
      ),
    );
  const reverse: Matrix[] = [];
  reverse[n] = list(100, () => [rng(), rng()]);
  for (let i = n; i > 0; i--) {
    reverse[i - 1] = reverse[i].map((x) => {
      const cleanHat = predict(x, i);
      return x.map(
        (v, j) =>
          reverseStep(v, cleanHat[j], alphas[i], alphas[i - 1], rng(), true)
            .sample,
      );
    });
  }
  return { forward, reverse, predict, weights };
}
