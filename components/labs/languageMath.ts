import { dot, list, softmax, sum, type Matrix } from "./math";

export function tokenize(sentence: string, rules: string) {
  let symbols = Array.from(sentence);
  for (const rule of rules.split(",").slice(0, 15)) {
    const [left, right] = rule.trim().split("+");
    if (!left || !right) continue;
    const merged: string[] = [];
    for (let i = 0; i < symbols.length; i++) {
      if (symbols[i] === left && symbols[i + 1] === right) {
        merged.push(left + right);
        i++;
      } else merged.push(symbols[i]);
    }
    symbols = merged;
  }
  return symbols;
}

export function distribution(
  logits: number[],
  temperature: number,
  k: number,
  p: number,
) {
  const probs = softmax(logits.map((v) => v / temperature));
  const order = probs
    .map((_, i) => i)
    .sort((a, b) => probs[b] - probs[a])
    .slice(0, k);
  const mass = sum(order.map((i) => probs[i]));
  let keep = 0;
  const final = probs.map(() => 0);
  for (const id of order) {
    keep += probs[id];
    final[id] = probs[id];
    if (keep >= mass * p) break;
  }
  return final.map((v) => v / keep);
}

export const corpus = [
  "mist cool",
  "snow cool",
  "snow pale",
  "mist pale",
  "sun warm",
  "flame warm",
  "sun bright",
  "flame bright",
];
export const words = [...new Set(corpus.join(" ").split(" "))];
const pairs = corpus.flatMap((v) => {
  const [a, b] = v.split(" ").map((w) => words.indexOf(w));
  return [
    [a, b],
    [b, a],
  ];
});
export const initial = words.map((_, i) => [
  Math.sin(i * 3 + 0.5) * 0.4,
  Math.cos(i * 2) * 0.4,
]);
export function embeddingStep(x: Matrix, y: Matrix) {
  const dx = x.map(() => [0, 0]),
    dy = y.map(() => [0, 0]);
  let loss = 0;
  for (const [i, j] of pairs) {
    const p = softmax(y.map((v) => dot(x[i], v)));
    loss -= Math.log(p[j]);
    p.forEach((u, t) => {
      const d = (u - Number(t === j)) / pairs.length;
      for (let a = 0; a < 2; a++) {
        dx[i][a] += d * y[t][a];
        dy[t][a] += d * x[i][a];
      }
    });
  }
  return { loss: loss / pairs.length, dx, dy };
}
export function trainEmbedding(n: number) {
  let x = initial,
    y = words.map((_, i) => [Math.cos(i) * 0.4, Math.sin(i) * 0.4]);
  const apply = (a: Matrix, g: Matrix) =>
    a.map((r, i) => r.map((v, j) => v - 2 * g[i][j]));
  for (let i = 0; i < n; i++) {
    const { dx, dy } = embeddingStep(x, y);
    x = apply(x, dx);
    y = apply(y, dy);
  }
  return { x, ...embeddingStep(x, y) };
}
export function positional(i: number, d: number) {
  return list(d, (j) => {
    const angle = i / 10000 ** ((2 * Math.floor(j / 2)) / d);
    return j % 2 ? Math.cos(angle) : Math.sin(angle);
  });
}
