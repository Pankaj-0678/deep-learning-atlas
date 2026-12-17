export function gateCell(gru: boolean, [prev, f, a, x, o]: number[]) {
  const g = Math.tanh(x + (gru ? a * prev : 0)),
    c = f * prev + (gru ? 1 - f : a) * g,
    h = gru ? c : o * Math.tanh(c);
  const dc = gru ? 1 : o * (1 - Math.tanh(c) ** 2);
  const dg = dc * (gru ? 1 - f : a) * (1 - g * g);
  const gradients = gru
    ? [f + dg * a, prev - g, dg * prev, dg]
    : [dc * f, dc * prev, dc * g, dg, Math.tanh(c)];
  return { g, c, h, gradients };
}
