import { useMemo, useState } from "react";
import { list } from "./math";
import { init, predict, train, xor } from "./denseMath";
import { Choose, Slider, Table, Note, Step, s, fmt, vec } from "./ui";
import { Plot } from "./plot";

export function Dense() {
  const [layers, depth] = useState(1),
    [width, size] = useState(4),
    [name, set] = useState("Tanh");
  const [w, weight] = useState(0.5),
    [b, bias] = useState(0.3),
    [n, move] = useState(0),
    [probe, pick] = useState(1),
    [active, stage] = useState(0);
  const { model, losses } = useMemo(
    () => train(init(layers, width, w, b), name, n),
    [layers, width, w, b, name, n],
  );
  const outputs = xor.map((v) => predict(model, v, name));
  const field = useMemo(
    () =>
      list(25 * 25, (i) => {
        const x = i % 25,
          y = Math.floor(i / 25);
        return {
          x,
          y,
          p: predict(model, [(x - 12) / 8, (12 - y) / 8], name).p,
        };
      }),
    [model, name],
  );
  return (
    <>
      <p>
        Learn XOR. Opposite signs should predict one, matching signs zero. Every
        update uses all four corners with binary cross-entropy and rate 0.2.
        Changing the starting settings reruns training from a fixed
        initialization.
      </p>
      <div className={s.grid}>
        <Slider
          label="Hidden layers"
          value={layers}
          on={(v) => {
            depth(v);
            stage(0);
          }}
          min={1}
          max={3}
          step={1}
        />
        <Slider
          label="Neurons per layer"
          value={width}
          on={size}
          min={2}
          max={6}
          step={1}
        />
        <Choose
          label="Activation"
          options={["Tanh", "Sigmoid", "ReLU"]}
          value={name}
          on={set}
        />
        <Slider label="First starting weight" value={w} on={weight} />
        <Slider label="First starting bias" value={b} on={bias} />
        <Slider
          label="Updates"
          value={n}
          on={move}
          min={0}
          max={400}
          step={1}
        />
      </div>
      <button
        className={s.primary}
        disabled={n >= 400}
        onClick={() => move(Math.min(400, n + 50))}
      >
        Train 50 steps (up to 400)
      </button>
      <div className={s.grid}>
        <svg
          viewBox="0 0 250 250"
          className={s.figure}
          role="img"
          aria-label="XOR decision surface. Green predicts one, indigo predicts zero."
        >
          {field.map(({ x, y, p }, i) => (
            <rect
              key={i}
              x={10 * x}
              y={10 * y}
              width="10.5"
              height="10.5"
              fill={p > 0.5 ? "var(--second)" : "var(--accent)"}
              opacity={(0.13 + Math.abs(p - 0.5) * 1.6).toFixed(4)}
            />
          ))}
          {xor.map(([x, y], i) => (
            <g key={i}>
              <circle
                r={i === probe ? 14 : 11}
                cx={125 + x * 80}
                cy={125 - y * 80}
                fill="var(--panel)"
                stroke="var(--text)"
                strokeWidth={i === probe ? 3 : 1}
              />
              <text
                x={125 + x * 80}
                y={130 - y * 80}
                textAnchor="middle"
                fontSize="14"
                fill="var(--text)"
              >
                {Number(x !== y)}
              </text>
            </g>
          ))}
        </svg>
        <Plot
          title="Mean loss over updates"
          lines={[losses.map((v, i) => [i, v])]}
          bounds={[0, Math.max(10, n), 0, Math.max(1, ...losses)]}
        />
      </div>
      <Note>
        Mean loss {fmt(losses[n])}. The map spans −1.5 to 1.5 on both axes.
        Indigo predicts zero and green predicts one. Pale cells are close to the
        decision boundary. The line chart tracks loss per update.
      </Note>
      <div className={s.flow}>
        {outputs.map(({ p }, i) => (
          <button
            key={i}
            aria-pressed={probe === i}
            onClick={() => {
              pick(i);
              stage(0);
            }}
          >
            {vec(xor[i])}
            <b>P(1) {fmt(p)}</b>
          </button>
        ))}
      </div>
      <Step value={active} on={stage} max={layers + 1} />
      <strong>
        {active === 0
          ? "Input"
          : active === layers + 1
            ? "Sigmoid output"
            : "Hidden layer " + active}{" "}
        · {vec(outputs[probe].states[active])}
      </strong>
      {active > 0 && (
        <Table
          title="Current weights · last column is bias"
          data={model[active - 1]}
        />
      )}
      <p>
        Choose a corner and follow its forward pass. Each neuron multiplies its
        weight row by the preceding values, adds its bias and applies the
        activation. Can two neurons separate all four corners with this starting
        point?
      </p>
    </>
  );
}
