import { useState } from "react";
import { credit, taylor, weights } from "./creditMath";
import { Choose, Slider, Table, Note, s, fmt, vec } from "./ui";
import { curve, Plot, type Point } from "./plot";

const examples = ["Reading 1", "Reading 2", "Reading 3"];
export function BatchCredit() {
  const [which, pick] = useState(0),
    [shift, nudge] = useState(0),
    [split, divide] = useState(2);
  const row = Math.floor(which / 2),
    col = which % 2;
  const value = weights[row][col] + shift;
  const result = credit(row, col, value, split);
  const { columns, dw, weighted, naive, chunks } = result;
  const rate =
    (credit(row, col, value + 1e-5, split).loss -
      credit(row, col, value - 1e-5, split).loss) /
    2e-5;
  const corner = columns.some((c) => c.x !== 0 && Math.abs(c.score) < 1e-8);
  const name = "W[" + (row + 1) + ", " + (col + 1) + "]";
  return (
    <>
      <p>
        Three sensor readings share a network. Each predicts two coordinates.
        Choose a first-layer weight to see which readings change its gradient.
        We average half the squared errors over six entries. Row and column
        numbers start at one.
      </p>
      <div className={s.grid}>
        <div>
          <strong>First layer W · 3 × 2</strong>
          {weights.map((r, i) => (
            <div className={s.row} key={i}>
              {r.map((v, j) => (
                <button
                  key={j}
                  aria-label={`Weight row ${i + 1} column ${j + 1}`}
                  aria-pressed={i === row && j === col}
                  onClick={() => {
                    pick(i * 2 + j);
                    nudge(0);
                  }}
                  style={{ flex: 1, marginTop: 4 }}
                >
                  {fmt(i === row && j === col ? value : v)}
                </button>
              ))}
            </div>
          ))}
        </div>
        <div className="stack">
          <Slider
            label="Change from starting weight"
            min={-1}
            max={1}
            step={0.05}
            value={shift}
            on={nudge}
          />
          <Note>
            <strong>
              {name} = {fmt(value)} · loss {fmt(result.loss, 6)}
            </strong>
            <span>
              Gradient {fmt(dw[row][col], 6)} · centered difference{" "}
              {fmt(rate, 6)}
            </span>
            {corner && (
              <span>
                The check crosses a ReLU corner. We use slope zero there. A
                two-sided estimate may disagree.
              </span>
            )}
          </Note>
        </div>
      </div>
      <details>
        <summary>Inspect predictions and the full weight gradient</summary>
        <Table title="Predictions" data={result.prediction} cols={examples} />
        <Table
          title="Gradient of W"
          data={dw}
          cols={["Input 1", "Input 2"]}
          rows={["Unit 1", "Unit 2", "Unit 3"]}
        />
      </details>
      <h3>Two outputs feed hidden unit {row + 1}</h3>
      <p>
        Each card follows one column. The two output weights multiply the
        corresponding errors divided by six. Add these requests, apply the ReLU
        gate, then multiply by input {col + 1}.
      </p>
      <div className={s.grid}>
        {columns.map((c, i) => (
          <Note key={i}>
            <strong>
              {examples[i]} ·{" "}
              {c.score <= 0
                ? "Gate closed"
                : c.dh === 0 && c.paths[0] !== 0
                  ? "Paths cancel"
                  : c.x === 0
                    ? "Zero input"
                    : "Gate open"}
            </strong>
            <span>
              dH = {fmt(c.paths[0])} + ({fmt(c.paths[1])}) = {fmt(c.dh)}
            </span>
            <span>
              Z = {fmt(c.score)} → dZ = {fmt(c.dz)}
            </span>
            <strong>
              {fmt(c.dz)} × {fmt(c.x)} = {fmt(c.contribution)}
            </strong>
          </Note>
        ))}
      </div>
      <strong>
        ∂L/∂{name} ={" "}
        {columns.map((c) => "(" + fmt(c.contribution) + ")").join(" + ")} ={" "}
        {fmt(dw[row][col])}
      </strong>
      <h3>Can you split this batch without changing the update?</h3>
      <Choose
        label="Split after"
        value={examples[split - 1]}
        options={examples.slice(0, 2)}
        on={(v) => divide(examples.indexOf(v) + 1)}
      />
      <p>
        Each smaller batch takes its own mean. Keep parameters fixed across both
        batches. Multiply each local gradient by that batch’s share of the six
        entries.
      </p>
      <Table
        title="Recombining gradients"
        cols={["Local gradient", "Share", "Contribution"]}
        rows={["First batch", "Second batch"]}
        data={chunks.map((c) => [c.mean, c.fraction, c.mean * c.fraction])}
      />
      <Note>
        <strong>
          Weighted gradient {fmt(weighted)} · equal average {fmt(naive)}
        </strong>
        <span>
          {Math.abs(weighted - naive) < 1e-9
            ? "The two local means happen to agree here. Try another weight."
            : "Equal weighting gives the smaller batch too much influence. Change the split and check which result stays fixed."}
        </span>
      </Note>
      <small>
        Displayed terms are rounded. Calculations use full precision. The
        centered difference uses a step of 0.00001.
      </small>
    </>
  );
}

const slices = [
  { title: "Working point", p: [2, 3], direction: [3, 4] },
  { title: "Saddle · descending", p: [0, 0], direction: [1, 1] },
  { title: "Saddle · ascending", p: [0, 0], direction: [1, -1] },
  { title: "Minimum · tangent", p: [2, 4], direction: [1, -2] },
];
export function Curvature() {
  const [slice, choose] = useState(0),
    [t, move] = useState(0.5),
    [angle, rotate] = useState(0);
  const {
    p: [x, y],
    direction: [a, b],
  } = slices[slice];
  const theta = (angle * Math.PI) / 180;
  const model = taylor(
    x,
    y,
    a * Math.cos(theta) - b * Math.sin(theta),
    b * Math.cos(theta) + a * Math.sin(theta),
  );
  const {
    v,
    loss,
    gradient,
    hessian,
    hv,
    slope,
    curvature,
    actual,
    linear,
    quadratic,
  } = model;
  const functions = [actual, linear, quadratic];
  const lines = functions.map((fn) => curve(fn, -1, 1));
  const ys = lines.flat().map((point) => point[1]);
  const low = Math.min(...ys),
    high = Math.max(...ys),
    margin = high - low < 1e-10 ? 1 : 0.1 * (high - low);
  const estimates = functions.map((fn) => fn(t));
  return (
    <>
      <p>
        Two adjustable gains x and y should multiply to eight. Slice the loss L
        = (xy − 8)² along a straight line through a starting point. How far can
        a slope and a bend predict what happens?
      </p>
      <div className={s.row}>
        {slices.map(({ title }, i) => (
          <button
            key={i}
            aria-pressed={i === slice}
            onClick={() => {
              choose(i);
              rotate(0);
            }}
          >
            {title}
          </button>
        ))}
      </div>
      <div className={s.grid}>
        <Slider
          label="Step t"
          value={t}
          on={move}
          min={-1}
          max={1}
          step={0.01}
        />
        <Slider
          label="Rotate direction in degrees"
          value={angle}
          on={rotate}
          min={-90}
          max={90}
          step={1}
        />
      </div>
      <strong>
        Start {vec([x, y])} · unit direction v = {vec(v)} · new point{" "}
        {vec([x + t * v[0], y + t * v[1]])}
      </strong>
      <Plot
        title="Loss versus signed distance t, with tangent and quadratic approximations"
        lines={lines}
        points={estimates.map((z) => [[t, z] as Point])}
        bounds={[-1, 1, low - margin, high + margin]}
        dashLast
      />
      <Table
        title="At the selected step"
        rows={["Actual · solid", "Linear · dashed", "Quadratic · dotted"]}
        cols={["Loss", "Absolute error"]}
        data={estimates.map((z) => [z, Math.abs(z - estimates[0])])}
      />
      <Note>
        <strong>
          Initial slope {fmt(slope)} · directional curvature {fmt(curvature)}
        </strong>
        <span>
          T₁ = {fmt(loss)} + ({fmt(slope)}) × {fmt(t)} = {fmt(linear(t))}
        </span>
        <span>
          T₂ = T₁ + ½ × ({fmt(curvature)}) × ({fmt(t)})² = {fmt(quadratic(t))}
        </span>
        <span>
          {Math.abs(curvature) < 1e-10
            ? "The quadratic correction vanishes. Higher powers can still move the loss."
            : curvature < 0
              ? "The curve bends down locally. The linear estimate sits above the quadratic one away from the start."
              : "The curve bends up locally. The correction is positive on either side of the start."}
        </span>
      </Note>
      <Table
        title="Hessian H at the starting point"
        data={hessian}
        rows={["∂L/∂x", "∂L/∂y"]}
        cols={["Change x", "Change y"]}
      />
      <p>
        The gradient {vec(gradient)} dotted with v gives the slope. Multiplying
        H by v gives {vec(hv)}, the rate at which that gradient changes. Dot
        this with v again to measure the bend along the slice.
      </p>
      <p>
        Compare both saddle directions at the same step. They share a horizontal
        tangent. Then choose the minimum and double a step of 0.25 along its
        tangent. The loss grows by a factor of sixteen even though the slope and
        bend both vanish.
      </p>
    </>
  );
}
