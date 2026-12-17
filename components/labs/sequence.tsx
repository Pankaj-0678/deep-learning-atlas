import { useState } from "react";
import { sequence } from "./math";
import {
  batchTrace,
  checkParameter,
  gradientStep,
  initialParameters,
  type Parameter,
} from "./backpropMath";
import { compareGradients, sequenceLoss } from "./bpttMath";
import chart from "./bptt.module.css";
import { gateCell } from "./gatesMath";
import { Slider, Step, Field, Note, Table, fmt, vec, s } from "./ui";

export function Backprop() {
  const [params, set] = useState(initialParameters),
    [first, input] = useState(2),
    [step, move] = useState(0),
    [pair, setPair] = useState(false),
    [example, selectExample] = useState(0),
    [trainAll, setTrainAll] = useState(true),
    [key, inspect] = useState<Parameter>("w"),
    [epsilon, perturb] = useState(0.001),
    [lr, rate] = useState(0.01);
  const { w, b, u, c } = params;
  const xs = pair ? [first, -2] : [first];
  const { rows, loss, gradient } = batchTrace(params, xs);
  const { x, z, h, p, dy, dh, dz, dx } = rows[example];
  const next = gradientStep(params, gradient, lr, trainAll);
  const outOfRange = Object.values(next).some((v) => Math.abs(v) > 6);
  const unchanged =
    gradient.w === 0 &&
    (!trainAll || Object.values(gradient).every((v) => v === 0));
  const check = checkParameter(params, xs, key, epsilon);
  const keys: Parameter[] = ["w", "b", "u", "c"];
  const names = ["Input x", "Affine z", "ReLU h", "Output ŷ", "Mean loss L"];
  const values = [x, z, h, p, loss],
    grad = [dx, dz, dh, dy, 1];
  const explain = [
    "Read x = " +
      fmt(x) +
      ". The target is 1. We can measure sensitivity to x while holding it fixed during training.",
    "z = wx + b = " +
      fmt(w) +
      " × " +
      fmt(x) +
      " + (" +
      fmt(b) +
      "). A unit change in w changes z by x.",
    "Keep positive values. Below zero the output is flat. We choose derivative zero at the kink.",
    "ŷ = uh + c = " +
      fmt(u) +
      " × " +
      fmt(h) +
      " + (" +
      fmt(c) +
      "). The slope with respect to h is u.",
    "This reading gives (ŷ − 1)² / 2 = " +
      fmt(rows[example].loss) +
      ". Average over all readings. Seed the backward pass with dL/dL = 1.",
    "The 2 from the square cancels the half. Divide the signed error by the number of readings. (ŷ − 1) / " +
      xs.length +
      " = " +
      fmt(dy) +
      ".",
    "Multiply by the old output weight. dL/dh = " +
      fmt(dy) +
      " × " +
      fmt(u) +
      " = " +
      fmt(dh) +
      ". The contribution to dL/du is dL/dŷ × h.",
    "Multiply by the gate slope " +
      Number(z > 0) +
      " to get dL/dz = " +
      fmt(dz) +
      ". This also gives the contribution to dL/db.",
    "Back at x multiply by w. For the weight instead multiply dL/dz by x, contributing " +
      fmt(dz * x) +
      " to dL/dw.",
  ];
  const idx = step <= 4 ? step : 8 - step;
  return (
    <>
      <p>
        Choose a node to visit it on the forward pass. Step past loss to trace
        the same graph backward. Each reading has target 1. The objective is
        half the mean squared error.
      </p>
      <div className={s.grid}>
        <Slider
          value={first}
          on={input}
          label={pair ? "First input x" : "Input x"}
        />
        <label>
          Readings
          <select
            value={pair ? "pair" : "one"}
            onChange={(e) => {
              setPair(e.target.value === "pair");
              selectExample(0);
              move(0);
            }}
          >
            <option value="one">One reading</option>
            <option value="pair">Add a second reading at −2</option>
          </select>
        </label>
        {keys.map((k, i) => (
          <Slider
            key={k}
            label={(i % 2 ? "Bias " : "Weight ") + k}
            min={-6}
            max={6}
            step={0.01}
            value={params[k]}
            on={(value) => set({ ...params, [k]: value })}
          />
        ))}
      </div>
      {pair && (
        <div className={s.row}>
          {rows.map((r, i) => (
            <button
              key={i}
              aria-pressed={example === i}
              onClick={() => selectExample(i)}
            >
              Trace reading {i + 1} · x = {fmt(r.x)}
            </button>
          ))}
        </div>
      )}
      <div className={s.flow}>
        {names.map((name, i) => (
          <button key={i} onClick={() => move(i)} aria-pressed={idx === i}>
            {name}
            <b>{fmt(values[i])}</b>
            <small>∂L = {fmt(grad[i])}</small>
          </button>
        ))}
      </div>
      <svg
        viewBox="0 0 450 114"
        className={s.figure}
        role="img"
        aria-label={
          "Forward path left to right. Return slopes from loss back to x are " +
          [dy, u, Number(z > 0), w].map((v) => fmt(v)).join(", ")
        }
      >
        <text
          x="225"
          y="20"
          fontSize="14"
          fill="var(--muted)"
          textAnchor="middle"
        >
          Forward computation →
        </text>
        {["x", "z", "h", "ŷ", "L"].map((letter, i) => (
          <g key={letter} transform={"translate(" + (37 + i * 94) + " 52)"}>
            {i > 0 && (
              <>
                <path
                  d="M-74 0h52l-6 -5m6 5l-6 5"
                  fill="none"
                  stroke="var(--muted)"
                  strokeWidth="1.7"
                />
                <path
                  d="M-21 20h-50l6 -5m-6 5l6 5"
                  fill="none"
                  stroke="var(--curve)"
                  strokeWidth="1.7"
                />
                <text
                  x="-47"
                  y="10"
                  fontSize="13"
                  fill="var(--text)"
                  textAnchor="middle"
                >
                  {fmt([0, w, Number(z > 0), u, dy][i], 2)}
                </text>
              </>
            )}
            <circle r="18" fill={i === idx ? "var(--accent)" : "var(--soft)"} />
            <text
              y="6"
              fontSize="18"
              fill={i === idx ? "var(--bg)" : "var(--accent)"}
              textAnchor="middle"
            >
              {letter}
            </text>
          </g>
        ))}
        <text
          x="225"
          y="102"
          fontSize="14"
          fill="var(--muted)"
          textAnchor="middle"
        >
          ← Multiply by each local slope
        </text>
      </svg>
      <Step value={step} on={move} max={8} />
      <Note>
        <strong>
          {step < 4 ? "Forward →" : "← Backward"} · {names[idx]}
        </strong>
        {explain[step]}
        <span>
          Each ∂L label gives the derivative with respect to that node.
        </span>
      </Note>
      <Table
        title="Parameter gradients · sum the return paths"
        data={[
          ...rows.map((r) => keys.map((k) => r.contribution[k])),
          keys.map((k) => gradient[k]),
        ]}
        rows={[...rows.map((_, i) => "Reading " + (i + 1)), "Sum"]}
        cols={keys}
      />
      {pair && (
        <p>
          Each path already includes the factor ½ from averaging two losses. Add
          the rows once. Dividing again would halve the step.
        </p>
      )}
      <div className={s.grid}>
        <label>
          Parameters to update
          <select
            value={trainAll ? "all" : "w"}
            onChange={(e) => setTrainAll(e.target.value === "all")}
          >
            <option value="all">All four together</option>
            <option value="w">Only w</option>
          </select>
        </label>
        <Slider
          label="Learning rate"
          min={0.005}
          max={1}
          step={0.005}
          value={lr}
          on={rate}
        />
      </div>
      <Note>
        <strong aria-live="polite">
          Mean loss {fmt(loss, 6)} → {fmt(batchTrace(next, xs).loss, 6)} after
          one step
        </strong>
        <span>
          Next w = {fmt(w)} − {lr} × ({fmt(gradient.w)}) ≈ {fmt(next.w)}.
        </span>
        <span>Next [w, b, u, c] ≈ {vec(keys.map((k) => next[k]))}.</span>
        {outOfRange
          ? "Reduce the learning rate to keep all parameters within ±6."
          : unchanged &&
            "Every selected gradient is zero. Try changing the input or allowing all four parameters to move."}
        <button
          className={s.primary}
          onClick={() => {
            set(next);
            move(0);
          }}
          disabled={outOfRange || unchanged}
        >
          Apply update
        </button>
      </Note>
      <strong>Check a derivative without updating</strong>
      <div className={s.grid}>
        <label>
          Check parameter
          <select
            value={key}
            onChange={(e) => inspect(e.target.value as Parameter)}
          >
            {keys.map((k) => (
              <option key={k}>{k}</option>
            ))}
          </select>
        </label>
        <label>
          Perturbation ε
          <select value={epsilon} onChange={(e) => perturb(+e.target.value)}>
            {[1, 0.1, 0.001, 0.00001, 1e-12].map((v) => (
              <option key={v}>{v}</option>
            ))}
          </select>
        </label>
      </div>
      <Note>
        <strong>
          Reverse dL/d{key} = {fmt(gradient[key], 6)}
        </strong>
        <span>
          L({key} + ε) ≈ {fmt(check.plus, 12)} · L({key} − ε) ≈{" "}
          {fmt(check.minus, 12)}
        </span>
        <span>
          Subtract and divide by 2ε. Centered difference ≈{" "}
          {fmt(check.numerical, 6)}.
        </span>
        {check.crosses
          ? "The interval touches or crosses the ReLU corner. The two sides can follow different slopes. Move the score away from zero or shrink ε."
          : epsilon < 1e-10
            ? "The losses can be nearly equal. Subtracting them can lose precision. Compare with a larger ε."
            : "Only the selected parameter changes in these two trials. Compare the numerical estimate to the sum above."}
      </Note>
    </>
  );
}
export function Recurrent({ reverse = false }: { reverse?: boolean }) {
  const [input, write] = useState("sun rain sun"),
    [wh, set] = useState(0.8),
    [wx, scale] = useState(0.5),
    [chunk, setChunk] = useState(0),
    [rate, setRate] = useState(0.01),
    [step, move] = useState(0);
  const tokens = (input.trim() || "sun").toLowerCase().split(/\s+/).slice(0, 8);
  const xs = tokens.map((x) => (x === "rain" ? -1 : x === "sun" ? 1 : 0));
  const n = xs.length;
  const comparison = reverse ? compareGradients(xs, wh, wx, chunk || n) : null;
  const rows = comparison?.rows ?? sequence(xs, wh, wx);
  const t = Math.min(step, reverse ? 2 * n - 1 : n - 1);
  const backward = t >= n,
    i = backward ? 2 * n - 1 - t : t;
  const r = rows[i],
    dw = rows[0].total,
    nextWeight = wh - rate * dw;
  const labels = tokens.map((a, j) => j + 1 + " · " + a);
  const maxSignal = Math.max(...rows.map((v) => Math.abs(v.lastSignal)));
  function probe(weight: number) {
    write("sun rain sun rain sun rain sun rain");
    scale(0);
    set(weight);
    setChunk(0);
    move(8);
  }
  return (
    <>
      <p>
        Enter up to eight tokens. Sun maps to +1, rain to −1, and other words to
        0. Predict the next class (unknowns count as sun, final target rain).
        Start from h₀ = 0.
      </p>
      <Field
        label="Weather report"
        value={input}
        on={(v) => {
          write(v);
          setChunk(0);
          move(0);
        }}
      />
      <div className={s.grid}>
        <Slider label="Input weight Wxh" value={wx} on={scale} />
        <Slider
          label="Memory weight Whh"
          value={wh}
          on={set}
          min={-3}
          max={3}
        />
        {reverse && (
          <label>
            Gradient history
            <select value={chunk} onChange={(e) => setChunk(+e.target.value)}>
              <option value={0}>Full sequence</option>
              {tokens.slice(1).map((_, j) => (
                <option key={j} value={j + 1}>
                  Chunks of {j + 1} {j ? "steps" : "step"}
                </option>
              ))}
            </select>
          </label>
        )}
      </div>
      {reverse && (
        <p>
          Select a day or step past the final forecast to follow the gradients
          back.{" "}
          {chunk
            ? "Each chunk reads the preceding state. The gradient stops at each marked boundary."
            : n > 1
              ? "All days share one memory weight. Try shorter chunks to cut the backward path."
              : "Add another day to compare full and truncated gradients."}
        </p>
      )}
      <div className={s.flow}>
        {rows.map((v, j) => (
          <button
            key={j}
            aria-pressed={i === j}
            onClick={() => move(backward ? 2 * n - j - 1 : j)}
          >
            {labels[j]}
            <b>h = {fmt(v.h)}</b>
            <small>
              {reverse ? "|dh| " + fmt(Math.abs(v.dh)) : "h at t = " + (j + 1)}
            </small>
            {v.cutBefore && <small>Cut before {j + 1}</small>}
          </button>
        ))}
      </div>
      <Step max={reverse ? 2 * n - 1 : n - 1} value={t} on={move} />
      <Note>
        <strong>
          {backward ? "← Backward" : "Forward →"} · {labels[i]}
        </strong>
        {!backward ? (
          <>
            <span>
              a = {fmt(wx)} × {r.x} + {fmt(wh)} × {fmt(r.prev)} = {fmt(r.a)}.
              The new state h = tanh(a) = {fmt(r.h)}.
            </span>
            <span>
              Why = [1, −1]ᵀ produces logits {vec([r.h, -r.h])}. All biases are
              zero. Softmax gives {vec(r.p)} for [sun, rain]. Target{" "}
              {r.target ? "rain" : "sun"} contributes loss {fmt(r.loss)}.
            </span>
          </>
        ) : (
          <>
            <span>
              Subtract 1 at the target in {vec(r.p)} to get dy = {vec(r.dy)}.
              The output weights give dy[sun] − dy[rain] = {fmt(r.now)}.
            </span>
            <span>
              Immediate {fmt(r.now)} + future {fmt(r.future)} = dh {fmt(r.dh)}.
              Multiply by 1 − h² = {fmt(1 - r.h ** 2)} to get da = {fmt(r.da)}.
            </span>
            <span>
              {r.cutBefore
                ? "The boundary blocks Whh × da = " + fmt(wh * r.da) + "."
                : "Send Whh × da = " +
                  fmt(wh * r.da) +
                  " to the preceding state."}{" "}
              Add da × previous h = {fmt(r.da)} × {fmt(r.prev)} = {fmt(r.dw)} to
              dWhh. Running sum {fmt(rows[i + 1]?.total ?? 0)} + {fmt(r.dw)} ={" "}
              {fmt(r.total)}.
            </span>
          </>
        )}
      </Note>
      <strong aria-live="polite">
        Total loss {fmt(sequenceLoss(rows), 6)}
        {reverse ? " · dWhh " + fmt(dw, 6) : ""}
      </strong>
      {comparison ? (
        <>
          <Table
            title="Reverse pass · one contribution per use of Whh"
            data={[...rows]
              .reverse()
              .map((v) => [v.now, v.future, v.dh, v.da, v.dw, v.total])}
            cols={["Now", "Future", "dh", "da", "da × prev", "ΣdWhh"]}
            rows={[...labels].reverse()}
          />
          <Note>
            <strong>Update the shared weight once</strong>
            <Slider
              label="Learning rate"
              min={0.01}
              max={0.2}
              step={0.01}
              value={rate}
              on={setRate}
            />
            <span>
              Whh = {fmt(wh, 6)} − {rate} × ({fmt(dw, 6)}) ≈{" "}
              {fmt(nextWeight, 6)}. Replaying all days would give loss{" "}
              {fmt(sequenceLoss(sequence(xs, nextWeight, wx)), 6)}.
            </span>
            <button
              onClick={() => {
                set(nextWeight);
                move(0);
              }}
              disabled={dw === 0 || Math.abs(nextWeight) > 3}
            >
              Apply update to Whh (range ±3)
            </button>
          </Note>
          <Table
            title="Check both weights with centered differences"
            cols={["Reverse loop", "Numerical"]}
            rows={[
              "Full dWhh",
              "Full dWxh",
              "Truncated dWhh",
              "Truncated dWxh",
            ]}
            data={comparison.checks}
          />
          <p>
            Sum da × x for dWxh. For each numerical check, change every use of
            one weight by ±0.000001 and divide the loss difference by 0.000002.
            Large gradients can amplify the perturbation. Full BPTT recomputes
            all states.{" "}
            {chunk
              ? "For each truncated check, both trials reuse the original incoming state at each cut. Compare with the full gradients to measure the effect of discarded paths."
              : n > 1 &&
                "Choose chunks to see what happens when a boundary state is held fixed."}
          </p>
          <strong>How far does the last loss reach?</strong>
          <p>
            Isolate the final forecast. Each bar shows |∂L<sub>{n}</sub>/∂hₜ| on
            the same scale. Start at the bottom and multiply by |Whh × (1 − h²)|
            per hop. A cut blocks every remaining hop.
          </p>
          <div className={chart.bars}>
            {rows.map((v, j) => (
              <div key={j} className={chart.bar}>
                <span>t = {j + 1}</span>
                <span className={chart.track}>
                  <span
                    style={{
                      width: (100 * Math.abs(v.lastSignal)) / maxSignal + "%",
                    }}
                  />
                </span>
                <span>{fmt(Math.abs(v.lastSignal))}</span>
              </div>
            ))}
          </div>
          <div className={s.row}>
            <button onClick={() => probe(0.5)}>Try vanishing gradients</button>
            <button onClick={() => probe(2)}>Try exploding gradients</button>
          </div>
          <p>
            Both trials set Wxh to zero for eight days. Every h stays zero and
            the tanh slope stays one. Even a huge signal gives zero dWhh because
            its local factor, the previous state, is zero.
          </p>
        </>
      ) : (
        <Table
          title="Forward pass"
          data={rows.map((v) => [v.x, v.a, v.h, ...v.p])}
          cols={["x", "a", "h", "P(sun)", "P(rain)"]}
          rows={labels}
        />
      )}
    </>
  );
}
export function Gates({ gru = false }: { gru?: boolean }) {
  const [prev, memory] = useState(0.8),
    [f, keep] = useState(0.7),
    [a, write] = useState(0.4),
    [x, input] = useState(-0.5),
    [o, read] = useState(0.9);
  const { g, c, h, gradients } = gateCell(gru, [prev, f, a, x, o]);
  return (
    <>
      <p>
        Isolate a scalar cell. Adjust gate outputs directly, holding them
        independent of memory.{" "}
        {gru
          ? "The update gate sets how much old state to retain. Reset scales the old state inside the candidate."
          : "Forget and input gates separately scale the old and new contributions. Output controls how much memory is visible."}
      </p>
      <div className={s.grid}>
        <Slider
          label={gru ? "Previous hidden" : "Previous cell"}
          value={prev}
          on={memory}
        />
        <Slider
          label={gru ? "Update z" : "Forget f"}
          min={0}
          max={1}
          value={f}
          on={keep}
        />
        <Slider
          label={gru ? "Reset r" : "Input i"}
          min={0}
          max={1}
          value={a}
          on={write}
        />
        <Slider label="Candidate drive x" value={x} on={input} />
        {!gru && (
          <Slider label="Output o" min={0} max={1} value={o} on={read} />
        )}
      </div>
      <div className={s.flow}>
        {["Old × gate", "+ Write", "= Memory", "Hidden"].map((k, j) => (
          <div className={s.node} key={k}>
            {k}
            <b>{fmt([prev * f, c - prev * f, c, h][j])}</b>
          </div>
        ))}
      </div>
      <Note>
        Candidate = tanh({gru ? "x + r × previous" : "x"}) = {fmt(g)}.{" "}
        {gru
          ? "Blend previous × z with candidate × (1 − z). The new memory is the hidden state."
          : "New cell = f × previous + i × candidate. Hidden = o × tanh(new cell)."}{" "}
        A plain tanh RNN with unit memory weight would give tanh(x + previous) ={" "}
        {fmt(Math.tanh(x + prev))}.
      </Note>
      <Table
        title="Derivatives of hidden output"
        data={[gradients]}
        cols={
          gru ? ["Previous", "z", "r", "x"] : ["Previous", "f", "i", "x", "o"]
        }
      />
      <p>
        {gru
          ? "Sensitivity to previous memory includes the direct z path and the candidate path r(1 − z)(1 − candidate²). Compare an LSTM where separate gates let both contributions be large."
          : "The direct memory path carries f × o × (1 − tanh²(new cell)). In a full network the gates also depend on the previous hidden state."}
      </p>
    </>
  );
}
