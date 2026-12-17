import { useState } from "react";
import { attention, dot, mm, type Matrix } from "./math";
import {
  checkEmbedding,
  previewStep,
  traceHead,
  type Head,
} from "./attentionMath";
import { Table, Slider, Field, Note, Choose, s, vec, fmt } from "./ui";

const identity = [
  [1, 0],
  [0, 1],
];
export function Attention({ multi = false }: { multi?: boolean }) {
  const [input, write] = useState("red blue sky"),
    [causal, mask] = useState(false),
    [probe, pick] = useState(0);
  const [wq, query] = useState(identity),
    [wk, key] = useState(identity),
    [wv, value] = useState(identity);
  const [flip, reverse] = useState(-1),
    [mix, combine] = useState(0.5);
  const [training, train] = useState(false),
    [keyIndex, inspectKey] = useState(0),
    [rate, setRate] = useState(0.01);
  const tokens = (input.trim() || "red").toLowerCase().split(/\s+/).slice(0, 6);
  const x = tokens.map((t) =>
    t === "red"
      ? [1, 0]
      : t === "blue"
        ? [0, 1]
        : t === "sky"
          ? [1, 1]
          : [Math.sin(t.length), Math.cos(t.charCodeAt(0))],
  );
  const labels = tokens.map((t, i) => t.slice(0, 10) + " " + (i + 1));
  const head: Head = { x, w: [wq, wk, wv], probe, causal, training };
  const {
    q,
    k,
    v,
    weights,
    out,
    dv,
    dp,
    dq,
    ds,
    dk,
    scores,
    product,
    paths,
    dx,
    dw,
    objective,
    z,
    seed,
  } = traceHead(head);
  const check = multi
    ? null
    : checkEmbedding(head, dx, tokens, tokens[keyIndex]);
  const step = training ? previewStep(head, dw, rate) : null;
  const k2 = mm(x, [
    [flip, 0],
    [0, flip],
  ]);
  const head2 = attention(x, k2, x, probe, causal);
  const joined = out.map((r, i) => r.concat(head2.out[i]));
  const projection = [
    [mix, 0],
    [0, mix],
    [1 - mix, 0],
    [0, 1 - mix],
  ];
  const inspect = (title: string, data: Matrix) => (
    <Table key={title} title={title} data={data} rows={labels} />
  );
  return (
    <>
      <p>
        Use up to six words. Red, blue and sky have fixed vectors. Other words
        use the sine of their length and cosine of their first character code.
        These illustrative vectors have no learned meaning.
      </p>
      <Field
        label="Sentence"
        value={input}
        on={(v) => {
          write(v);
          pick(0);
          inspectKey(0);
        }}
      />
      <div className={s.row}>
        <button aria-pressed={causal} onClick={() => mask(!causal)}>
          Causal mask {causal ? "on" : "off"}
        </button>{" "}
        {causal
          ? "Later keys are excluded before normalization."
          : "Every query can see every key."}
      </div>
      <p>Select a word to inspect what that query reads.</p>
      <div className={s.flow}>
        {tokens.map((t, i) => (
          <button key={i} aria-pressed={probe === i} onClick={() => pick(i)}>
            {t}
            <b>{vec(x[i])}</b>
          </button>
        ))}
      </div>
      <details>
        <summary>
          Edit {multi ? "first head " : ""}projections · XW (entries ±10)
        </summary>
        <div className={s.grid}>
          <Table title="Wq" data={wq} edit={query} />
          <Table title="Wk" data={wk} edit={key} />
          <Table title="Wv" data={wv} edit={value} />
        </div>
        <div className={s.grid}>
          {inspect("Queries", q)}
          {inspect("Keys", k)}
          {inspect("Values", v)}
        </div>
      </details>
      <Table
        title={multi ? "First head" : "Attention · queries ↓ keys →"}
        data={weights}
        rows={labels}
        cols={labels}
      />
      <Note>
        <strong>
          {labels[probe]} · query {vec(q[probe])}
        </strong>
        <span>
          Dot products {vec(product[probe])} divided by √2, then masked as
          selected, give {vec(scores[probe])}.
        </span>
        <span>
          Softmax weights sum to 1 before rounding. Multiply each by its value
          vector and add to get {vec(out[probe])}.
        </span>
      </Note>
      {multi ? (
        <>
          <p>
            Head two uses identity queries and values. Negate its keys to favor
            different matches. Concatenate both outputs side by side, then
            project four features to two.
          </p>
          <div className={s.grid}>
            <Slider label="Second key multiplier" value={flip} on={reverse} />
            <Slider
              label="First head share"
              min={0}
              max={1}
              value={mix}
              on={combine}
            />
          </div>
          <Table
            title="Second head"
            data={head2.weights}
            rows={labels}
            cols={labels}
          />
          {inspect("Concatenated outputs", joined)}
          <Table title="Output projection" data={projection} />
          {inspect("Projected result", mm(joined, projection))}
        </>
      ) : (
        check && (
          <>
            {inspect("Weighted values · output", out)}
            <details>
              <summary>
                Trace the gradient from {labels[probe]}, feature one
              </summary>
              <div className={s.lab}>
                <div className={s.grid}>
                  <Choose
                    label="Differentiate"
                    options={["Probe z", "Training loss z² / 2"]}
                    value={training ? "Training loss z² / 2" : "Probe z"}
                    on={(choice) => train(choice !== "Probe z")}
                  />
                  <Choose
                    label="Inspect key and input"
                    options={labels}
                    value={labels[keyIndex]}
                    on={(label) => inspectKey(labels.indexOf(label))}
                  />
                </div>
                <Note>
                  <strong>
                    Output z = {fmt(z)} · objective = {fmt(objective)}
                  </strong>
                  <span>
                    {training
                      ? "The target is zero. The derivative of ½z² is z, so multiply every probe derivative by z."
                      : "The objective is the selected output itself. Its derivative with respect to z is 1."}
                  </span>
                  <span>
                    For {labels[keyIndex]}, the first value feature receives the
                    upstream derivative times the attention weight, {fmt(seed)}{" "}
                    × {fmt(weights[probe][keyIndex])}
                    {" ≈ "}
                    {fmt(dv[keyIndex][0])}. The weight receives the upstream
                    derivative times the first value feature, {fmt(seed)} ×{" "}
                    {fmt(v[keyIndex][0])}
                    {" ≈ "}
                    {fmt(dp[probe][keyIndex])}.
                  </span>
                  <span>
                    Softmax subtracts the weighted mean of all weight
                    derivatives. The selected score receives{" "}
                    {fmt(weights[probe][keyIndex])} × (
                    {fmt(dp[probe][keyIndex])} −{" "}
                    {fmt(dot(weights[probe], dp[probe]))}){" ≈ "}
                    {fmt(ds[probe][keyIndex])}.
                  </span>
                  {causal && keyIndex > probe && (
                    <strong>
                      This key is masked. Even if changing its weight directly
                      would affect the read, changing its score cannot change
                      its weight.
                    </strong>
                  )}
                </Note>
                <Table title="dWeights" data={dp} cols={labels} rows={labels} />
                <Table title="dScores" data={ds} cols={labels} rows={labels} />
                <p>
                  Divide score derivatives by √2. Multiply by K to reach Q.
                  Transpose the divided derivatives and multiply by Q to reach
                  K. Back at X, sum the three paths through the transposed
                  projections.
                </p>
                <div className={s.grid}>
                  {inspect("dQ", dq)}
                  {inspect("dK", dk)}
                  {inspect("dV", dv)}
                  {inspect("dX", dx)}
                </div>
                <p>
                  Each projection gradient collects contributions across
                  positions by multiplying the corresponding derivative on the
                  left by Xᵀ.
                </p>
                <div className={s.grid}>
                  <Table title="dWq" data={dw[0]} />
                  <Table title="dWk" data={dw[1]} />
                  <Table title="dWv" data={dw[2]} />
                </div>
                {step && (
                  <Note>
                    <strong>Preview one gradient descent step</strong>
                    <Slider
                      label="Learning rate"
                      value={rate}
                      on={setRate}
                      min={0}
                      max={3}
                      step={0.01}
                    />
                    <span>
                      Keep inputs fixed. Subtract the learning rate times each
                      gradient from the three projections together. At Wv[0, 0]
                      (first row, first column), {fmt(wv[0][0])} − {fmt(rate)} ×{" "}
                      {fmt(dw[2][0][0])} ≈ {fmt(wv[0][0] - rate * dw[2][0][0])}.
                    </span>
                    <strong aria-live="polite">
                      Loss {fmt(objective, 6)} → {fmt(step.objective, 6)}
                    </strong>
                    <span>
                      Edits stay unchanged. A large step can overshoot the
                      target.
                    </span>
                  </Note>
                )}
                <Table
                  title={labels[keyIndex] + " · paths back to the input"}
                  rows={["Via Q", "Via K", "Via V", "Total dX"]}
                  cols={["Feature 1", "Feature 2"]}
                  data={[...paths.map((path) => path[keyIndex]), dx[keyIndex]]}
                />
                <Note>
                  <strong>
                    Check the shared embedding for “{tokens[keyIndex]}”
                  </strong>
                  <span>
                    Try “red blue red”. Add the first-feature derivatives for
                    every occurrence of the selected word (positions{" "}
                    {check.positions.map((i) => i + 1).join(", ")}).{" "}
                    {check.positions.map((i) => fmt(dx[i][0], 6)).join(" + ")}
                    {" ≈ "}
                    {fmt(check.gradient, 6)}.
                  </span>
                  <span>
                    Nudge that feature at all those positions by ±
                    {check.epsilon}. The centered slope is (
                    {fmt(check.plus, 10)} − {fmt(check.minus, 10)}) /{" "}
                    {2 * check.epsilon} ≈ {fmt(check.numerical, 6)}. Absolute
                    difference before rounding{" "}
                    {fmt(Math.abs(check.numerical - check.gradient), 8)}.
                  </span>
                </Note>
              </div>
            </details>
          </>
        )
      )}
    </>
  );
}
