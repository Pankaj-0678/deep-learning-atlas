import { useState } from "react";
import { Table, Slider, Note, Step, s, fmt, Choose } from "./ui";
import { costs, embedding, transformer } from "./transformerMath";

const stages = [
  [
    "Token lookup",
    "3 IDs → 3 × 4",
    "Each token reads one row of E. Here each word appears once.",
    "E[ids]",
    "Add derivatives back to the corresponding rows. Repeated IDs would accumulate.",
  ],
  [
    "Position",
    "3 × 4 → 3 × 4",
    "Give identical words distinct positions. The adjustable scale multiplies each sine and cosine pair.",
    "X = E[ids] + scale × P",
    "Addition passes the full gradient to the token vectors.",
  ],
  [
    "Two heads",
    "3 × 4 → 3 × 4",
    "Split X in half by features. In each half U, apply causal attention with identity query, key and value projections. Concatenate the heads.",
    "A = softmax(mask(UUᵀ / √2)), head = AU",
    "Each head sends three gradients through queries, keys and values. Causality excludes later words.",
  ],
  [
    "First skip",
    "3 × 4 → 3 × 4",
    "Keep the original features available after the context mix.",
    "R = X + heads",
    "Send the same derivative down both branches. Their contributions add back at X.",
  ],
  [
    "Layer norm",
    "3 × 4 → 3 × 4",
    "Subtract the row mean and divide by the square root of row variance plus 0.00001. Unit gain and zero offset keep this example small.",
    "Z = (R − mean) / std",
    "For upstream g, subtract mean(g) and Z × mean(g × Z), then divide by std. All features share the mean and variance.",
  ],
  [
    "Feedforward",
    "3 × 4 → 3 × 4",
    "Use identity matrices around a tanh activation to isolate its effect. Larger blocks usually expand the width here.",
    "F = tanh(Z)",
    "Multiply the incoming signal by 1 − F² on this branch.",
  ],
  [
    "Second skip",
    "3 × 4 → 3 × 4",
    "Combine normalized and transformed features.",
    "Y = Z + F",
    "Split the gradient into the direct route and the route through tanh.",
  ],
  [
    "Logits",
    "3 × 4 → 3 × 3",
    "Use a fixed matrix W with three columns to score red, blue and sky.",
    "S = YW",
    "Multiply the logit derivative by Wᵀ to reach Y.",
  ],
  [
    "Probabilities",
    "3 × 3 → 3 × 3",
    "Normalize each row. Use the last row to predict red next.",
    "P = softmax(S), L = −log(P[last, red])",
    "Only that probability has derivative −1/P. Applying the softmax Jacobian yields probabilities minus the one-hot target in the last row.",
  ],
];
export function Transformer() {
  const [e, edit] = useState(embedding),
    [scale, change] = useState(1),
    [step, move] = useState(0);
  const { loss, values, gradients } = transformer(e, scale);
  const i = step > 8 ? 16 - step : step;
  const [title, shape, why, code, grad] = stages[i];
  const rows = ["red", "blue", "sky"];
  return (
    <>
      <p>
        Trace “red blue sky” through a small illustrative decoder. Select a
        stage or step through the forward pass and back. The loss asks how
        surprising it would be to see “red” next.
      </p>
      <details>
        <summary>Edit input embeddings in sentence order</summary>
        <Table title="E" data={e} edit={edit} rows={rows} />
      </details>
      <Slider label="Position scale" value={scale} on={change} min={0} />
      <div className={s.flow}>
        {stages.map(([name], j) => (
          <button
            key={name}
            aria-pressed={j === i}
            onClick={() => move(step > 8 ? 16 - j : j)}
          >
            {j + 1}. {name}
          </button>
        ))}
      </div>
      <Step value={step} on={move} max={16} />
      <Note>
        <strong>
          {step > 8 ? "← Backward" : "Forward →"} · {title} · {shape}
        </strong>
        {why}
        <span>{code}</span>
      </Note>
      <Table title="Stage output" rows={rows} data={values[i]} />
      <p>{grad}</p>
      <Table
        title="Derivative of loss with respect to this output"
        rows={rows}
        data={gradients[i]}
      />
      <strong>Final loss {fmt(loss)}</strong>
    </>
  );
}

export function Cost() {
  const [n, length] = useState(128),
    [d, width] = useState(64),
    [heads, split] = useState(4);
  const data = costs(n, d, heads);
  return (
    <>
      <p>
        Compare one forward pass over n tokens at width d and batch size one.
        Assume equal input and hidden widths. A multiply-accumulate (MAC)
        multiplies two values and adds the result to a running sum.
      </p>
      <div className={s.grid}>
        <Slider
          label="Tokens n"
          min={16}
          max={1024}
          step={16}
          value={n}
          on={length}
        />
        <Slider
          label="Width d"
          min={32}
          max={512}
          step={32}
          value={d}
          on={width}
        />
        <Choose
          label="Heads"
          value={String(heads)}
          options={["1", "2", "4", "8"]}
          on={(v) => split(+v)}
        />
      </div>
      <Table
        title="Approximate cost per layer"
        rows={["RNN", "GRU", "LSTM", "Transformer"]}
        cols={["Weights", "MACs", "MiB", "Serial steps"]}
        data={data.map(([w, m, a, t]) => [w, m, (a * 4) / 2 ** 20, t])}
      />
      <p>
        Recurrent layers use 1, 3 or 4 pairs of d × d matrices and depend on the
        previous state at each position. A Transformer uses four projections
        plus a feedforward expansion to 4d and back, giving 12d² weights.
        Scoring and mixing add 2n²d MACs. Known input positions can run in
        parallel, though generation remains sequential.
      </p>
      <p>
        Memory counts only selected float32 activations. We count one hidden
        output per recurrent step, versus queries, keys, values, outputs and one
        full attention map per head. This excludes weights, gates, cell states,
        gradients, feedforward intermediates, bias and normalization. Optimized
        kernels can avoid materializing full maps. These estimates do not
        predict wall-clock speed.
      </p>
    </>
  );
}
