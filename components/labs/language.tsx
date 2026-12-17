import { useState } from "react";
import { dot, list } from "./math";
import {
  corpus,
  words,
  initial,
  trainEmbedding,
  distribution,
  tokenize,
  positional,
} from "./languageMath";
import { Table, Slider, Field, Note, Choose, s, vec, fmt } from "./ui";
import { Plot, curve, type Point } from "./plot";

export function Embedding() {
  const [word, select] = useState("snow"),
    [n, train] = useState(0);
  const { loss, x, dx } = trainEmbedding(n);
  const query = words.indexOf(word),
    ref = x[query];
  const cosine = (u: number[], v: number[]) =>
    dot(u, v) / Math.max(1e-12, Math.hypot(...u) * Math.hypot(...v));
  const closest = words
    .map((w, i) => ({ w, i, sim: cosine(ref, x[i]) }))
    .filter((o) => o.i !== query)
    .sort((a, b) => b.sim - a.sim)[0];
  const bound = Math.max(1, ...x.flat().map(Math.abs)) * 1.1;
  return (
    <>
      <p>
        Our tiny corpus contains eight pairs. Predict each neighbor in both
        directions with a dot product and full softmax. Move two tables, one for
        inputs and one for outputs, by subtracting twice the mean loss gradient.
        The chart shows input vectors directly.
      </p>
      <Note>{corpus.join(" · ")}</Note>
      <div className={s.grid}>
        <Choose label="Query word" options={words} value={word} on={select} />
        <Slider
          label="Full-batch updates"
          min={0}
          max={150}
          step={1}
          value={n}
          on={train}
        />
      </div>
      <button
        className={s.primary}
        disabled={n >= 150}
        onClick={() => train(Math.min(n + 10, 150))}
      >
        Train 10 steps (up to 150)
      </button>
      <Plot
        title="Words on two learned axes"
        bounds={[-bound * 2, bound * 2, -bound, bound]}
        lines={[
          [[0, 0], ref as Point],
          [[0, 0], x[closest.i] as Point],
        ]}
        points={[x as Point[], [x[closest.i] as Point], [ref as Point]]}
      />
      <Note>
        Mean cross-entropy {fmt(loss)} · {word} (orange) → {closest.w} (green),
        cosine {fmt(closest.sim)}
        <span>
          Next input update for {word} = {vec(dx[query].map((v) => -2 * v))}.
        </span>
      </Note>
      <Table
        title="Cosine compared with query"
        rows={words}
        cols={["x", "y", "Before", "Now"]}
        data={x.map((r, i) => [
          ...r,
          cosine(initial[i], initial[query]),
          cosine(r, ref),
        ])}
      />
      <p>
        Cosine divides the dot product by both vector lengths. Look for words
        that share neighbors. This tiny dataset cannot establish general
        semantic similarity.
      </p>
    </>
  );
}

export function Tokenization() {
  const [sentence, write] = useState("cool pools cool"),
    [rules, change] = useState("o+o, c+oo, coo+l, p+oo");
  const [mode, set] = useState("Pair merges");
  const chars = Array.from(sentence),
    words = sentence.match(/\S+|\s+/gu) ?? [],
    merged = tokenize(sentence, rules);
  const tokens =
    mode === "Characters" ? chars : mode === "Words" ? words : merged;
  const vocab = [...new Set(tokens)];
  return (
    <>
      <p>
        A tokenizer breaks text into reusable symbols. Compare Unicode code
        points, whitespace-delimited words with gaps retained, and the merge
        stage of byte-pair encoding (BPE) on characters.
      </p>
      <Field label="Text" value={sentence} on={write} />
      <Choose
        label="Method"
        options={["Characters", "Words", "Pair merges"]}
        value={mode}
        on={set}
      />
      <Field
        label="Ordered merge rules · left+right, up to 15"
        value={rules}
        on={change}
      />
      <Note>
        Characters {chars.length} · Words and gaps {words.length} · Merged{" "}
        {merged.length}
      </Note>
      <div className={s.row}>
        {tokens.map((v, i) => (
          <div key={i} className={s.node} style={{ padding: 8 }}>
            {v.replaceAll(" ", "␣")} · {vocab.indexOf(v)}
          </div>
        ))}
      </div>
      <p>
        This sequence uses {vocab.length} distinct tokens. IDs follow first
        appearance in this text. A production tokenizer freezes its vocabulary
        after training. Each rule joins adjacent matches from left to right.
        Remove o+o and see why later rules stop working.
      </p>
    </>
  );
}

export function Sampling() {
  const names = ["wind", "cloud", "rain", "mist", "sun"];
  const [logits, edit] = useState([[2, 1.8, 0.5, 0, -0.3]]),
    [t, temp] = useState(1),
    [k, count] = useState(5),
    [p, mass] = useState(0.9),
    [history, save] = useState<string[]>([]);
  const probs = distribution(logits[0], t, k, p);
  const sample = () => {
    let u = Math.random();
    const i = probs.findIndex((v) => (u -= v) < 0);
    save((h) => [
      ...h.slice(-29),
      names[i < 0 ? probs.findIndex((v) => v > 0) : i],
    ]);
  };
  return (
    <>
      <p>
        Divide logits by temperature, then take softmax. Keep the top k
        candidates and renormalize. Keep the shortest descending prefix reaching
        probability p, then normalize once more.
      </p>
      <Table title="Logits" cols={names} data={logits} edit={edit} />
      <div className={s.grid}>
        <Slider label="Temperature" min={0.1} max={3} value={t} on={temp} />
        <Slider label="Top k" min={1} max={5} step={1} value={k} on={count} />
        <Slider label="Top p" min={0.05} max={1} value={p} on={mass} />
      </div>
      <Table title="Sampling probabilities" data={[probs]} cols={names} />
      <button className={s.primary} onClick={sample}>
        Sample a token
      </button>
      <Note>
        <strong>Last 30 draws</strong>
        <span aria-live="polite">{history.join(" ") || "No draws yet."}</span>
      </Note>
      <p>
        The draws are random. A language model would recalculate logits after
        each token. Here the logits stay fixed until edited, so you can isolate
        the sampling rule.
      </p>
    </>
  );
}

export function Position() {
  const [position, set] = useState(3),
    [d, width] = useState(6),
    [pair, select] = useState(0);
  const rows = list(10, (i) => positional(i, d));
  const [sin, cos] = rows[position].slice(pair * 2),
    divisor = 10000 ** ((2 * pair) / d);
  return (
    <>
      <p>
        Each pair of columns forms a clock. Position i advances pair j by i /
        10000^(2j/d) radians from zero. Increase j to slow the clock. Compare
        sine (solid) and cosine (dashed).
      </p>
      <div className={s.grid}>
        <Slider
          label="Position i"
          min={0}
          max={9}
          value={position}
          on={set}
          step={1}
        />
        <Slider
          label="Width d"
          min={4}
          max={16}
          value={d}
          on={(v) => {
            width(v);
            select(0);
          }}
          step={2}
        />
        <Slider
          label="Pair j"
          min={0}
          max={d / 2 - 1}
          step={1}
          value={pair}
          on={select}
        />
      </div>
      <Plot
        title="Sine and cosine against position"
        lines={[Math.sin, Math.cos].map((fn) =>
          curve((u) => fn(u / divisor), 0, 9),
        )}
        points={[[[position, sin]], [[position, cos]]]}
        bounds={[0, 9, -1.2, 1.2]}
      />
      <Note>
        Pair {pair} at position {position} = {vec([sin, cos])}. For a rotary
        encoding, rotate a query pair [1, 0.5] by this angle to get [cos − 0.5
        sin, sin + 0.5 cos] = {vec([cos - 0.5 * sin, sin + 0.5 * cos])}. Its
        length stays √1.25.
      </Note>
      <Table
        title="Sinusoidal position vectors"
        rows={list(10, String)}
        data={rows}
      />
    </>
  );
}
