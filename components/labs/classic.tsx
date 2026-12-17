import { useState } from "react";
import { dot, list, mm, tr } from "./math";
import { Choose, Slider, Step, Note, Table, s, vec, fmt } from "./ui";
import { Plot, curve, type Point } from "./plot";
import { activation, convolution, optimize } from "./classicMath";

export function Vector() {
  const [a, set] = useState(1.5),
    [b, move] = useState(1),
    [m, edit] = useState([
      [1, 1],
      [0, 1],
    ]);
  const [mode, choose] = useState("Addition");
  const x: Point = [a, b],
    y: Point = [2, -0.5],
    p = dot(x, y);
  const base = mode === "Transpose" ? tr(m) : m;
  const result: Point =
    mode === "Addition"
      ? [a + 2, b - 0.5]
      : mode === "Projection"
        ? [(2 * p) / dot(y, y), (-0.5 * p) / dot(y, y)]
        : [dot(x, base[0]), dot(x, base[1])];
  const origin: Point = [0, 0],
    span = Math.max(
      3,
      Math.ceil(Math.abs(result[1])),
      Math.ceil(Math.abs(result[0]) / 2),
    );
  return (
    <>
      <p>
        Move x. Compare it with y = [2, −0.5]. The dot product multiplies
        matching coordinates and adds them. Its sign tells whether x points
        partly along y, opposite it, or has zero overlap.
      </p>
      <div className={s.grid}>
        <Slider label="x₁" value={a} on={set} />
        <Slider label="x₂" value={b} on={move} />
        <Choose
          label="Operation"
          value={mode}
          on={choose}
          options={["Addition", "Projection", "Transform", "Transpose"]}
        />
      </div>
      <Plot
        title="Vectors from the origin"
        bounds={[-2 * span, 2 * span, -span, span]}
        lines={[
          [origin, x],
          [origin, y],
          [origin, result],
        ]}
        arrows
      />
      <Note>
        x (indigo) {vec(x)} · y (green) {vec(y)} · result (orange) {vec(result)}
        <span>
          x · y = {fmt(a)} × 2 − {fmt(b)} × 0.5 = {fmt(p)}
        </span>
        {mode === "Addition"
          ? "Start at the tip of x and walk the displacement y."
          : mode === "Projection"
            ? "The shadow of x on y is y × (x · y) / (y · y). Scaling by the squared length cancels the size of the reference vector."
            : "Each output is a row dotted with x. Transpose swaps rows with columns. The columns of the active matrix show where the unit basis arrows land."}
      </Note>
      {(mode === "Transform" || mode === "Transpose") && (
        <>
          <Table title="Matrix A" data={m} edit={edit} />
          <Table
            title={mode === "Transpose" ? "Aᵀ [x y]" : "A [x y]"}
            data={mm(base, tr([x, y]))}
          />
        </>
      )}
    </>
  );
}

export function Derivative() {
  const [name, set] = useState("Square"),
    [x, move] = useState(1),
    [d, change] = useState(0.8);
  const [f, g] =
    name === "Square"
      ? [(u: number) => u * u, 2 * x]
      : name === "Sine"
        ? [Math.sin, Math.cos(x)]
        : [(u: number) => u ** 3, 3 * x * x];
  const slope = (f(x + d) - f(x)) / d;
  const bound = name === "Square" ? 10 : name === "Sine" ? 2 : 12;
  return (
    <>
      <p>
        A secant joins two samples. Reduce Δ to see how its slope approaches the
        tangent’s instantaneous slope at x.
      </p>
      <div className={s.grid}>
        <Choose
          label="Function"
          value={name}
          on={set}
          options={["Square", "Sine", "Cube"]}
        />
        <Slider label="Point x" value={x} on={move} />
        <Slider
          label="Separation Δ"
          value={d}
          on={change}
          min={0.001}
          max={1}
          step={0.001}
        />
      </div>
      <Plot
        title="Function and two slope estimates"
        bounds={[-3, 3, -bound, bound]}
        lines={[
          curve(f),
          curve((u) => f(x) + (u - x) * slope),
          curve((u) => f(x) + (u - x) * g),
        ]}
        points={[[[x, f(x)]], [[x + d, f(x + d)]]]}
      />
      <Note>
        Dashed secant = ({fmt(f(x + d), 6)} − {fmt(f(x), 6)}) / {d} ={" "}
        {fmt(slope)}
        <span>
          Orange tangent ={" "}
          {name === "Square" ? "2x" : name === "Sine" ? "cos(x)" : "3x²"} ={" "}
          {fmt(g)}. Absolute difference {fmt(Math.abs(slope - g))}.
        </span>
      </Note>
      <p>
        At very small separations, subtracting two almost equal numbers can lose
        significant digits. This slider stops at 0.001.
      </p>
    </>
  );
}

export function Activation() {
  const [name, set] = useState("Sigmoid"),
    [compare, other] = useState("Tanh"),
    [x, move] = useState(-1),
    [n, depth] = useState(5);
  const names = ["Sigmoid", "Tanh", "ReLU", "Leaky ReLU"];
  return (
    <>
      <p>
        Each gate reshapes a signal. Its local slope also scales the gradient
        returning from the next layer. Compare the two functions at the same
        input.
      </p>
      <div className={s.grid}>
        <Choose label="Solid curve" value={name} on={set} options={names} />
        <Choose
          label="Dashed curve"
          value={compare}
          on={other}
          options={names}
        />
        <Slider label="Input x" value={x} on={move} min={-5} max={5} />
        <Slider
          label="Identical slopes in series"
          value={n}
          on={depth}
          min={1}
          max={20}
          step={1}
        />
      </div>
      <Plot
        title="Activation curves"
        bounds={[
          -5,
          5,
          -1.25,
          [name, compare].some((v) => v.includes("ReLU")) ? 5.25 : 1.25,
        ]}
        lines={[name, compare].map((v) =>
          curve((u) => activation(v, u)[0], -5, 5),
        )}
        points={[name, compare].map((v) => [[x, activation(v, x)[0]]])}
      />
      <Table
        title="Signal and backward multiplier"
        data={[name, compare].map((v) => {
          const [a, g] = activation(v, x);
          return [a, g, g ** n];
        })}
        cols={["Output", "Slope", "Slopeⁿ"]}
        rows={[name, compare]}
      />
      <p>
        Move far left. Sigmoid saturates near zero. ReLU blocks the gradient
        throughout the negative half, while the leaky variant retains slope 0.1.
        At zero we use the left slope for either kink.
      </p>
    </>
  );
}

export function Optimizer() {
  const [name, set] = useState("Quadratic"),
    [rate, change] = useState(0.25),
    [n, move] = useState(5);
  const methods = ["Gradient descent", "Momentum", "Adam"],
    results = methods.map((v) => optimize(name, rate, n, v));
  const ymax = Math.max(1, ...results.flat().map((v) => Math.log10(1 + v.L)));
  return (
    <>
      <p>
        Start all methods at x = 2. The plot shows log₁₀(1 + loss) by update, so
        a runaway curve stays visible. For the quadratic x², raising the rate
        above 1 makes plain descent overshoot farther each time.
      </p>
      <div className={s.grid}>
        <Choose
          label="Objective"
          value={name}
          on={set}
          options={["Quadratic", "Double well"]}
        />
        <Slider
          value={rate}
          on={change}
          min={0.01}
          max={1.5}
          step={0.01}
          label="Learning rate"
        />
      </div>
      <Step max={50} value={n} on={move} />
      <Plot
        title="Log loss against update count"
        lines={results.map((r) => r.map(({ L }, i) => [i, Math.log10(1 + L)]))}
        bounds={[0, Math.max(5, n), 0, ymax]}
      />
      <Table
        title="Last valid update"
        rows={["Solid · descent", "Dashed · momentum", "Orange · Adam"]}
        cols={["Step", "x", "Loss"]}
        data={results.map((r) => [
          r.length - 1,
          r[r.length - 1].x,
          r[r.length - 1].L,
        ])}
      />
      <p>
        Momentum adds 90% of its previous direction to the current gradient.
        Adam uses bias-corrected averages of the gradient (0.9) and its square
        (0.999) with ε = 10⁻⁸. Double well uses (x² − 1)² / 4. Paths stop before
        |x| exceeds 10,000.
      </p>
    </>
  );
}

export function Convolution() {
  const [x, input] = useState([
      [1, 1, 0, 0],
      [1, 1, 1, 0],
      [0, 1, 1, 0],
      [0, 0, 0, 0],
    ]),
    [k, kernel] = useState([
      [1, -1],
      [1, -1],
    ]);
  const [stride, skip] = useState(1),
    [pad, padding] = useState(0),
    [at, move] = useState(0);
  const { out, dx, dk, windowAt } = convolution(x, k, stride, pad);
  const n = out.length,
    i = Math.floor(at / n),
    j = at % n,
    patch = windowAt(i, j);
  return (
    <>
      <p>
        Slide a 2 × 2 filter over a grayscale patch. This is the unflipped
        cross-correlation used in many convolution layers. Edit any number and
        follow the selected patch.
      </p>
      <Table title="Image" data={x} edit={input} />
      <Table title="Kernel" data={k} edit={kernel} />
      <div className={s.grid}>
        <Slider
          label="Stride"
          value={stride}
          on={(v) => {
            skip(v);
            move(0);
          }}
          min={1}
          max={2}
          step={1}
        />
        <Slider
          label="Zero padding"
          value={pad}
          on={(v) => {
            padding(v);
            move(0);
          }}
          min={0}
          max={1}
          step={1}
        />
      </div>
      <Step max={n * n - 1} value={at} on={move} />
      <Note>
        Output row {i + 1}, column {j + 1}
        <span>
          {list(4, (a) => fmt(patch.flat()[a]) + " × " + fmt(k.flat()[a])).join(
            " + ",
          )}{" "}
          = {fmt(out[i][j])}
        </span>
      </Note>
      <Table title="Feature map" data={out} />
      <details>
        <summary>Backward through all windows</summary>
        <p>
          Define loss as the sum of all outputs. Each output sends 1 back. Add
          the kernel into each overlapping image region, excluding padding. Add
          the input patches into the kernel gradient because its weights are
          shared.
        </p>
        <Table title="Image gradient" data={dx} />
        <Table title="Filter gradient" data={dk} />
      </details>
    </>
  );
}
