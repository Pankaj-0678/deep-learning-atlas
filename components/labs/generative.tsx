import { useMemo, useState } from "react";
import { Choose, Slider, Note, Step, Table, s, fmt, vec } from "./ui";
import { list } from "./math";
import { Plot, type Point } from "./plot";
import { cloud, estimate, scalarTrace, schedule } from "./diffusionMath";

export function Diffusion({ two = false }: { two?: boolean }) {
  const [n, count] = useState(16),
    [end, level] = useState(0.25),
    [name, choose] = useState("Linear"),
    [step, move] = useState(5),
    [seed, draw] = useState(39);
  const alphas = useMemo(
    () => schedule(n, end, name === "Linear"),
    [n, end, name],
  );
  const t = step > n ? 2 * n - step : step;
  return (
    <>
      <p>
        Step from clean data to noise and back. Each forward step keeps √(1 − β)
        of its input and adds independent normal noise scaled by √β. Linear
        schedules ramp β from the chosen maximum divided by the step count to
        that maximum.
      </p>
      <div className={s.grid}>
        <Choose
          label="Schedule"
          options={["Linear", "Constant"]}
          value={name}
          on={choose}
        />
        <Slider label="Maximum β" min={0.05} max={0.4} value={end} on={level} />
        <Slider
          label="Forward steps"
          min={4}
          max={40}
          step={1}
          value={n}
          on={(v) => {
            count(v);
            move(0);
          }}
        />
      </div>
      <Step value={step} on={move} max={2 * n} />
      <strong>
        {step <= n ? "Forward →" : "← Reverse"} · t = {t} · cumulative α ={" "}
        {fmt(alphas[t])}
      </strong>
      {two ? (
        <Cloud alphas={alphas} seed={seed} t={t} reverse={step > n} />
      ) : (
        <Scalar alphas={alphas} seed={seed} t={t} reverse={step > n} />
      )}
      <button onClick={() => draw(seed + 1)}>
        Resample noise · seed {seed}
      </button>
    </>
  );
}
type TraceProps = {
  alphas: number[];
  seed: number;
  t: number;
  reverse: boolean;
};
function Scalar({ alphas, seed, t, reverse }: TraceProps) {
  const { forward, ddpm, ddim } = scalarTrace(1, alphas, seed);
  const a = alphas[t],
    x = reverse ? ddpm[t] : forward[t],
    hat = t ? estimate(x, a) : x;
  const path = (values: number[]): Point[] => values.map((v, i) => [i, v]);
  return (
    <>
      <Plot
        title="Trajectory against time, forward and two reverse paths"
        bounds={[0, alphas.length - 1, -4, 4]}
        lines={[path(forward), path(ddpm), path(ddim)]}
        points={[[[t, x]]]}
      />
      <Note>
        Original +1 · forward {fmt(forward[t])} · dashed DDPM {fmt(ddpm[t])} ·
        orange DDIM {fmt(ddim[t])}
        <span>
          {reverse ? "DDPM" : "Forward"} sample {fmt(x)} → estimated clean{" "}
          {fmt(hat)}.{" "}
          {t
            ? "Predicted noise " +
              fmt((x - Math.sqrt(a) * hat) / Math.sqrt(1 - a)) +
              "."
            : "At t = 0 no noise remains to predict."}
        </span>
      </Note>
      <p>
        Assume equally likely clean values ±1. Their Gaussian likelihoods give
        an exact conditional mean tanh(√ᾱ x / (1 − ᾱ)). We use that analytic
        predictor. Both reverse paths start from the same forward endpoint. DDPM
        adds posterior noise at each step except the last, while deterministic
        DDIM reuses the predicted noise. Either path can settle on the other
        sign.
      </p>
    </>
  );
}
function Cloud({ alphas, t, seed, reverse }: TraceProps) {
  const sim = useMemo(() => cloud(alphas, seed), [alphas, seed]);
  const points = (reverse ? sim.reverse : sim.forward)[t];
  const arrows: Point[][] = t
    ? list(28, (i) => {
        const x: Point = [(i % 7) - 3, Math.floor(i / 7) - 1.5],
          y = sim.predict(x, t);
        return [x, [x[0] * 0.8 + y[0] * 0.2, x[1] * 0.8 + y[1] * 0.2]];
      })
    : [];
  return (
    <>
      <Plot
        title="Two clusters, sample points and denoising field"
        bounds={[-4, 4, -2.25, 2.25]}
        points={[points as Point[]]}
        lines={arrows}
        arrows
      />
      <Note>
        {t
          ? "Fitted weights " +
            vec(sim.weights[t]) +
            ". Arrows move one fifth of the way toward the predicted clean point."
          : "Inspect how much cluster spread survives."}{" "}
        First plotted sample {vec(points[0])}.
      </Note>
      <p>
        We sample two equal groups around ±[1.5, 0.75] with standard deviation
        0.2. At each t, train two output weights on 512 separate noisy examples
        by least squares with a 0.001 penalty. Both outputs multiply a single
        feature tanh(√ᾱ (x + y/2) / (1 − ᾱ + 0.03)).
      </p>
      <p>
        Reverse starts from fresh Gaussian noise. The small predictor compresses
        within-cluster variation. With too little total noise, the forward
        endpoint still differs from that starting distribution. Points beyond
        the axes are clipped.
      </p>
    </>
  );
}

export function Latent() {
  const [r, red] = useState(0.9),
    [g, green] = useState(0.25),
    [b, blue] = useState(0.5),
    [t, mix] = useState(0.5);
  const x = [r, g, b],
    y = [0.1, 0.8, 0.9];
  const encode = (a: number[]): Point => [(a[0] + a[1]) / 2, a[2]];
  const decode = ([u, v]: Point) => [u, u, v];
  const a = encode(x),
    c = encode(y),
    z: Point = [a[0] * (1 - t) + c[0] * t, a[1] * (1 - t) + c[1] * t];
  const colors = [x, decode(a), decode(z), decode(c), y];
  return (
    <>
      <p>
        Compress three color channels into two numbers. Store the mean of red
        and green plus the original blue. Copy that mean back to both channels
        in the decoder. This fixed linear autoencoder loses the difference
        between red and green.
      </p>
      <div className={s.grid}>
        <Slider label="Red" value={r} on={red} min={0} max={1} />
        <Slider label="Green" value={g} on={green} min={0} max={1} />
        <Slider label="Blue" value={b} on={blue} min={0} max={1} />
        <Slider label="Blend toward B" value={t} on={mix} min={0} max={1} />
      </div>
      <Plot
        title="Latent space with original codes and interpolated point"
        bounds={[0, 1, 0, 1]}
        lines={[[a, c]]}
        points={[[a], [c], [z]]}
      />
      <Note>
        Code A {vec(a)} · Code B {vec(c)} · Blend (orange) {vec(z)}. Squared
        reconstruction error for A = {fmt((r - g) ** 2 / 2)}.
      </Note>
      <div className={s.flow}>
        {colors.map((v, i) => (
          <div className={s.node} key={i}>
            <span
              style={{
                height: 45,
                borderRadius: 6,
                background:
                  "rgb(" + v.map((u) => Math.round(255 * u)).join(",") + ")",
              }}
            />
            {["A", "Decoded A", "Blend", "Decoded B", "B"][i]}
          </div>
        ))}
      </div>
      <Table
        title="Decoded blend"
        data={[decode(z)]}
        cols={["Red", "Green", "Blue"]}
      />
    </>
  );
}
