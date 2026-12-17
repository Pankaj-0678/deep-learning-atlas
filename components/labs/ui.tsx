import { useState, type ReactNode } from "react";
import { ChevronLeft, ChevronRight, Play, Pause } from "lucide-react";
import { useEffect } from "react";
import type { Matrix } from "./math";
import s from "./lab.module.css";
export { s };
export const fmt = (n: number, d = 4) =>
  n === -Infinity
    ? "masked"
    : n === 0
      ? "0"
      : Math.abs(n) < 10 ** -d || Math.abs(n) > 9999
        ? n.toExponential(2)
        : String(+n.toFixed(d));
export const vec = (arr: number[]) =>
  "[" + arr.map((v) => fmt(v)).join(", ") + "]";
export function Slider({
  label,
  value,
  min = -2,
  max = 2,
  step = 0.05,
  on,
}: {
  label: string;
  value: number;
  min?: number;
  max?: number;
  step?: number;
  on: (x: number) => void;
}) {
  return (
    <label>
      <span>
        <output>{fmt(value)}</output>
        {label}
      </span>
      <input
        type="range"
        aria-label={label}
        value={value}
        min={min}
        max={max}
        step={step}
        onChange={(e) => on(+e.target.value)}
      />
    </label>
  );
}
export function Field({
  label,
  value,
  on,
}: {
  label: string;
  value: string;
  on: (v: string) => void;
}) {
  return (
    <label>
      {label}
      <input
        value={value}
        maxLength={160}
        onChange={(e) => on(e.target.value)}
      />
    </label>
  );
}
export function Choose({
  options,
  value,
  on,
  label,
}: {
  options: string[];
  value: string;
  on: (v: string) => void;
  label: string;
}) {
  return (
    <label>
      {label}
      <select value={value} onChange={(e) => on(e.target.value)}>
        {options.map((x) => (
          <option key={x}>{x}</option>
        ))}
      </select>
    </label>
  );
}
export function Note({ children }: { children: ReactNode }) {
  return <div className={s.callout}>{children}</div>;
}
export function Table({
  title,
  data,
  cols,
  rows,
  edit,
}: {
  title: string;
  data: Matrix;
  cols?: string[];
  rows?: string[];
  edit?: (m: Matrix) => void;
}) {
  const mag = Math.max(
    0.00001,
    ...data.flat().filter(Number.isFinite).map(Math.abs),
  );
  return (
    <div className={s.table} tabIndex={0} role="region" aria-label={title}>
      <table>
        <caption>
          {title} · {data.length} × {data[0].length}
        </caption>
        {cols && (
          <thead>
            <tr>
              {rows && <th />}
              {cols.map((v, j) => (
                <th key={j} scope="col">
                  {v}
                </th>
              ))}
            </tr>
          </thead>
        )}
        <tbody>
          {data.map((r, i) => (
            <tr key={i}>
              {rows && <th scope="row">{rows[i]}</th>}
              {r.map((v, j) => (
                <td
                  key={j}
                  style={{
                    background: Number.isFinite(v)
                      ? "color-mix(in srgb, var(" +
                        (v < 0 ? "--curve" : "--accent") +
                        ") " +
                        (4 + (22 * Math.abs(v)) / mag).toFixed(3) +
                        "%, transparent)"
                      : "var(--bg)",
                  }}
                >
                  {edit ? (
                    <input
                      aria-label={
                        title + " row " + (i + 1) + " column " + (j + 1)
                      }
                      type="number"
                      defaultValue={v}
                      onBlur={(e) => {
                        e.currentTarget.value = String(v);
                      }}
                      min={-10}
                      max={10}
                      step=".1"
                      onChange={(e) => {
                        const value = Math.max(
                          -10,
                          Math.min(10, +e.target.value),
                        );
                        edit(
                          data.map((r, a) =>
                            r.map((u, b) => (i === a && j === b ? value : u)),
                          ),
                        );
                      }}
                    />
                  ) : (
                    fmt(v)
                  )}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
export function Step({
  value,
  on,
  max,
}: {
  value: number;
  on: (n: number) => void;
  max: number;
}) {
  const [playing, play] = useState(false);
  useEffect(() => {
    if (!playing) return;
    const t = setTimeout(() => {
      on(Math.min(value + 1, max));
      if (value >= max - 1) play(false);
    }, 1000);
    return () => clearTimeout(t);
  }, [playing, on, value, max]);
  return (
    <div className={s.row}>
      <button
        aria-label="Previous step"
        disabled={value <= 0}
        onClick={() => {
          play(false);
          on(value - 1);
        }}
      >
        <ChevronLeft size={16} />
      </button>
      <button
        aria-label="Next step"
        disabled={value >= max}
        onClick={() => {
          play(false);
          on(value + 1);
        }}
      >
        <ChevronRight size={16} />
      </button>
      <span>
        Step {value + 1} / {max + 1}
      </span>
      <button
        disabled={max === 0}
        onClick={() => {
          if (value >= max) on(0);
          play(!playing);
        }}
      >
        {playing ? <Pause size={13} /> : <Play size={13} />}{" "}
        {playing ? "Pause" : "Play"}
      </button>
    </div>
  );
}
