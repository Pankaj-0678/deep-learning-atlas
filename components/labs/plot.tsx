import { useId } from "react";
import { fmt, s } from "./ui";
import { list } from "./math";
export type Point = [number, number];
export const blue = "var(--accent)",
  green = "var(--second)",
  orange = "var(--curve)";
export function Plot({
  lines = [],
  points = [],
  bounds = [-4, 4, -2, 2],
  title,
  arrows = false,
  dashLast = false,
}: {
  lines?: Point[][];
  points?: Point[][];
  bounds?: [number, number, number, number];
  title: string;
  arrows?: boolean;
  dashLast?: boolean;
}) {
  const id = useId();
  const [a, b, c, d] = bounds;
  const x = (u: number) => +(42 + (420 * (u - a)) / (b - a)).toFixed(4),
    y = (v: number) => +(226 - (208 * (v - c)) / (d - c)).toFixed(4);
  const clamp = (n: number, l: number, r: number) =>
    Math.max(l, Math.min(r, n));
  const colors = [blue, green, orange, "var(--text)"];
  return (
    <svg
      className={s.figure}
      viewBox="0 0 500 260"
      role="img"
      aria-label={title}
    >
      <defs>
        <clipPath id={id}>
          <rect x="36" y="12" width="432" height="220" />
        </clipPath>
        {colors.map((color, i) => (
          <marker
            key={i}
            id={id + "end" + i}
            markerWidth="5"
            markerHeight="5"
            refX="4"
            refY="2.5"
            orient="auto-start-reverse"
          >
            <path d="M0 0L5 2.5L0 5Z" fill={color} />
          </marker>
        ))}
      </defs>
      {list(5, (i) => (
        <g key={i} stroke="var(--line)" strokeWidth="1">
          <path
            d={"M" + (42 + 105 * i) + " 18v208 M42 " + (18 + 52 * i) + "h420"}
          />
        </g>
      ))}
      <path
        d={
          "M" + x(clamp(0, a, b)) + " 18v208 M42 " + y(clamp(0, c, d)) + "h420"
        }
        stroke="var(--muted)"
        strokeWidth="1.2"
      />
      <g fill="var(--muted)" fontSize="14" textAnchor="middle">
        {[a, (a + b) / 2, b].map((u, i) => (
          <text key={i} x={x(u)} y="250">
            {fmt(u, 2)}
          </text>
        ))}
        {[c, d].map((v, i) => (
          <text key={i} x="20" y={y(v) + 5}>
            {fmt(v, 1)}
          </text>
        ))}
      </g>
      <g clipPath={"url(#" + id + ")"}>
        {lines.map((line, i) => (
          <polyline
            key={i}
            points={line.map(([u, v]) => x(u) + "," + y(v)).join(" ")}
            stroke={colors[i % 4]}
            strokeWidth={i ? 2.5 : 3.5}
            fill="none"
            strokeDasharray={
              !arrows && i === 1 ? "7 5" : dashLast && i === 2 ? "2 5" : ""
            }
            markerEnd={
              arrows ? "url(#" + id + "end" + (i % 4) + ")" : undefined
            }
          />
        ))}
        {points.map((group, i) =>
          group.map(([u, v], j) => (
            <circle
              key={i + "-" + j}
              r={group.length > 10 ? 3 : 5}
              cx={x(u)}
              cy={y(v)}
              fill={colors[i % 4]}
              stroke="var(--panel)"
              strokeWidth={group.length > 10 ? 0 : 1.5}
            />
          )),
        )}
      </g>
    </svg>
  );
}
export const curve = (fn: (x: number) => number, a = -4, b = 4): Point[] =>
  list(201, (i) => {
    const x = a + ((b - a) * i) / 200;
    return [x, fn(x)];
  });
