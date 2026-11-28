"use client";

/**
 * Two small charts, drawn as inline SVG so the page carries no charting
 * dependency. Both follow the project's figure conventions: one axis, thin
 * marks, a recessive grid, direct labels instead of a number on every point,
 * and the categorical hues the report's figures use.
 */

const C1 = "var(--c1)";
const C3 = "var(--c3)";
const INK2 = "var(--ink-2)";
const GRID = "var(--grid)";

export function ProbabilityBars({
  labels,
  values,
  highlight,
}: {
  labels: string[];
  values: number[];
  highlight: boolean[];
}) {
  const rowH = 26;
  const padL = 86;
  const padR = 56;
  const h = labels.length * rowH + 26;
  const max = Math.max(...values, 0.02);
  // A probability has a true zero, so the bars start at zero; the axis is the
  // full range to the largest value rather than a zoomed window.
  const w = 520;
  const plot = w - padL - padR;
  const ticks = [0, 0.25, 0.5, 0.75, 1].filter((t) => t <= max * 1.08);

  return (
    <svg
      viewBox={`0 0 ${w} ${h}`}
      width="100%"
      role="img"
      aria-label="Predicted probability for each tissue of origin"
    >
      {ticks.map((t) => (
        <g key={t}>
          <line
            x1={padL + (t / (max * 1.08)) * plot}
            x2={padL + (t / (max * 1.08)) * plot}
            y1={4}
            y2={h - 20}
            stroke={GRID}
            strokeWidth={1}
          />
          <text
            x={padL + (t / (max * 1.08)) * plot}
            y={h - 7}
            fontSize={10}
            fill={INK2}
            textAnchor="middle"
          >
            {t}
          </text>
        </g>
      ))}
      {labels.map((lab, i) => {
        const y = 6 + i * rowH;
        const bw = Math.max((values[i] / (max * 1.08)) * plot, 1.5);
        return (
          <g key={lab}>
            <text
              x={padL - 8}
              y={y + 13}
              fontSize={12}
              fill="var(--ink)"
              textAnchor="end"
            >
              {highlight[i] ? "✓ " : ""}
              {lab}
            </text>
            <rect
              x={padL}
              y={y + 4}
              width={bw}
              height={12}
              rx={4}
              fill={highlight[i] ? C3 : C1}
            />
            <text
              x={padL + bw + 6}
              y={y + 14}
              fontSize={11}
              fill={INK2}
              style={{ fontVariantNumeric: "tabular-nums" }}
            >
              {values[i] < 0.001 ? "<0.001" : values[i].toFixed(3)}
            </text>
          </g>
        );
      })}
    </svg>
  );
}

export function SurvivalCurve({
  survival,
  observed,
  event,
}: {
  survival: number[];
  observed: number | null;
  event: boolean;
}) {
  const w = 520;
  const h = 210;
  const padL = 44;
  const padR = 16;
  const padT = 10;
  const padB = 34;
  const plotW = w - padL - padR;
  const plotH = h - padT - padB;
  const n = survival.length;
  const x = (i: number) => padL + (i / (n - 1)) * plotW;
  const y = (v: number) => padT + (1 - v) * plotH;
  const pts = survival.map((v, i) => `${x(i)},${y(v)}`).join(" ");
  // The observed follow-up is placed on the interval axis by its rank, which
  // is all the discrete-time head defines; the bins are not evenly spaced in
  // months and the axis does not pretend they are.
  const obsAt =
    observed === null
      ? null
      : Math.max(0, Math.min(n - 1, Math.round((observed / 120) * (n - 1))));

  return (
    <svg
      viewBox={`0 0 ${w} ${h}`}
      width="100%"
      role="img"
      aria-label="Predicted survival probability over the model's intervals"
    >
      {[0, 0.25, 0.5, 0.75, 1].map((t) => (
        <g key={t}>
          <line
            x1={padL}
            x2={w - padR}
            y1={y(t)}
            y2={y(t)}
            stroke={GRID}
            strokeWidth={1}
          />
          <text x={padL - 8} y={y(t) + 4} fontSize={10} fill={INK2} textAnchor="end">
            {t.toFixed(2)}
          </text>
        </g>
      ))}
      {obsAt !== null && observed !== null && (
        <>
          <line
            x1={x(obsAt)}
            x2={x(obsAt)}
            y1={padT}
            y2={padT + plotH}
            stroke={INK2}
            strokeWidth={1}
            strokeDasharray="4 3"
          />
          <text x={x(obsAt) + 5} y={padT + 12} fontSize={10.5} fill={INK2}>
            {event ? "death" : "last seen"} at {observed.toFixed(0)} mo
          </text>
        </>
      )}
      <polyline points={pts} fill="none" stroke={C1} strokeWidth={2} />
      {survival.map((v, i) => (
        <circle key={i} cx={x(i)} cy={y(v)} r={3.2} fill={C1} />
      ))}
      <text
        x={padL}
        y={h - 8}
        fontSize={10}
        fill={INK2}
      >
        interval 1
      </text>
      <text
        x={w - padR}
        y={h - 8}
        fontSize={10}
        fill={INK2}
        textAnchor="end"
      >
        interval {n}
      </text>
    </svg>
  );
}
