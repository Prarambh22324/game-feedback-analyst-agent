import { useEffect, useId, useState } from "react";
import { api } from "../api/client.js";

// Two measures with different scales (% recommended 0..100, sentiment -1..1) get two small
// charts sharing one x-axis, never one chart with two y-axes. One series each, so no legend.
// Low-sample patches are hatched and say so in the tooltip and table (not color alone).

const W = 600;
const M = { left: 44, right: 14, top: 14 };
const PLOT_W = W - M.left - M.right;
const BAR_MAX = 34;

function shortName(v) {
  return v.startsWith("(") ? "before first" : v.split(" (")[0].slice(0, 16);
}

// A bar whose data end (away from the baseline) has 4px rounded corners.
function barPath(x, w, yBase, yVal) {
  const up = yVal <= yBase;
  const h = Math.abs(yBase - yVal);
  const r = Math.min(4, h, w / 2);
  if (h < 0.5) return "";
  if (up) {
    return `M${x},${yBase} V${yVal + r} Q${x},${yVal} ${x + r},${yVal} H${x + w - r} Q${x + w},${yVal} ${x + w},${yVal + r} V${yBase} Z`;
  }
  return `M${x},${yBase} V${yVal - r} Q${x},${yVal} ${x + r},${yVal} H${x + w - r} Q${x + w},${yVal} ${x + w},${yVal - r} V${yBase} Z`;
}

function Panel({ title, groups, value, domain, ticks, format, height, showX, active, setActive }) {
  const plotH = height - M.top - (showX ? 58 : 10);
  const [lo, hi] = domain;
  const y = (v) => M.top + ((hi - v) / (hi - lo)) * plotH;
  const band = PLOT_W / groups.length;
  const barW = Math.min(BAR_MAX, band - 2); // >= 2px surface gap between bars
  const base = y(Math.max(lo, Math.min(hi, 0)));
  const last = groups.length - 1;
  const hatchId = `hatch-${useId().replace(/:/g, "")}`; // unique per panel

  return (
    <figure className="chart-panel">
      <figcaption>{title}</figcaption>
      <svg viewBox={`0 0 ${W} ${height}`} role="img" aria-label={title}>
        <defs>
          <pattern id={hatchId} width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
            <rect width="6" height="6" fill="var(--series-1-soft)" />
            <line x1="0" y1="0" x2="0" y2="6" stroke="var(--series-1)" strokeWidth="2" />
          </pattern>
        </defs>
        {ticks.map((t) => (
          <g key={t}>
            <line
              x1={M.left}
              x2={W - M.right}
              y1={y(t)}
              y2={y(t)}
              className={t === 0 ? "axis-zero" : "grid"}
            />
            <text x={M.left - 6} y={y(t)} className="tick" textAnchor="end" dominantBaseline="middle">
              {format(t)}
            </text>
          </g>
        ))}
        {groups.map((g, i) => {
          const cx = M.left + band * i + band / 2;
          const v = value(g);
          return (
            <g key={g.group}>
              <path
                d={barPath(cx - barW / 2, barW, base, y(v))}
                fill={g.low_sample ? `url(#${hatchId})` : "var(--series-1)"}
                opacity={active == null || active === i ? 1 : 0.45}
              />
              {i === last && (
                <text
                  x={cx}
                  y={v >= 0 ? y(v) - 5 : y(v) + 12}
                  className="direct-label"
                  textAnchor="middle"
                >
                  {format(v)}
                </text>
              )}
              {showX && (
                <text
                  className="tick"
                  transform={`translate(${cx},${M.top + plotH + 12}) rotate(-35)`}
                  textAnchor="end"
                >
                  {shortName(g.group)}
                </text>
              )}
              {/* hit target: the whole column, larger than the bar */}
              <rect
                x={M.left + band * i}
                y={M.top}
                width={band}
                height={plotH}
                fill="transparent"
                tabIndex={0}
                aria-label={`${g.group}: ${format(v)}`}
                onMouseEnter={() => setActive(i)}
                onMouseLeave={() => setActive(null)}
                onFocus={() => setActive(i)}
                onBlur={() => setActive(null)}
              />
            </g>
          );
        })}
      </svg>
    </figure>
  );
}

// Tooltip beside the hovered column, flipped to its left in the right half of the chart.
function tooltipPos(i, n) {
  const x = ((M.left + (PLOT_W / n) * (i + 0.5)) / W) * 100;
  return x < 55 ? { left: `calc(${x}% + 22px)` } : { right: `calc(${100 - x}% + 22px)` };
}

const pct = (v) => `${Math.round(v)}%`;
const sent = (v) => (v > 0 ? `+${v.toFixed(2)}` : v.toFixed(2));

export default function SentimentByPatchChart({ game }) {
  const [data, setData] = useState(null);
  const [error, setError] = useState(null);
  const [active, setActive] = useState(null);
  const [table, setTable] = useState(false);

  useEffect(() => {
    if (!game) return;
    let live = true;
    setData(null);
    setError(null);
    api
      .sentimentByPatch(game)
      .then((d) => live && setData(d))
      .catch((e) => live && setError(e.message));
    return () => {
      live = false;
    };
  }, [game]);

  if (error) return <p className="msg-error">{error}</p>;
  if (!data) return <p className="muted">Loading chart…</p>;
  const groups = data.groups;
  const g = active != null ? groups[active] : null;

  return (
    <div className="viz-root">
      <div className="panel-head">
        <h3>Sentiment by patch</h3>
        <button type="button" className="link" onClick={() => setTable((t) => !t)}>
          {table ? "Show chart" : "Show table"}
        </button>
      </div>
      {table ? (
        <table className="data-table">
          <thead>
            <tr>
              <th>Patch</th>
              <th>Reviews</th>
              <th>% recommended</th>
              <th>Avg sentiment</th>
              <th>% negative</th>
            </tr>
          </thead>
          <tbody>
            {groups.map((r) => (
              <tr key={r.group}>
                <td>
                  {r.group}
                  {r.low_sample && <span className="badge">low sample</span>}
                </td>
                <td>{r.reviews}</td>
                <td>{r.pct_recommended.toFixed(1)}%</td>
                <td>{sent(r.avg_sentiment)}</td>
                <td>{r.pct_negative.toFixed(1)}%</td>
              </tr>
            ))}
          </tbody>
        </table>
      ) : (
        <div className="chart-wrap">
          <Panel
            title="% of reviews recommending the game"
            groups={groups}
            value={(r) => r.pct_recommended}
            domain={[0, 100]}
            ticks={[0, 25, 50, 75, 100]}
            format={pct}
            height={150}
            showX={false}
            active={active}
            setActive={setActive}
          />
          <Panel
            title="Average review sentiment (−1 to +1)"
            groups={groups}
            value={(r) => r.avg_sentiment}
            domain={[-1, 1]}
            ticks={[-1, -0.5, 0, 0.5, 1]}
            format={sent}
            height={200}
            showX
            active={active}
            setActive={setActive}
          />
          {g && (
            <div className="tooltip" role="status" style={tooltipPos(active, groups.length)}>
              <strong>{g.group}</strong>
              <span>{g.reviews.toLocaleString()} reviews</span>
              <span>{g.pct_recommended.toFixed(1)}% recommended</span>
              <span>sentiment {sent(g.avg_sentiment)}</span>
              <span>{g.pct_negative.toFixed(1)}% negative</span>
              {g.low_sample && <em>Low sample: treat with caution</em>}
            </div>
          )}
        </div>
      )}
    </div>
  );
}
