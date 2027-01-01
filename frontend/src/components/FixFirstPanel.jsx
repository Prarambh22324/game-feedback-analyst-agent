import { useEffect, useState } from "react";
import { api } from "../api/client.js";

// Fix-first ranking for one patch. Each topic's score is a stacked bar of three parts
// (reach, severity, trend) that sum to the score, so the breakdown is readable at a glance.
// Colours follow the part, never the rank; the legend, the numbers in the tooltip and the
// table view carry the same information, so nothing depends on colour alone.

const PARTS = [
  { key: "reach", label: "Reach", max: 50, color: "var(--series-1)", help: "share of all reviews, vs the largest topic" },
  { key: "severity", label: "Severity", max: 30, color: "var(--series-2)", help: "thumbs-down rate in the topic" },
  { key: "trend", label: "Trend", max: 20, color: "var(--series-3)", help: "significant rise since the previous patch" },
];
const SHOW = 6;

function topicName(t) {
  return t.top_terms?.length ? t.top_terms.slice(0, 3).join(" / ") : t.label;
}

function ScoreBar({ topic }) {
  const c = topic.components;
  return (
    <div className="ff-bar" aria-hidden="true">
      {PARTS.map((p) =>
        c[p.key] > 0 ? (
          <span key={p.key} className="ff-seg" style={{ width: `${c[p.key]}%`, background: p.color }} />
        ) : null,
      )}
    </div>
  );
}

function change(t) {
  if (t.change_pp == null) return "no previous patch";
  const sign = t.change_pp > 0 ? "+" : "";
  return `${sign}${t.change_pp} pp vs previous${t.significant ? " (significant)" : " (not significant)"}`;
}

export default function FixFirstPanel({ game, onCite }) {
  const [patch, setPatch] = useState("latest");
  const [data, setData] = useState(null);
  const [error, setError] = useState(null);
  const [hover, setHover] = useState(null);

  useEffect(() => {
    if (!game) return undefined;
    let live = true;
    setData(null);
    setError(null);
    api
      .fixFirst(game.slug, patch)
      .then((d) => live && setData(d))
      .catch((e) => live && setError(e.message));
    return () => {
      live = false;
    };
  }, [game, patch]);

  const ranked = data ? data.topics.filter((t) => t.rank != null).slice(0, SHOW) : [];
  const noisy = ranked.slice(0, 3).some((t) => t.top3_probability != null && t.top3_probability < 0.5);

  return (
    <section className="fix-first" aria-labelledby="ff-title">
      <div className="card-head">
        <h3 id="ff-title">What to fix first</h3>
        {game && (
          <label>
            <span className="visually-hidden">Patch</span>
            <select value={patch} onChange={(e) => setPatch(e.target.value)}>
              <option value="latest">Latest patch</option>
              {[...game.patches].reverse().map((p) => (
                <option key={p.version} value={p.version}>
                  {p.version} ({p.reviews})
                </option>
              ))}
            </select>
          </label>
        )}
      </div>
      {error && <p className="msg-error">{error}</p>}
      {!data && !error && <p className="muted small">Loading…</p>}
      {data && (
        <>
          <p className="muted small">
            {data.patch} · {data.total_reviews.toLocaleString()} reviews, {data.total_complaints.toLocaleString()}{" "}
            complaints
            {data.previous_patch ? ` · trend vs ${data.previous_patch}` : ""}
          </p>
          <ul className="ff-legend" aria-label="Score parts">
            {PARTS.map((p) => (
              <li key={p.key} title={p.help}>
                <span className="swatch" style={{ background: p.color }} />
                {p.label} <span className="muted">(up to {p.max})</span>
              </li>
            ))}
          </ul>
          {ranked.length === 0 ? (
            <p className="muted small">Not enough complaints in this patch to rank topics.</p>
          ) : (
            <ol className="ff-list">
              {ranked.map((t) => (
                <li
                  key={t.cluster_id}
                  className="ff-row"
                  onMouseEnter={() => setHover(t.cluster_id)}
                  onMouseLeave={() => setHover(null)}
                >
                  <div className="ff-line">
                    <span className="ff-rank">{t.rank}</span>
                    <span className="ff-name" title={t.label}>
                      {topicName(t)}
                    </span>
                    <span className="ff-score">{t.score}</span>
                  </div>
                  <ScoreBar topic={t} />
                  <div className="ff-meta muted">
                    {t.reviews_in_slice} reviews ({t.share_of_all_reviews_pct}%) · {t.thumbs_down_pct}% thumbs down ·{" "}
                    {change(t)}
                  </div>
                  {hover === t.cluster_id && (
                    <div className="ff-tip" role="tooltip">
                      {PARTS.map((p) => (
                        <div key={p.key}>
                          <span className="swatch" style={{ background: p.color }} />
                          {p.label}: {t.components[p.key]} of {p.max}
                        </div>
                      ))}
                      <div>In the top 3 in {Math.round(100 * (t.top3_probability ?? 0))}% of resamples</div>
                    </div>
                  )}
                  {t.example_ids.length > 0 && (
                    <div className="ff-examples">
                      <span className="muted">Examples</span>
                      {t.example_ids.map((id) => (
                        <button key={id} type="button" className="cite-chip" onClick={() => onCite(id)}>
                          #{id}
                        </button>
                      ))}
                    </div>
                  )}
                </li>
              ))}
            </ol>
          )}
          {noisy && (
            <p className="muted small">
              The top 3 is close: at least one of them makes the top 3 in under half of the resamples of this
              patch's reviews, so treat their order as rough.
            </p>
          )}
          {data.notes.map((n) => (
            <p key={n} className="muted small">
              {n}
            </p>
          ))}
          <details className="ff-table">
            <summary>Show as table</summary>
            <table className="data-table">
              <thead>
                <tr>
                  <th>#</th>
                  <th>Topic</th>
                  <th>Score</th>
                  <th>Reach</th>
                  <th>Severity</th>
                  <th>Trend</th>
                  <th>Reviews</th>
                  <th>Thumbs down</th>
                  <th>P(top 3)</th>
                </tr>
              </thead>
              <tbody>
                {data.topics.map((t) => (
                  <tr key={t.cluster_id}>
                    <td>{t.rank ?? "–"}</td>
                    <td>{topicName(t)}</td>
                    <td>{t.score ?? "–"}</td>
                    <td>{t.components?.reach ?? "–"}</td>
                    <td>{t.components?.severity ?? "–"}</td>
                    <td>{t.components?.trend ?? "–"}</td>
                    <td>{t.reviews_in_slice}</td>
                    <td>{t.thumbs_down_pct}%</td>
                    <td>{t.top3_probability ?? (t.excluded_reason ? "too few" : "–")}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </details>
          <p className="muted small">
            Score = {PARTS.map((p) => `${p.label.toLowerCase()} (${p.help})`).join(" + ")}. The weights are a product
            choice, not a fitted model.
          </p>
        </>
      )}
    </section>
  );
}
