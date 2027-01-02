import { useEffect, useState } from "react";
import { api } from "../api/client.js";

// Spike alerts for one patch against the one before it. Status colours are reserved for
// state (spike = critical, watch = warning) and always come with an icon and a text label,
// never colour alone. Text stays in the text inks.

const LEVEL = {
  spike: { icon: "▲", label: "Spike", cls: "critical" },
  watch: { icon: "◔", label: "Watch", cls: "warning" },
  drop: { icon: "▼", label: "Alert", cls: "critical" },
};

function Badge({ level }) {
  const l = LEVEL[level];
  return (
    <span className={`status-badge ${l.cls}`}>
      <span className="status-dot" aria-hidden="true">
        {l.icon}
      </span>
      {l.label}
    </span>
  );
}

function pct(v) {
  return `${v}%`;
}

export default function SpikeAlerts({ game, onCite }) {
  const [patch, setPatch] = useState("latest");
  const [data, setData] = useState(null);
  const [history, setHistory] = useState(null);
  const [error, setError] = useState(null);

  useEffect(() => {
    if (!game) return undefined;
    let live = true;
    setData(null);
    setError(null);
    api
      .spikes(game.slug, patch)
      .then((d) => live && setData(d))
      .catch((e) => live && setError(e.message));
    return () => {
      live = false;
    };
  }, [game, patch]);

  useEffect(() => {
    if (!game) return undefined;
    let live = true;
    api
      .spikeHistory(game.slug)
      .then((h) => live && setHistory(h))
      .catch(() => live && setHistory([]));
    return () => {
      live = false;
    };
  }, [game]);

  const t = data?.thresholds;

  return (
    <section className="spikes" aria-labelledby="spikes-title">
      <div className="card-head">
        <h3 id="spikes-title">Spike alerts</h3>
        {game && (
          <label>
            <span className="visually-hidden">Patch</span>
            <select value={patch} onChange={(e) => setPatch(e.target.value)}>
              <option value="latest">Latest patch</option>
              {[...game.patches].reverse().map((p) => (
                <option key={p.version} value={p.version}>
                  {p.version}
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
          {data.status === "first_patch" ? (
            <p className="muted small">{data.notes[0]}</p>
          ) : (
            <p className="muted small">
              {data.patch} vs {data.previous_patch} · {data.reviews_before.toLocaleString()} →{" "}
              {data.reviews_after.toLocaleString()} reviews · {data.topics_checked} topics checked
            </p>
          )}
          {data.status === "collecting" && (
            <div className="collecting">
              <span className="muted small">
                Collecting data: {Math.min(data.reviews_after, t.min_sample)} of {t.min_sample} reviews needed
              </span>
              <progress max={t.min_sample} value={Math.min(data.reviews_after, t.min_sample)} />
            </div>
          )}
          {data.reception?.alert && (
            <p className="reception-alert">
              <Badge level="drop" /> % recommended fell from {pct(data.reception.before_pct_recommended)} to{" "}
              {pct(data.reception.after_pct_recommended)} (significant)
            </p>
          )}
          {data.status !== "first_patch" && data.alerts.length === 0 && (
            <p className="small">No spikes or rising topics against {data.previous_patch}.</p>
          )}
          {data.alerts.length > 0 && (
            <ul className="spike-list">
              {data.alerts.map((a) => (
                <li key={a.cluster_id} className="spike-row">
                  <div className="spike-line">
                    <Badge level={a.level} />
                    <span className="spike-name">{a.label}</span>
                  </div>
                  <div className="spike-meta muted">
                    share of reviews {pct(a.before_rate_pct)} → {pct(a.after_rate_pct)} (+{a.change_pp} pp, ×
                    {a.rate_ratio}) · {a.before_count} → {a.after_count} reviews
                    {a.p_value != null ? ` · adjusted p ${a.p_value}` : ""}
                  </div>
                  {a.missing.length > 0 && <div className="spike-meta muted">Not yet: {a.missing.join("; ")}</div>}
                  {a.example_ids.length > 0 && (
                    <div className="ff-examples">
                      <span className="muted">Examples</span>
                      {a.example_ids.map((id) => (
                        <button key={id} type="button" className="cite-chip" onClick={() => onCite(id)}>
                          #{id}
                        </button>
                      ))}
                    </div>
                  )}
                </li>
              ))}
            </ul>
          )}
          {data.alerts.some((a) => a.level === "spike") && (
            <p className="muted small">
              A spike means players talk about this topic much more than before. Read the examples: it can be a bug, or
              an event outside the game.
            </p>
          )}
          {data.notes
            .filter((n) => data.status !== "first_patch" && !n.startsWith("Collecting"))
            .map((n) => (
              <p key={n} className="muted small">
                {n}
              </p>
            ))}
          {t && (
            <p className="muted small">
              Spike = share at least ×{t.min_ratio} and +{t.min_pp} pp, at least {t.min_count} reviews, significant after
              correction for testing every topic, and {t.min_sample}+ reviews in both patches.
            </p>
          )}
        </>
      )}
      {history && history.length > 0 && (
        <details className="ff-table">
          <summary>Past patches</summary>
          <table className="data-table">
            <thead>
              <tr>
                <th>Patch</th>
                <th>Reviews</th>
                <th>Spikes</th>
                <th>Watches</th>
                <th>Top spike</th>
              </tr>
            </thead>
            <tbody>
              {history.map((h) => (
                <tr key={h.patch}>
                  <td>{h.patch}</td>
                  <td>{h.status === "first_patch" ? "–" : h.reviews}</td>
                  <td>{h.status === "first_patch" ? "–" : h.spikes}</td>
                  <td>{h.status === "first_patch" ? "–" : h.watches}</td>
                  <td>{h.top_spike ?? (h.reception_alert ? "% recommended fell" : "–")}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </details>
      )}
    </section>
  );
}
