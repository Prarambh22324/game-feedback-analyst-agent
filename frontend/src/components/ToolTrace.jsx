// Live trace of the agent's tool calls: what it called, with which arguments, how long it
// took, and what came back (numbers only; review text stays in the citations).

const LABELS = {
  search_reviews: "Search reviews",
  analyze_sentiment: "Sentiment stats",
  cluster_complaints: "Complaint topics",
  compare_patches: "Compare patches",
  generate_report: "PDF report",
};

function argText(args) {
  return Object.entries(args || {})
    .map(([k, v]) => `${k}=${typeof v === "string" ? v : JSON.stringify(v)}`)
    .join(", ");
}

function StatusIcon({ status }) {
  if (status === "running") return <span className="spinner" aria-label="running" />;
  if (status === "error")
    return (
      <span className="status-icon error" aria-label="failed">
        ✕
      </span>
    );
  return (
    <span className="status-icon ok" aria-label="done">
      ✓
    </span>
  );
}

export default function ToolTrace({ tools }) {
  if (!tools.length) return null;
  return (
    <ol className="tool-trace" aria-label="Tool calls">
      {tools.map((t) => {
        const n = t.summary?.review_ids?.length;
        return (
          <li key={t.callId} className={`tool ${t.status}`}>
            <details>
              <summary>
                <StatusIcon status={t.status} />
                <span className="tool-name">{LABELS[t.tool] || t.tool}</span>
                <code className="tool-args">{argText(t.args)}</code>
                <span className="tool-meta">
                  {t.status === "running"
                    ? "running…"
                    : [t.latencyMs != null && `${t.latencyMs} ms`, n != null && `${n} reviews`]
                        .filter(Boolean)
                        .join(" · ")}
                </span>
              </summary>
              {t.error && <p className="tool-error">{t.error}</p>}
              {t.summary && (
                <pre className="tool-summary">{JSON.stringify(t.summary, null, 2)}</pre>
              )}
            </details>
          </li>
        );
      })}
    </ol>
  );
}
