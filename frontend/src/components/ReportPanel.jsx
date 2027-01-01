import { useEffect, useState } from "react";
import { api } from "../api/client.js";

// Builds a PDF patch-impact report for the chosen patch (vs the one before) and offers it
// for download. The numbers come from the same SQL tools the agent uses.
export default function ReportPanel({ game }) {
  const patches = game?.patches ?? [];
  const [patch, setPatch] = useState("");
  const [state, setState] = useState({});

  useEffect(() => {
    setPatch(patches.length ? patches[patches.length - 1].version : "");
    setState({});
  }, [game?.slug]); // eslint-disable-line react-hooks/exhaustive-deps

  async function build() {
    setState({ loading: true });
    try {
      const r = await api.createReport({ game: game.slug, patch_after: patch });
      setState({ report: r });
    } catch (e) {
      setState({ error: e.message });
    }
  }

  const choices = patches.slice(1); // the first patch has nothing before it to compare with
  return (
    <div className="report-panel">
      <h3>Patch impact report</h3>
      <div className="row">
        <label>
          Patch
          <select value={patch} onChange={(e) => setPatch(e.target.value)}>
            {choices.map((p) => (
              <option key={p.version} value={p.version}>
                {p.version}
              </option>
            ))}
          </select>
        </label>
        <button type="button" onClick={build} disabled={!patch || state.loading}>
          {state.loading ? "Building…" : "Build PDF"}
        </button>
      </div>
      {state.error && <p className="msg-error">{state.error}</p>}
      {state.report && (
        <p>
          <a href={state.report.download_url} download>
            Download: {state.report.patch_before} → {state.report.patch_after} (
            {state.report.pages} pages)
          </a>
        </p>
      )}
    </div>
  );
}
