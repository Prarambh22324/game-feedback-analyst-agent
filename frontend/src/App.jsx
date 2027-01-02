import { useCallback, useEffect, useState } from "react";
import { api } from "./api/client.js";
import ChatPanel from "./components/ChatPanel.jsx";
import FixFirstPanel from "./components/FixFirstPanel.jsx";
import ReportPanel from "./components/ReportPanel.jsx";
import ReviewDrawer from "./components/ReviewDrawer.jsx";
import SpikeAlerts from "./components/SpikeAlerts.jsx";
import SentimentByPatchChart from "./components/SentimentByPatchChart.jsx";

export default function App() {
  const [games, setGames] = useState([]);
  const [slug, setSlug] = useState("");
  const [health, setHealth] = useState(null);
  const [reviewId, setReviewId] = useState(null);
  const [loadError, setLoadError] = useState(null);
  const [demo, setDemo] = useState(null);
  const refreshDemo = useCallback(() => {
    api.demo().then(setDemo).catch(() => setDemo(null));
  }, []);

  useEffect(() => {
    api
      .games()
      .then((gs) => {
        setGames(gs);
        setSlug((s) => s || gs[0]?.slug || "");
      })
      .catch((e) => setLoadError(e.message));
    api.health().then(setHealth).catch(() => setHealth({ status: "down" }));
    refreshDemo();
  }, [refreshDemo]);

  const game = games.find((g) => g.slug === slug);
  const closeDrawer = useCallback(() => setReviewId(null), []);

  return (
    <div className="app">
      <header className="topbar">
        <h1>Game Feedback Analyst</h1>
        <label className="game-select">
          <span className="visually-hidden">Game</span>
          <select value={slug} onChange={(e) => setSlug(e.target.value)}>
            {games.map((g) => (
              <option key={g.slug} value={g.slug}>
                {g.name}
              </option>
            ))}
          </select>
        </label>
        {game && (
          <span className="muted small">
            {game.reviews.toLocaleString()} English Steam reviews · {game.patches.length} patches
          </span>
        )}
        <span className={`health ${health?.status === "ok" ? "ok" : "bad"}`}>
          {health == null
            ? "checking…"
            : health.status === "ok"
              ? `● ${health.model}`
              : `● ${health.status}: db ${health.db ?? "?"}, llm ${health.llm ?? "?"}`}
        </span>
      </header>
      {loadError && <p className="msg-error banner">Backend unreachable: {loadError}</p>}
      <main className="layout">
        {/* key: a new game starts a fresh conversation, so context never leaks across games */}
        <ChatPanel
          key={slug}
          game={slug}
          gameName={game?.name}
          onCite={setReviewId}
          examples={(demo?.examples || []).filter((e) => e.game === slug)}
          demo={demo}
          onAnswered={refreshDemo}
        />
        <aside className="dashboard">
          <SpikeAlerts key={`spikes-${slug}`} game={game} onCite={setReviewId} />
          <FixFirstPanel key={slug} game={game} onCite={setReviewId} />
          <SentimentByPatchChart game={slug} />
          <ReportPanel game={game} />
        </aside>
      </main>
      {reviewId != null && <ReviewDrawer reviewId={reviewId} onClose={closeDrawer} />}
    </div>
  );
}
