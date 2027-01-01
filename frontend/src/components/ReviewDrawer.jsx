import { useEffect, useRef, useState } from "react";
import { api } from "../api/client.js";

// Side panel with the full text of a cited review. Review text is rendered as plain text
// (React escapes it), never as HTML.
export default function ReviewDrawer({ reviewId, onClose }) {
  const [state, setState] = useState({ loading: true });
  const closeRef = useRef(null);

  useEffect(() => {
    let live = true;
    setState({ loading: true });
    api
      .review(reviewId)
      .then((r) => live && setState({ review: r }))
      .catch((e) => live && setState({ error: e.message }));
    closeRef.current?.focus();
    const onKey = (e) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", onKey);
    return () => {
      live = false;
      window.removeEventListener("keydown", onKey);
    };
  }, [reviewId, onClose]);

  const r = state.review;
  return (
    <div className="drawer-backdrop" onClick={onClose}>
      <aside
        className="drawer"
        role="dialog"
        aria-modal="true"
        aria-label={`Review ${reviewId}`}
        onClick={(e) => e.stopPropagation()}
      >
        <header>
          <h3>Review #{reviewId}</h3>
          <button ref={closeRef} type="button" className="icon" onClick={onClose} aria-label="Close">
            ✕
          </button>
        </header>
        {state.loading && <p className="muted">Loading…</p>}
        {state.error && <p className="msg-error">{state.error}</p>}
        {r && (
          <>
            <dl className="review-meta">
              <div>
                <dt>Game</dt>
                <dd>{r.game_name}</dd>
              </div>
              <div>
                <dt>Patch</dt>
                <dd>{r.patch || "before first listed patch"}</dd>
              </div>
              <div>
                <dt>Verdict</dt>
                <dd>{r.recommended ? "👍 Recommended" : "👎 Not recommended"}</dd>
              </div>
              <div>
                <dt>Sentiment</dt>
                <dd>
                  {r.sentiment_label ?? "n/a"}
                  {r.sentiment_score != null && ` (${r.sentiment_score.toFixed(2)})`}
                </dd>
              </div>
              <div>
                <dt>Playtime</dt>
                <dd>{r.playtime_h != null ? `${r.playtime_h} h` : "n/a"}</dd>
              </div>
              <div>
                <dt>Date</dt>
                <dd>{new Date(r.updated_at).toLocaleDateString()}</dd>
              </div>
            </dl>
            <p className="review-text">{r.text}</p>
            <a href={r.steam_url} target="_blank" rel="noopener noreferrer">
              All reviews on Steam ↗
            </a>
          </>
        )}
      </aside>
    </div>
  );
}
