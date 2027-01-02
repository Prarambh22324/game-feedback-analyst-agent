async function getJSON(url, options) {
  const res = await fetch(url, options);
  const body = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(typeof body.detail === "string" ? body.detail : `HTTP ${res.status}`);
  return body;
}

export const api = {
  health: () => getJSON("/health"),
  games: () => getJSON("/api/games"),
  review: (id) => getJSON(`/api/reviews/${encodeURIComponent(id)}`),
  sentimentByPatch: (game) =>
    getJSON(`/api/stats/sentiment-by-patch?game=${encodeURIComponent(game)}`),
  fixFirst: (game, patch = "latest") =>
    getJSON(
      `/api/insights/fix-first?game=${encodeURIComponent(game)}&patch=${encodeURIComponent(patch)}`,
    ),
  spikes: (game, patch = "latest") =>
    getJSON(`/api/insights/spikes?game=${encodeURIComponent(game)}&patch=${encodeURIComponent(patch)}`),
  spikeHistory: (game) => getJSON(`/api/insights/spikes/history?game=${encodeURIComponent(game)}`),
  demo: () => getJSON("/api/demo/examples"),
  createReport: (payload) =>
    getJSON("/api/reports", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
};
