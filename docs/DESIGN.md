# Design: Game Feedback Analyst Agent

Status: **proposed, awaiting approval**. Game names are still to be chosen.

## 1. Folder structure

```
game-feedback-agent/
├─ docker-compose.yml          # postgres(pgvector) + backend + frontend; Ollama runs on the host
├─ .env.example                # LLM_PROVIDER, LLM_MODEL, EMBED_MODEL, keys, limits (no real secrets)
├─ README.md
├─ .github/workflows/tests.yml
├─ data/
│  ├─ games.yaml               # name ↔ Steam appid
│  ├─ patches.yaml             # hand-verified: game, version, release date, source URL
│  ├─ raw/                     # raw Steam JSON pages (gitignored)
│  └─ eval/
│     ├─ test_queries.jsonl    # 50 queries + expected tools
│     ├─ search_labels.jsonl   # 20 queries + relevant review IDs
│     └─ sentiment_labels.csv  # 200 hand-labelled reviews
├─ backend/
│  ├─ Dockerfile  pyproject.toml  alembic.ini
│  ├─ app/
│  │  ├─ main.py               # FastAPI app, lifespan, CORS
│  │  ├─ config.py             # pydantic-settings, reads .env
│  │  ├─ db/                   # async SQLAlchemy models, session, alembic migrations
│  │  ├─ models/               # providers.py (Ollama/Gemini factory), embeddings.py, sentiment.py, nli.py
│  │  ├─ ingestion/            # steam_client.py, clean.py, patches.py, pipeline.py, sync.py
│  │  ├─ tools/                # search, sentiment, clustering, patch_compare, report + Pydantic schemas
│  │  ├─ agent/                # prompts.py, loop.py, guardrails.py, citations.py, verifier.py
│  │  ├─ insights/             # fix_first.py, spikes.py (SQL + scoring)
│  │  ├─ api/                  # routes: chat (SSE), reviews, stats, insights, reports, demo, admin
│  │  ├─ demo/                 # cache.py, ratelimit.py, budget.py
│  │  └─ observability/        # runlog.py → agent_runs / tool_calls tables
│  ├─ scripts/                 # probe_tool_selection.py, ingest.py, sync.py
│  ├─ eval/                    # tool_selection, citations, search_compare, sentiment_check, results/
│  └─ tests/                   # one file per tool, mocked LLM, prompt-injection case
└─ frontend/                   # Vite + React (JS)
   └─ src/ api/sse.js, components/{ChatPanel, ToolTrace, CitationChip, ReviewDrawer,
           SentimentByPatchChart, FixFirstTable, SpikeAlerts, ReportButton, ExampleQuestions}.jsx
```

## 2. Database schema (PostgreSQL 16 + pgvector)

```sql
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE games (
  id SERIAL PRIMARY KEY, steam_appid INT UNIQUE NOT NULL,
  name TEXT NOT NULL, slug TEXT UNIQUE NOT NULL
);

CREATE TABLE patches (
  id SERIAL PRIMARY KEY, game_id INT REFERENCES games,
  version TEXT NOT NULL, released_at TIMESTAMPTZ NOT NULL, source_url TEXT,
  UNIQUE (game_id, version)
);

CREATE TABLE reviews (
  review_id        BIGINT PRIMARY KEY,          -- Steam recommendationid
  game_id          INT NOT NULL REFERENCES games,
  text             TEXT NOT NULL,
  text_hash        CHAR(64) NOT NULL,           -- normalized-text hash: dedupe + edit detection
  voted_up         BOOLEAN NOT NULL,
  playtime_at_review_min INT,
  created_at       TIMESTAMPTZ NOT NULL,
  updated_at       TIMESTAMPTZ NOT NULL,        -- Steam timestamp_updated
  patch_id         INT REFERENCES patches,      -- derived from date, recomputable
  votes_helpful    INT,
  sentiment_label  TEXT CHECK (sentiment_label IN ('negative','neutral','positive')),
  sentiment_score  REAL,                        -- P(pos) − P(neg), in [-1, 1]
  sentiment_model  TEXT,
  embedding        VECTOR(384),
  embedding_model  TEXT,
  tsv              TSVECTOR GENERATED ALWAYS AS (to_tsvector('english', text)) STORED,
  processed_at     TIMESTAMPTZ                  -- NULL = sentiment/embedding pending
);
CREATE INDEX ON reviews USING hnsw (embedding vector_cosine_ops);
CREATE INDEX ON reviews USING gin (tsv);
CREATE INDEX ON reviews (game_id, created_at);
CREATE INDEX ON reviews (game_id, patch_id);

-- complaint clustering: one fitted model per game; members counted per patch in SQL
CREATE TABLE cluster_runs (id SERIAL PRIMARY KEY, game_id INT, params JSONB, created_at TIMESTAMPTZ);
CREATE TABLE clusters (id SERIAL PRIMARY KEY, run_id INT REFERENCES cluster_runs,
  label TEXT, top_terms TEXT[], size INT);
CREATE TABLE cluster_members (cluster_id INT REFERENCES clusters, review_id BIGINT REFERENCES reviews,
  distance REAL, PRIMARY KEY (cluster_id, review_id));

-- observability + eval
CREATE TABLE agent_runs (
  id UUID PRIMARY KEY, created_at TIMESTAMPTZ, source TEXT,   -- api | eval | demo
  question TEXT, provider TEXT, model TEXT, verifier_on BOOLEAN,
  steps INT, prompt_tokens INT, completion_tokens INT, latency_ms INT,
  answer TEXT, citations JSONB, error TEXT
);
CREATE TABLE tool_calls (
  id BIGSERIAL PRIMARY KEY, run_id UUID REFERENCES agent_runs, step INT,
  tool TEXT, args JSONB, result_summary JSONB, latency_ms INT, error TEXT
);

CREATE TABLE reports (id UUID PRIMARY KEY, run_id UUID, game_id INT,
  patch_from INT, patch_to INT, file_path TEXT, created_at TIMESTAMPTZ);
CREATE TABLE sync_state (game_id INT PRIMARY KEY, last_synced_at TIMESTAMPTZ,
  last_new INT, last_edited INT);
CREATE TABLE answer_cache (question_hash CHAR(64), model TEXT, response JSONB,
  created_at TIMESTAMPTZ, PRIMARY KEY (question_hash, model));
CREATE TABLE llm_spend (day DATE, provider TEXT, tokens_in BIGINT, tokens_out BIGINT,
  est_cost_usd NUMERIC(10,4), PRIMARY KEY (day, provider));
```

Notes:
- **Re-runnable ingestion:** reviews are upserted on `review_id`. A changed `text_hash` resets `processed_at` to NULL, so only new or edited reviews are re-embedded. The scheduled sync reuses this same path.
- **Patch assignment** is a single SQL `UPDATE`: each review gets the latest patch released on or before its date. Correcting `patches.yaml` reassigns everything without fetching again.
- **Clusters are fitted once per game** on negative reviews. Volume, growth and spikes are `GROUP BY patch_id` queries over `cluster_members`, so counting stays in SQL and out of the LLM.

## 3. API design

| Method | Path | Purpose |
|---|---|---|
| POST | `/api/chat` | `{question, game?, verifier?}` → SSE stream |
| GET | `/api/runs/{id}` | Full trace of a past run |
| GET | `/api/reviews/{id}` | One review (citation click) |
| GET | `/api/games` | Games with their patch lists |
| GET | `/api/stats/sentiment-by-patch?game=` | Chart data, computed in SQL |
| GET | `/api/insights/fix-first?game=&patch=` | Ranked clusters with score breakdown |
| GET | `/api/insights/spikes?game=&patch=` | Spike alerts against the previous patch |
| POST | `/api/reports` | Builds a PDF → `{report_id}` |
| GET | `/api/reports/{id}/download` | PDF download |
| GET | `/api/demo/examples` | Preloaded questions with cached answers |
| POST | `/api/admin/sync` | Manual sync trigger (token required) |
| GET | `/health` | DB and LLM reachability |

SSE events: `run_started`, `tool_call_start {tool,args}`, `tool_call_end {tool,summary,latency_ms,error?}`, `token {text}`, `verify_start {citations}`, `final {answer,citations,usage}`, `error`, `done`.

`EventSource` only supports GET, so the frontend reads the POST stream with `fetch` and a `ReadableStream`.

## 4. Key decisions

- **Agent loop:** a small custom loop on `ChatOllama(...).bind_tools()` instead of `AgentExecutor`, for direct control over the step cap (6), timeouts (60s per tool, 120s per LLM call), retries (tenacity with backoff, transient errors only) and SSE events. A failed tool returns its error to the model as a `ToolMessage` so it can recover.
- **Citations:** answers cite inline as `[#123456]`. Any ID that no tool returned in this run is removed automatically. The verifier (feature 3) then checks that each remaining citation supports its sentence, and the figures check (6f) compares the answer's rankings and numbers with the tool output. The plan was a small CPU NLI cross-encoder; it was built as an LLM judge instead (see section 6a for why).
- **Prompt injection:** review text reaches the LLM only inside `<review id=…>` blocks, with tag-like strings escaped. The system prompt says that content is data. Tool arguments come only from the model's own calls, and every tool is read-only. The tests include an injection case.
- **15-review cap** is enforced inside each tool, not in the prompt. Each review is cut to about 600 characters.
- **Search:** pgvector cosine search, Postgres full-text search, and a hybrid that merges them with Reciprocal Rank Fusion. The best one is chosen by precision@5 on 20 labelled queries: semantic won (0.90, against 0.70 for hybrid and 0.30 for keyword), so it is the default. See [RESULTS.md](RESULTS.md).
- **Sentiment:** `cardiffnlp/twitter-roberta-base-sentiment-latest` (3-class, about 125M parameters, CPU). It is checked against 200 hand labels, with Steam's thumbs-up/down scored on the same labels as a baseline.
- **Language filter:** request `language=english` from Steam, then re-check each review with `lingua`, because Steam's language tag is chosen by the user and often wrong.
- **Deduplication:** exact duplicates via a hash of the normalized text. Near-empty means fewer than 4 words or 20 characters.
- **VRAM:** qwen3:8b at Q4 (about 5.2 GB) plus a 16k-token KV cache (about 2.3 GB) is roughly 7.5 of 8 GB. Ollama's flash attention and `q8_0` KV cache save about 1.1 GB. Embeddings and sentiment run on CPU. The citation verifier reuses the loaded chat model, so it needs no extra memory.
- **Provider switch:** `LLM_PROVIDER=ollama|gemini` in `.env`, read by one factory. Keys stay in the backend.

## 5. Tools as built

All five tools live in `backend/app/tools/`. Each has a Pydantic input schema (what the model sees) and returns a `ToolResult`. Review text is the only evidence a tool can cite. `registry.run_tool` validates arguments, applies a 60 s timeout and the 15-review cap, and turns every failure into an error message for the model.

| Tool | What it does | Computed by |
|---|---|---|
| `search_reviews` | semantic, keyword or hybrid search (RRF, k=60) with game, patch, date, sentiment and recommended filters | pgvector (iterative HNSW scan), Postgres full-text search |
| `analyze_sentiment` | counts, % recommended, average sentiment and label shares by patch, month, game or overall, plus the most-helpful negative and positive examples | SQL |
| `cluster_complaints` | complaint topics in a slice, with share, % recommended and a fix-first score breakdown; ordered by volume, or by fix priority (`order="fix_priority"`) | SQL over a per-game k-means fit |
| `compare_patches` | before vs after: metric deltas with two-proportion z-tests, and topic shifts as a share of all reviews with Benjamini–Hochberg adjustment | SQL and arithmetic |
| `generate_report` | PDF built from the outputs of `compare_patches` and `analyze_sentiment`, plus an optional agent summary | reportlab |

Decisions made while building:
- **Complaint = negative sentiment OR thumbs-down.** 853 of Cyberpunk's 1,390 negative-sentiment reviews still recommend the game ("great, but buggy"). Each topic reports `pct_recommended`, so topics that are mostly emotional praise (80–97% recommended, e.g. a sad ending) can be told apart from real problems.
- **k = round(n/100), clamped to 8..20, not chosen by silhouette.** Cosine silhouette was 0.00–0.03 for every k from 6 to 20, so the embeddings have no well-separated groups and silhouette cannot choose k. The size rule gives topics specific enough to act on (for example Fallout 76's storage limit, server disconnects, subscription pricing). The silhouette is still stored in `cluster_runs.params`.
- **c-TF-IDF counts each term once per review.** One review repeating a word 300 times was otherwise naming its cluster.
- **Topic shifts are rates, not counts.** Review volume varies up to about 6× between patches.
- **Multiple comparisons are corrected.** Testing 15–20 topics at p<0.05 would flag about one topic per comparison by chance.
- **Safety.** Every tool except the report runs in a `READ ONLY` transaction with a 15 s statement timeout. The report writes only its PDF and one `reports` row. Review text is HTML-escaped inside `<review>` blocks for the LLM and XML-escaped for the PDF. Internal exceptions reach the model only as their class name.

## 6. Agent as built

`backend/app/agent/loop.py` is a custom loop on `bind_tools`, with `make_chat_model` in `app/models/providers.py` choosing Ollama or Gemini from `.env`. It emits the SSE event types from section 3 as Python dicts. The API will only serialize them.

- **Steps:** at most 6 LLM calls. The 6th is made *without* tools, together with a note to answer from what it has, so every run ends with an answer.
- **Timeouts and retries:**
  - Each LLM call gets 120 s, enforced in a separate task, so it can't fire while the API is writing to a socket.
  - Connection errors, 429s and 5xx responses are retried up to 3 times with exponential backoff (tenacity). There is no retry once tokens have streamed, and no retry after the loop's own timeout.
  - Tools keep the 60 s timeout from `run_tool`.
- **Tool errors** go back to the model as text. Live example: qwen3 passed a `patch_before` newer than `patch_after`, got the error, removed the argument and answered correctly. An identical repeated call returns the cached result instead of running again.
- **Context budget:** 16,000 − 2,000 reserved for output − about 1,200 for tool schemas. When the conversation would go over, the oldest tool results lose their review text but keep their data and review IDs, which stay citable.
- **Citations:** `[#id]` and `[#a, #b]` forms. An ID survives only if a tool returned it in this run. The final event also lists `uncited_sentences`: a heuristic flag for sentences about what players say that have no citation and no tool statistic. The feature-3 verifier checks whether each remaining citation really supports its sentence.
- **Boundaries:** the prompt tells the model to state only what the data supports and not to reveal its instructions. In a live test, before this rule was added, a user request made qwen3 assert "Cyberpunk 2077 has zero bugs". After the rule, it refused. Any citation to a review no tool returned is removed either way.
- **Logging:** every run writes `agent_runs` (model, steps, tokens, latency, answer, citations, error) and `tool_calls` (arguments, result summary without review text, latency, error).

Changes made to the tools during this stage:
- `compare_patches` now *rejects* a `patch_before` that is newer than `patch_after`. It used to swap them silently, and qwen3 then read the comparison backwards.
- "previous" now means the patch just before `patch_after`.

## 6a. Citation verifier as built (feature 3)

- **Where it runs:** after the structural check, before the final event. The UI gets `verify_start`, shows "Checking each citation against its review…", then receives the checked answer. `final.citations.verification` holds `checked`, `supported`, `removed` (review ID and sentence), `unsupported_claims`, `unverified`, `error` and `latency_ms`. It is stored with the run in `agent_runs.citations`.
- **Claims:** the sentence around each citation. A citation standing alone (after the full stop, or on its own line under a heading) is judged against the sentence or line before it.
- **Judge:** the same chat model, temperature 0, batches of 8 pairs, one `N: yes|no` line per pair, 60 s timeout per batch. It sees the user's question, the sentence, and the review text the agent saw (600 characters, HTML-escaped, marked untrusted) with its game, patch and date.
- **Policy:** a "no" removes that citation from that sentence only, because the same review can support another sentence. A sentence left with no citation is kept and listed as unverified, not deleted. If the judge fails, everything is kept and marked "not verified": the verifier can never cost the user the answer.
- **Why an LLM judge instead of the planned NLI model:** the claims are summaries ("players report X and Y"), and the reviews are long, informal and often sarcastic, which is far from the sentence pairs NLI models are trained on. The judge also has to check patch and game, and quoted words. The chat model is already loaded, so it adds no new model or memory, and it measured 1.5 s per answer. The cost is that the model checks its own output. The NLI option was not measured, so this is a judgement, not a comparison.
- **Measured** (docs/RESULTS.md, section 5): citation accuracy from 86.0% to 95.3% on the frozen test sheet. It catches 27 of 37 bad citations, and removes 23 of 227 good ones.
- **Switch:** `VERIFY_CITATIONS=true|false`.

## 6b. Fix-first ranking as built (feature 1)

`backend/app/insights/fix_first.py` scores each complaint topic in one patch. The agent's `cluster_complaints`, the `/api/insights/fix-first` endpoint and the dashboard panel all call the same function, so they always agree.

- **Score (0–100) = reach + severity + trend**, reported in points so the breakdown always adds up:
  - **Reach, up to 50:** the topic's share of *all* reviews in the patch, relative to the largest topic. How many players run into it.
  - **Severity, up to 30:** the topic's thumbs-down rate in the patch, shrunk toward its all-time rate with a prior worth 10 reviews, so 5 angry reviews can't claim 100%. Thumbs, not the sentiment model, because thumbs were the more accurate negative signal in the evaluation (97% vs 89% on polar reviews).
  - **Trend, up to 20:** the rise in the topic's share since the previous patch, relative to the largest rise, counted *only* when the Benjamini–Hochberg-adjusted test is significant. Noise can't add urgency.
- **Floor:** a topic needs at least 5 reviews in the patch to be ranked. Smaller topics are still listed, with the reason.
- **Noise check:** a parametric bootstrap (1,000 resamples of the patch's reviews, seeded) gives each topic a `top3_probability`. The agent is told to say when the top 3 is within noise, and the panel says so too.
- **Why not a sixth tool:** the frozen test question q17 ("what should the team fix first") expects `cluster_complaints`. Adding an `order` option keeps the tool set and the test set unchanged. The system prompt maps "what to fix first" to `order="fix_priority"`.
- **Trend in the tool** only when the slice is exactly one patch with no date narrowing. Otherwise the trend part is 0, and a note says why.
- **The weights are a product judgement, not a fitted model:** there is no ground truth for "what should be fixed first". The evaluation (docs/RESULTS.md, section 6) measures how stable the top of the list is when each weight changes by ±50%, and how it differs from ranking by volume.

## 6c. Spike alerts as built (feature 2)

`backend/app/insights/spikes.py` compares one patch with the one before it.

- **Rule:** a topic is a spike when all of these hold:
  - Sample: both patches have at least 30 reviews (`MIN_SAMPLE`).
  - Count: the topic has at least 10 reviews in the new patch.
  - Size: its share of all reviews at least doubled (a +0.5 smoothed ratio, so a new topic gets a finite ratio) and rose by at least 1 percentage point.
  - Significance: the Benjamini–Hochberg-adjusted two-proportion test, the same one `compare_patches` reports, is below 0.05.
- **Watch:** a topic with the rise but not yet the evidence (at least 5 reviews). It is listed with the gates it still misses and is never raised as an alert. Below the minimum sample, the panel says "Collecting data: 12 of 30 reviews" instead of staying silent.
- **Reception:** a separate alert when % recommended falls by at least 5 points and the drop is significant.
- **Shares, not counts:** review volume swings up to 6× between patches.
- **Replay:** `days=N` counts only the new patch's reviews up to N days after release. The API exposes it, and the evaluation uses it to measure time to alert.
- **Not an agent tool:** `compare_patches` already gives the agent the same test and significance flags. A sixth tool would change the frozen tool-selection test for no new information.
- **Thresholds were fixed before the backtest.** Results are in docs/RESULTS.md, section 7: 3 spikes in 22 comparisons, about one false spike per 50 comparisons, and the Cyberpunk 2.5 crash spike flagged on day 4. Only one of the three spikes was a defect, so every alert shows example reviews.

## 6d. Public demo as built (feature 5)

Everything is behind `DEMO_MODE=true`, so local use is unchanged. Code: `backend/app/demo/` and `scripts/build_demo_cache.py`.

- **Preloaded examples:** `data/demo/examples.json` is the only list of example questions; the chat panel reads it from `GET /api/demo/examples`. `build_demo_cache.py` runs the real agent on each one and stores its event stream (tool calls, verification, final answer) in `answer_cache`. Preloaded answers never expire.
- **Cached answers:** a question is keyed by its normalised text plus the game being viewed. In demo mode, a cached question is replayed with its tool trace and citations, marked "Cached answer · model · date · no model call". It costs no tokens and no live quota. Other live answers are cached for `ANSWER_CACHE_TTL_HOURS` (7 days), so a repeated question doesn't pay twice, and answers don't go stale as new reviews arrive.
- **Rate limits** (in memory, one backend process), in order:
  - per client: `DEMO_LIVE_PER_HOUR` live questions;
  - all clients together: `DEMO_GLOBAL_LIVE_PER_HOUR`;
  - cached replays and report builds: a looser `DEMO_CHEAP_PER_HOUR`.

  A refusal further down gives back the quota already taken. A refusal is a 429 with `Retry-After` and a message pointing to the examples. Clients are a salted hash of their IP, kept only in memory. `X-Forwarded-For` is ignored unless `TRUSTED_PROXY_HOPS` says a proxy adds it, because otherwise a forged header would reset anyone's quota.
- **Spending cap:**
  - `save_run` adds every run's tokens and estimated cost to `llm_spend` (per UTC day and provider), in the same transaction as the run, so errored and cancelled runs count too.
  - Live questions are refused with a 503 once either `DEMO_DAILY_BUDGET_USD` or `DEMO_DAILY_TOKEN_CAP` is reached. The token cap protects against prices left at 0. Cached answers keep working.
  - Prices come from `.env`, because they change by model and over time.
  - The check runs before a run starts, so the cap can be overshot by at most `MAX_CONCURRENT_CHATS` runs.
  - Measured locally: about 7,800 prompt and 360 completion tokens per question, verifier included. That's the basis for sizing the cap.
- **No secrets in the frontend:** the browser talks only to the backend, and the key lives only in the backend's `.env`. Tests check that `/health`, `/api/games`, `/api/demo/examples` and a chat stream never contain the key. They also check that the frontend source has no key names or `VITE_` key variables, and that it has no `.env` of its own.
- **Curated examples:** the examples are picked to show the features and are not a quality measure (docs/RESULTS.md is). Two first choices were replaced after reading their cached answers. "What do players say about multiplayer?" got a generic top-complaints answer, because the agent picked `cluster_complaints` instead of search. "How has sentiment changed across patches?" added uncited claims about what players praised.
- **Not done here:** hosting. It needs an account, a key and the database loaded on the host. The Gemini path of the provider factory has not been run, because there is no key on this machine.

## 6e. Scheduled sync as built (feature 4)

`backend/app/ingestion/sync.py`, run by `python -m scripts.ingest sync`, by the API every `SYNC_INTERVAL_HOURS`, or by `POST /api/admin/sync`.

- **Only new or edited reviews:**
  - Steam's "updated" order lists reviews by last-update time, newest first. The sync reads from the last successful sync minus a 24-hour overlap, and stops there.
  - New and edited reviews both have a recent update time, so one pass finds both without re-reading history. The overlap costs a few hundred re-read reviews and forgives clock skew.
  - The first sync starts from the newest review already held.
- **Same rules as the first load:** the same cleaning and the same hash-based sample, so the same review gets the same decision. Then the upsert:
  - new rows are inserted;
  - changed text resets the embedding and sentiment for reprocessing;
  - a flipped thumb with unchanged text updates the verdict and edit date without reprocessing;
  - unchanged rows are skipped.

  The thumb-flip case was a real gap: the loader used to keep only the vote count for unchanged text.
- **Topics stay stable:**
  - Changed complaint reviews join their nearest existing topic: the normalised mean of its members, which is the direction k-means assigns by.
  - Refitting would renumber and relabel every topic, and fix-first trend and spike alerts would then compare different topics across patches.
  - The sync suggests a refit once it has added over 20% to the fit; the refit itself stays a deliberate `scripts.cluster` run.
- **Afterwards:**
  - Patches are reassigned, because an edit moves a review to the patch of its edit date.
  - Only marked rows are embedded and scored.
  - Cached demo answers that aren't preloaded examples are dropped.
  - The agent's games/patches list is rebuilt.
  - `sync_state` records the time.
  - A raw snapshot of each pass goes to `data/raw/sync/`.
- **Safety:**
  - A Postgres advisory lock stops two syncs from running at once, even across processes (scheduler, admin endpoint, CLI).
  - A game that fails doesn't advance its window, so the next run retries it, and the other games still sync.
  - The patch step is skipped if `patches.yaml` is missing, because an empty list would wipe the table.
  - A page cap (`SYNC_MAX_PAGES`) bounds each run.
  - The scheduler waits one interval before its first run, so restarting the API doesn't hit Steam.
  - Admin endpoints return 404 unless `ADMIN_TOKEN` is set, and compare the token in constant time.
- **Measured against real Steam** (on a clone of the database, so the evaluated snapshot stays fixed):
  - The first sync fetched 661 reviews across the three games. After cleaning and sampling, 53 were new, 3 had edited text and 33 were unchanged overlap. 18 complaints got a topic. It took 63 s, mostly model loading.
  - An immediate second run re-read 320 overlap reviews, found 0 changes and re-processed nothing, in 24 s.

## 6f. Figures check as built

`backend/app/agent/figures.py` runs on every answer, after the citation verifier. It compares the answer with the structured output (`ToolResult.data()`) of the tool calls in the same run, and stores the result as `citations.figures` (`checked` counts and a list of `issues`, each with `kind`, `sentence` and `detail`).

- **Why it exists:** while taking the README screenshot, the agent received a fix-priority ranking A, B, C and wrote B, C, A, with every citation valid. The verifier checks citations, not numbers or order.
- **Why deterministic and not an LLM judge:** the tool output is structured, so the comparison can be exact. It is free, adds no latency, runs with any provider, and gives the same verdict every time. A judge would reuse the 8B model that made the mistake.
- **Order:** the ranking is the one the tool was asked for. For `cluster_complaints` it is the fix-priority score with `order=fix_priority` and the complaint count otherwise. For `compare_patches` it is the size of the rise or fall. Claims come from numbered lists (pairwise order), ordinal words in a sentence that names one topic ("top", "second", "rank 2", absolute), and "lastly" (relative). Topics are matched by label, or by the one topic whose example reviews an item cites. Tied values are equal. A pair is flagged only if every ranking holding both topics disagrees.
- **Superlative:** "highest / most / lowest ... recommended / positive / negative / sentiment" with a game or patch named before it, for `analyze_sentiment` grouped by game or patch. Superlatives about a change ("most significant drop") are skipped.
- **Figure:** every %, pp, p-value, decimal and "N reviews" must match a tool number within its printed precision. Fractions ×100 and differences between the same field of sibling records are accepted. Quoted text, citations, patch names (from the catalog) and numbers in the question are removed first. A number found in a returned review is accepted.
- **Shown only on a mismatch:** a red-bordered note above the evidence note, open by default, with an icon and words. Issues are grouped under the sentence they concern. A clean result shows nothing, because recall is 50% (RESULTS.md section 8), so silence is not verification.
- **Never fails a run:** an exception is logged and the answer goes out without the check.
- **Known gaps:** groups named after the superlative, month groups, change superlatives, paraphrased prose without citations, and real numbers given the wrong meaning ("10.9% of reviews mention bugs" when 10.9 is that topic's % recommended).
- **Evaluation:** `python -m scripts.evaluate figures <labels.csv>` re-runs the check on logged runs (answer, tool data, review texts from the database) and scores it against answer-level labels.

## 7. API as built

Run it with `uv run uvicorn app.main:app --port 8000`. The embedder and chat model load once at startup. These endpoints are live:
- `POST /api/chat`
- `GET /api/games`
- `GET /api/reviews/{id}`
- `GET /api/stats/sentiment-by-patch`
- `GET /api/runs/{id}`
- `POST /api/reports`
- `GET /api/reports/{id}/download`
- `GET /api/insights/fix-first?game=&patch=` (patch defaults to the latest)
- `GET /api/insights/spikes?game=&patch=&days=` and `GET /api/insights/spikes/history?game=`
- `GET /api/demo/examples`
- `POST /api/admin/sync[?game=]` and `GET /api/admin/sync` (only with `ADMIN_TOKEN`)
- `GET /health`

- **SSE:** the agent runs in its own task and feeds a queue. The response sends an SSE comment every 15 s while waiting, so proxies keep the connection open. The response is sent with `Cache-Control: no-cache` and `X-Accel-Buffering: no`.
- **One chat at a time** (`MAX_CONCURRENT_CHATS=1`), because one local GPU serves the model. A second chat waits up to 30 s, then gets `429` with `Retry-After`. The slot is freed when the stream ends, including on disconnect.
- **Client disconnect** cancels the agent, which stops generation, and the run is still recorded with `error = "cancelled (client disconnected)"`. A live test found that Starlette cancels repeatedly, and the second cancellation interrupted the database write. The write now runs in a shielded task, and a regression test repeats the cancellation pattern.
- **Same numbers everywhere:** chart data (`sentiment-by-patch`) and `POST /api/reports` call the same tool functions as the agent.
- **Input limits:**
  - The question must be 3–1000 characters.
  - The optional `game` hint must match a slug pattern. Free text there would be a second, unchecked prompt channel.
  - Report downloads look up the path by ID in the database, and any stored path outside the reports directory is refused.
  - CORS allows only the configured origins, with GET and POST.
- **Privacy:** review responses have no author field, because SteamIDs are never stored. The Steam link points to the game's review page.
- **Dependencies:** routes get their services through a `Services` object. `create_app(services)` lets tests inject a scripted LLM and the seeded test database, so the real routes run with no model present.

## 8. Frontend as built

The frontend is Vite with React 19 in plain JavaScript (`frontend/`). In development, Vite proxies `/api` and `/health` to the backend, so the browser sees one origin and the frontend holds no backend secrets. Run it with `npm run dev` (port 5173); test it with `npm test` (Vitest).

- **Streaming chat:** `fetch` reads the POST stream, because `EventSource` only supports GET. The SSE parser is incremental: tests feed it one stream split at every chunk size, and it skips keep-alive comments and malformed events. A pure reducer (`lib/chatState.js`) folds the events into a message. Text streamed before a tool call is dropped, because it is the model thinking aloud. Unknown event types are ignored, so the backend can add new ones.
- **Stop button:** uses `AbortController`. The backend sees the disconnect, cancels generation and logs the run as cancelled.
- **Safe rendering:** answers are parsed into a small structure (paragraphs, lists, headings, bold, italic, `[#id]`) and rendered as React elements. `dangerouslySetInnerHTML` is never used, because an answer can quote review text. A test renders `<img onerror>` and `<script>` and checks they stay inert text. Review text in the drawer is plain text.
- **Citations:** numbered chips in order of first use, a sources list under each answer, and a drawer with the full review. A collapsible note gives the verifier's result ("4 of 5 citations verified"), the removed citations with their sentences, sentences left unsupported, invalid IDs, and uncited sentences.
- **Tool trace:** each call shows its status, arguments, latency and review count, and expands to the result summary.
- **Chart (dataviz method):**
  - "% recommended" and "average sentiment" are two single-series charts on a shared x-axis, not one chart with two y-axes.
  - Reference palette slot 1, with no legend for a single series.
  - Bars have 4 px rounded data ends anchored at the baseline, over a recessive grid.
  - Only the latest patch is labelled directly.
  - Hover and keyboard tooltips use a hit area wider than each bar.
  - Low-sample patches are hatched and labelled in the tooltip and the table, so color is never the only signal.
  - There is a table view.
- **Dark mode** uses its own color steps. The contrast ratios were computed, not eyeballed. All text pairs are at least 5.7:1, and bars against the surface are 4.1:1 (light) and 5.1:1 (dark). White text on the dark-mode accent failed, so dark mode uses dark text there.
- **Fix-first panel:** the top 6 topics for a chosen patch, each with a stacked bar of its reach, severity and trend points (reference palette slots 1–3, with a legend and a hover tooltip that gives the numbers). Each topic also shows its review count, thumbs-down rate, change since the previous patch (marked significant or not) and example reviews that open the drawer. A note appears when the top 3 is within noise, and there is a table view.
- **Spike alerts panel:** the latest patch by default, or any patch. Spikes and watches carry reserved status colours on an icon, always with a text label ("Spike", "Watch", "Alert"), so colour never carries meaning alone. Each one shows its share before and after, the ratio, counts, adjusted p, the gates a watch still misses, and example reviews. The panel also shows a "collecting data" progress bar below the minimum sample, a note that a spike can be an event outside the game, and a past-patches table.
- **Demo mode:** example questions come from the backend. In demo mode, cached ones are marked "instant", replayed answers carry a "Cached answer" note, and a line under the input shows the live questions left this hour, or says the day's budget is used up. Refusals (429/503) show the backend's message in the chat.
- **Switching games** starts a fresh conversation, so context never carries over between games.
