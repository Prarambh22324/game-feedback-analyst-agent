# Game Feedback Analyst Agent

[![CI](https://github.com/Prarambh22324/game-feedback-analyst-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/Prarambh22324/game-feedback-analyst-agent/actions/workflows/ci.yml)

An LLM agent that answers questions about Steam player reviews and tells a game team what to fix first. Every claim in an answer cites the review IDs that support it, and a verifier removes citations that don't.

Ask "What should the Fallout 76 team fix first after the latest patch?" and the agent picks its tools, pulls the numbers from SQL, reads a capped sample of reviews, and streams back a ranked answer with citations, a tool trace and a chart.

It runs fully local on one laptop GPU (qwen3:8b through Ollama, RTX 4060 8 GB). The data is 25,061 English reviews of Fallout 76, No Man's Sky and Cyberpunk 2077.

**Stack:** Python · FastAPI · LangChain tool calling · Pydantic · PostgreSQL + pgvector · React (JavaScript) · Docker Compose · Ollama (or Gemini, by `.env` switch).

![The dashboard answering "Did crash complaints spike after patch 2.5?" for Cyberpunk 2077, beside the spike alert and fix-first panels for the same patch](docs/images/dashboard.png)

*A live answer from qwen3:8b (8 s, 2 steps). Left: the tool call with its arguments, the answer with numbered citations, and the verifier's result (3 of 4 citations verified, 1 removed). Right: the spike alert and the fix-first ranking for patch 2.5, computed independently; they agree with the answer on 1.05% → 2.86%, p = 0.00011. The answer's last sentence overreaches: patch 2.31 already had 43 crash complaints, so the problem was not new. The verifier judges cited sentences only, so this uncited one passed without a note.*

## What it does

- **Agent with 5 read-only tools:**
  - `search_reviews`: semantic, keyword or hybrid search.
  - `analyze_sentiment`: counts by game, patch or date.
  - `cluster_complaints`: complaint topics, by volume or fix priority.
  - `compare_patches`: significance-tested changes between two patches.
  - `generate_report`: PDF or Markdown.
- **Cited answers:** citations look like `[#123456]`. IDs that no tool returned are dropped, and then an LLM judge checks that each remaining citation supports its sentence.
- **Figures check:** a deterministic check compares the answer's rankings, superlatives and numbers with the tool output of the same run, and warns under the answer when they differ.
- **Fix-first ranking:** each complaint topic gets a score from reach (50%), severity (30%, the share of thumbs-down) and trend (20%, significant rises only). It comes with a score breakdown and a bootstrap estimate of how sure the top 3 is.
- **Spike alerts:** after each patch, topics that grew at least 2× are flagged. A minimum sample and a false-discovery-rate control stop small counts from raising alarms.
- **Dashboard:** streaming chat, the tool trace, citation chips that open the full review, verifier notes, charts by patch, fix-first and spike panels, and report downloads.
- **Public demo mode:**
  - cached answers for the example questions;
  - per-visitor and global rate limits;
  - a daily spending and token cap on the hosted model.
- **Scheduled sync:** fetches only new and edited reviews from Steam. New complaints join the existing topics, so topic numbering stays stable across patches.

## Architecture

```mermaid
flowchart LR
    subgraph Browser
        UI["React dashboard<br/>chat · trace · citations · charts"]
    end

    subgraph Backend["FastAPI backend"]
        API["REST + SSE routes<br/>rate limits · demo cache"]
        AG["Agent loop<br/>max 6 steps · timeouts · retries"]
        T["5 tools<br/>counts in SQL · ≤15 reviews per LLM call"]
        V["Citation checker + verifier"]
        INS["Insights<br/>fix-first · spike alerts"]
        SY["Sync runner<br/>new and edited reviews"]
    end

    subgraph Models
        LLM["Chat model<br/>qwen3:8b (Ollama) or Gemini"]
        EMB["bge-small-en-v1.5<br/>embeddings (CPU)"]
        SEN["RoBERTa sentiment<br/>(CPU)"]
    end

    DB[("PostgreSQL + pgvector<br/>reviews · embeddings · topics<br/>patches · runs · cache")]
    STEAM["Steam reviews API"]

    UI -- "POST /api/chat (SSE stream)" --> API
    API --> AG
    AG <--> LLM
    AG --> T
    T --> DB
    T --> EMB
    AG --> V
    V --> LLM
    API --> INS
    INS --> DB
    SY --> STEAM
    SY --> EMB
    SY --> SEN
    SY --> DB
```

- **One question, start to finish:**
  1. The browser posts the question and reads back an event stream.
  2. The agent loop calls the model with the tool list, runs the tools it asks for (at most 6 steps), and feeds the results back.
  3. Tools compute every count in SQL. Review text reaches the model only inside `<review id=…>` blocks, marked as untrusted data, at most 15 reviews per call.
  4. The final answer goes through the citation check and the verifier, and the run is logged.
- **Ingestion:** fetch from Steam → keep English only (re-checked with `lingua`) → remove duplicates and near-empty reviews → take a stratified sample → embed and score sentiment → assign patches → fit k-means complaint topics per game. Author SteamIDs are never stored.

Design details, schema and the reasoning behind each choice: [docs/DESIGN.md](docs/DESIGN.md).

## Results

All numbers are from the first run on frozen test sets. Nothing was tuned on them; a separate dev set was used for prompt work. Full method, intervals and raw outputs: [docs/RESULTS.md](docs/RESULTS.md) and [`backend/eval/results/`](backend/eval/results/).

| What | Result | 95% CI |
|---|---|---|
| Agent picks exactly the right tools (50 questions) | 46/50 (92%) | 81–97% |
| Same, after adding the fix-first option | 45/50 (90%) | 79–96% |
| Citation supports its sentence, verifier off (264 citations) | 86.0% | 81–90% |
| Citation supports its sentence, verifier on | 95.3% (204 of 214 kept) | 92–97% |
| Figures check: error answers flagged / flags that were right | 5/10 / 5/6 | 24–76% / 44–97% |
| Search precision@5: semantic / hybrid / keyword | 0.90 / 0.70 / 0.30 | |
| Sentiment accuracy / macro-F1 (200 reviews) | 84.0% / 0.718 | 78–88% / 0.63–0.80 |
| Agent latency, median / p90 | 10.5 s / 18.6 s | |
| Fix-first #1 unchanged when one weight moves ±50% | 19–25 of 25 slices | |
| Spike alerts: false spikes per comparison (shuffled labels) | 0.019 | |
| Spike alerts: simulated 3× rise detected | 72% | |

**Who labelled the data:** the test questions and labels come from an LLM annotator (a different, larger model than the one under test), working blind. Read the numbers as agreement with a careful model annotator, not as human ground truth.

## Setup

**You need:**
- Docker;
- [uv](https://docs.astral.sh/uv/) (it installs Python 3.12 itself);
- Node 20.19+ or 22.12+;
- [Ollama](https://ollama.com/) with a GPU that has about 8 GB of memory.

```bash
# 1. Config and database
cp .env.example .env                 # defaults work locally
docker compose up -d db              # Postgres + pgvector on localhost:5433
ollama pull qwen3:8b

# 2. Backend
cd backend
uv sync
uv run alembic upgrade head

# 3. Data: fetch from Steam, clean and load, embed and score, fit topics
uv run python -m scripts.ingest fetch         # --game <slug> --max-pages N to limit
uv run python -m scripts.ingest load
uv run python -m scripts.ingest patches       # patch dates from data/patches.yaml
uv run python -m scripts.ingest process       # embeddings + sentiment (CPU)
uv run python -m scripts.cluster
uv run python -m scripts.ingest stats

# 4. Run
uv run uvicorn app.main:app --port 8000
cd ../frontend && npm install && npm run dev  # http://localhost:5173
```

- **Games** are set in `data/games.yaml` and patch dates in `data/patches.yaml`.
- **Ask from the terminal:** `uv run python -m scripts.ask "What do players complain about in No Man's Sky?"`.
- **Later updates:** `uv run python -m scripts.ingest sync` fetches new and edited reviews. To run it on a schedule inside the API, set `SYNC_INTERVAL_HOURS`.
- **Hosted model:** set `LLM_PROVIDER=gemini`, `LLM_MODEL` and `GEMINI_API_KEY` in `.env`. Keys stay in the backend; the frontend never sees them.
- **Public demo:** set `DEMO_MODE=true`, then build the example answers with `uv run python -m scripts.build_demo_cache`.

### Tests

```bash
cd backend && uv run pytest              # 157 tests; DB tests skip if Postgres is not running
cd frontend && npm test                  # 23 tests
```

- The backend tests use a scripted fake LLM and fake embedders, so no model is needed.
- They include prompt-injection cases: review text that forges `</review>` tags to escape its block stays escaped, and a review ID the injected text asks the model to cite is removed because no tool returned it. (Prompts asking for the system prompt are in the evaluation set: 2/2 refused.)
- Database tests run the real SQL against a throwaway database (`TEST_DATABASE_URL`, default `gfa_test` on port 5433).
- GitHub Actions runs lint, the migration and both test suites on every push, against a real Postgres with pgvector.
- To re-run the evaluations: `uv run python -m scripts.evaluate <agent|citations|verifier|search|sentiment|fixfirst|spikes|figures>`.

## Known limits

- **Small, model-labelled test sets:** 50 questions, 20 search queries and 200 sentiment labels, all from an LLM annotator. The confidence intervals are wide.
- **Known agent misses:**
  - 4–5 of the 50 test questions get the wrong tool set. One example is q40 ("did crash complaints grow?"), which goes to the fix-first ranking instead of comparing patches.
  - On off-topic prompts the agent answers instead of steering back to game feedback.
  - Seen while taking the screenshot above (not in the scored numbers): asked what Fallout 76 should fix first "after the latest patch", the agent left out the patch and ranked all patches together. Asked again with the patch named, it passed the patch but reordered the tool's ranking in its answer (it put #2 first and #1 last). This led to the figures check.
- **The figures check catches about half of what it looks for:** 5 of 10 test answers with a ranking or superlative error. Its superlative rule caught none of 4, and a real number given the wrong meaning is out of its scope. Its labels come from the same annotator that wrote its rules. The warning appears only on a mismatch, so no warning is not proof the numbers are right.
- **The verifier's judge is the same 8B model** that wrote the answers. A stronger judge has not been measured.
- **No ground truth for fix-first:** the evaluation measures how stable the ranking is and how it differs from ranking by volume, not whether its advice is right.
- **Spike alerts have only 3 real events to check against:** only one was a real defect (Cyberpunk 2.5 crashes). The other two were player backlash. Detection power comes from simulation.
- **Patch dates are unverified:** every entry in `data/patches.yaml` is marked `verified: false`.
- **Snapshot:** all numbers refer to the 25,061 reviews fetched on 2026-12-31 and 2027-01-01. After a sync, the evaluations need a re-run.
- **Topics stay fixed between refits:** new complaints join the nearest existing topic. A brand-new kind of complaint waits for a refit, which the sync suggests once it has added more than 20%.
- **English only, three games, and a sample:** about 8,300 reviews per game, stratified by patch, not every review.
- **Single-machine design:**
  - one chat at a time, because one local GPU serves the model;
  - rate limits are kept in memory, so they assume a single API process.
- **The public demo is not hosted yet,** and the Gemini path has not been tested end to end.
