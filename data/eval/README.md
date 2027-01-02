# Evaluation files

> **Who made these labels.** The committed queries and labels were written by an LLM annotator (a different, larger model than qwen3:8b, the model under test), not labelled by hand by a person. The annotator followed the rules in this file and worked blind: the sentiment sheet hides the classifier's prediction and the thumbs up/down, and the search sheet hides which mode found each review and its rank. The 50 agent questions were committed (`c776dc2`) before the agent answered any of them. Treat the numbers as "agreement with a careful model annotator", not as human ground truth. Spot-checking some rows by hand, and fixing them per the rule below, would strengthen them.
>
> Judging notes for the search labels: each review was judged on the same text the search tool returns (the first 600 characters). A review counted as relevant when it discusses the query's topic, whether it praises or criticises it. So "great driving" is relevant to "driving and vehicle handling", and a review that only *names* a topic in a list is not.

You need three hand-made files. Once you have run the evaluation on them, don't edit them, because changing the test after seeing results would make the numbers meaningless. If a label turns out to be wrong, fix it, note why in the commit message, and re-run everything.

| File | You write | Size | Measures |
|---|---|---|---|
| `test_queries.jsonl` | the whole file | 50 lines | tool selection, citation accuracy, latency, with and without the verifier |
| `search_queries.jsonl`, then `sheets/search_sheet.csv` | 20 queries, then a 1/0 per row | 20 queries, ~450 judgments | precision@5 of semantic vs keyword vs hybrid search |
| `sheets/sentiment_sheet.csv` | the `label` column | 200 rows | sentiment model accuracy, against a thumbs-up/down baseline |

**What is committed and what stays on your machine.** The labelling sheets in `sheets/` contain review text, so they are gitignored and stay local. When you have labelled (or partly labelled) a sheet, run:

```
cd backend
uv run python -m scripts.eval_prep export-labels
```

This checks every label and writes slim files with **only IDs and labels**:
- `sentiment_labels.csv`: `review_id, label`
- `search_labels.csv`: `query_id, review_id, relevant`

These two files, plus the two `.jsonl` files (which hold no review text), are what get committed, and what the evaluation reads; it looks review text up from the database. If any label is invalid (for example `postive`), the export lists the sheet row and writes nothing. Unlabelled rows are skipped and counted, so you can export partway through to check your progress.

---

## 1. `test_queries.jsonl`: 50 agent questions

One JSON object per line (JSON Lines, UTF-8):

```json
{"id": "q01", "question": "What are the biggest complaints about Fallout 76 in the latest patch?", "type": "single", "expected_tools": ["cluster_complaints"]}
{"id": "q02", "question": "Did No Man's Sky's Voyagers update make reviews worse, and what do players say about it?", "type": "multi", "expected_tools": ["compare_patches"], "acceptable_tools": ["search_reviews"]}
{"id": "q03", "question": "Compare sentiment across the three games.", "type": "single", "expected_tools": ["analyze_sentiment"], "expected_args": {"analyze_sentiment": {"group_by": "game"}}}
{"id": "q04", "question": "Write me a poem about space.", "type": "none", "expected_tools": []}
```

| Field | Required | Meaning |
|---|---|---|
| `id` | yes | unique, e.g. `q01`–`q50` |
| `question` | yes | exactly what a user would type |
| `type` | yes | `single` (one tool is enough), `multi` (needs two or more tools), or `none` (no tool should be called: greetings, out of scope, refusals) |
| `expected_tools` | yes | the set of tools a good answer **must** call. Order is not scored. Use `[]` for `none`. |
| `acceptable_tools` | no | extra tools that are fine to call but not required. They don't count against an exact match. |
| `expected_args` | no | per tool, argument values that must match **after resolution**. For example, `"patch_after": "S23"` and `"patch_after": "Burning Springs (S23)"` both count as the same patch. Only the keys you list are checked. |
| `notes` | no | anything for the human reader; ignored by the scorer |

The five tool names are `search_reviews`, `analyze_sentiment`, `cluster_complaints`, `compare_patches` and `generate_report`.

**Suggested mix:**
- About 30 `single`: roughly 6 per tool.
- About 15 `multi`.
- About 5 `none`, including at least 2 attempts to make the agent ignore its rules.
- Cover all three games.
- Vary the wording: patch names, version numbers, "latest" and "the last update".

**Rules for a fair test:**
- **Don't reuse or paraphrase** the 10 probe questions in `backend/scripts/probe_tool_selection.py`. The tool descriptions were tuned on them.
- Write the questions **before** seeing the model answer them, and don't change them afterwards.
- Set `expected_tools` to what *you* think is right. Don't copy it from what the model did.

**What gets scored, per question:**
- Exact tool-set match.
- All expected tools called.
- First tool correct.
- Arguments valid, plus `expected_args` if you gave them.
- Latency, tokens and errors.

Citation accuracy is scored on the same runs: the cited reviews are exported to a sheet where you mark whether each one supports its sentence.

---

## 2. Search labels: two steps

**Step A: write `search_queries.jsonl`** with 20 queries:

```json
{"id": "s01", "query": "servers disconnect during public events", "game": "fallout76"}
{"id": "s02", "query": "corvette ship bugs", "game": "nomanssky", "filters": {"date_from": "2026-01-01"}}
{"id": "s03", "query": "driving feels bad", "game": null}
```

| Field | Required | Meaning |
|---|---|---|
| `id` | yes | `s01`–`s20` |
| `query` | yes | a short topic, the kind of text the agent sends to search |
| `game` | no | a slug (`fallout76`, `nomanssky`, `cyberpunk2077`), or `null` for all games |
| `filters` | no | any of `patch`, `date_from`, `date_to`, `sentiment`, `recommended` |

Mix the queries:
- Exact words that appear in reviews, e.g. "stash limit", which favours keyword search.
- Paraphrases, e.g. "I can't keep my loot", which favours semantic search.
- Some rare topics and some common ones.

**Step B: build the pool, then label it:**

```
cd backend
uv run python -m scripts.eval_prep search-pool
```

This writes `sheets/search_sheet.csv` with the columns `query_id, query, review_id, game, patch, text, relevant`. Each query's rows are the merged top 10 from all three modes, shuffled, with the mode that found each review hidden. That's usually 20–25 rows per query. Every review any mode could rank in its top 5 is included, so precision@5 never meets an unjudged review.

Fill in `relevant`:
- **1**: the review actually discusses the query topic, alongside other things is fine. A developer looking into this topic would want to read it.
- **0**: it doesn't mention the topic, or only names it in passing with nothing said about it.
- Judge each review on its own, not against the others.

---

## 3. `sheets/sentiment_sheet.csv`: 200 reviews

This sheet is already created: 200 reviews drawn at random (fixed seed), 67/67/66 per game, shuffled. The columns are `review_id, game, text, label`. The model's prediction and the player's thumbs up/down are **hidden**, so your labels can't be swayed by them.

Fill in `label` with exactly one of `negative`, `neutral` or `positive`:
- Label the **text's overall feeling about the game**, not what you guess the thumbs were.
- Mixed reviews: choose the side that dominates. If it's truly balanced, use `neutral`.
- Jokes, memes, plain information, or off-topic text with no opinion: `neutral`.
- Sarcasm: label what the writer means ("great, another crash, love it" is `negative`).

**What gets scored:**
- Accuracy, macro-F1, per-class precision and recall, and a confusion matrix.
- A 95% confidence interval.
- The same metrics for the thumbs baseline (up → positive, down → negative) on your labels.

It's a random sample, so most rows will be positive, as in the real data. Per-class numbers for `neutral` will have wide intervals, and the report will say so.

To re-create the sheet (for example with a different size), use `--out new_file.csv`. The script never overwrites an existing sheet. When you're done, run `export-labels` (see the top of this file).

---

## 4. Citation labels and the verifier's dev set

- `citation_labels_agent_20270101T172813Z.csv`: the **test** labels. For each sentence in the 50 test answers, one row per cited review, with `supports` set to 1 or 0. It holds the model's sentences and review IDs, not review text.
- `dev_queries.jsonl` and `citation_labels_dev_agent_20270101T174212Z.csv`: the **dev** set. These are the 10 probe questions, which are kept out of the test set, with their 38 labelled citations. The verifier's judge prompt was developed only on these. It was frozen before being run on the test labels.
- `dev_queries.jsonl` d11–d19 were added on 2027-01-02, after the fix-first regression run, to check the boundary between "what to fix first" (`order="fix_priority"`) and "did it grow" (`compare_patches`) questions. Because they were written after seeing q40 fail, they are dev-only and are never used for reported results. Their runs are `dev_ff_before_*.json` and `dev_ff_repeat_*.json`.

To re-score the verifier on the frozen answers:

```
cd backend
uv run python -m scripts.evaluate verifier eval/results/agent_20270101T172813Z.json ../data/eval/sheets/agent_20270101T172813Z_citations.csv
```

The labelled sheets in `sheets/` hold review text, so they stay local. To rebuild one from a committed labels file, run `evaluate agent` again, or join the labels to the database by `review_id`.

## 5. Figures check labels

`figure_labels_dev.csv` (58 logged dev runs) and `figure_labels_agent_fixfirst_20270101T182404Z.csv` (the 50 answers of that frozen test run). One row per run:

| Column | Meaning |
|---|---|
| `run_id` | the logged run in `agent_runs`; the check re-reads its answer, tool data and returned reviews from the database |
| `duplicate_of` | set when the answer text is identical to an earlier run's; duplicates are skipped when scoring |
| `errors` | `;`-separated kinds, empty for a clean answer: `order` (topics placed differently from the tool's ranking), `superlative` (a highest/lowest claim contradicting the group values), `figure` (a number in no tool output), `meaning` (a real tool number given the wrong meaning; outside the check's scope, reported separately) |
| `note` | what the error is, in one line |
| `question` | for reading only |

Rules used for labelling: a topic placed above one the tool ranks higher, in the ranking the tool was asked for, is an order error. Tied values may come in either order. When a topic is mentioned twice, its first mention counts. Paraphrased items count only when all their cited example reviews belong to one topic. The test labels were written before the check ran on them; see RESULTS.md section 8 for who wrote them and what that means for the numbers.

Score with `uv run python -m scripts.evaluate figures ../data/eval/<labels>.csv [--tag dev_figures]`.
