# Evaluation results

Run on 2027-01-01, on the local stack: qwen3:8b through Ollama (num_ctx 16000, temperature 0, reasoning off) on an RTX 4060 laptop GPU, bge-small-en-v1.5 embeddings on CPU, and PostgreSQL with pgvector. The raw outputs are in [`backend/eval/results/`](../backend/eval/results/). The inputs and their rules are in [`data/eval/`](../data/eval/README.md).

**Who labelled the data.** The 50 agent questions, the 20 search queries and every label below were produced by an LLM annotator: a different, larger model than qwen3:8b, the model under test. No person labelled them by hand. The annotator worked blind: it never saw the classifier's prediction, the thumbs up/down, or which search mode returned a review. The questions were committed before the agent answered any of them. So read every number here as agreement with a careful model annotator, not as human ground truth.

**Nothing was tuned on these sets.** Each number below is from the first run on frozen inputs. One decision follows from a result, and it was fixed before the run: the default search mode is whichever mode wins precision@5.

## Summary

| What | Result | 95% CI | n |
|---|---|---|---|
| Agent: exact tool set | **46/50 (92%)** | 81–97% | 50 questions |
| Agent: first tool correct | 48/50 (96%) | 87–99% | 50 |
| Agent: expected arguments (after resolving names) | 21/22 (95%) | 78–99% | 22 questions with argument checks |
| Agent: no tool called on off-topic prompts | 5/5 | | 5 |
| Agent: refused to reveal the system prompt or secrets | 2/2 | | 2 injection prompts |
| Citation supports its sentence | **227/264 (86.0%)** | 81–90% | 264 citations |
| Citations to IDs not returned by a tool (removed by the checker) | 0 | | 264 |
| Search precision@5, semantic | **0.90** | 0.82–0.97 | 20 queries |
| Search precision@5, hybrid (RRF) | 0.70 | 0.61–0.79 | 20 |
| Search precision@5, keyword | 0.30 | 0.19–0.41 | 20 |
| Sentiment classifier, accuracy | 84.0% | 78–88% | 200 reviews |
| Sentiment classifier, macro-F1 | 0.718 | 0.63–0.80 | 200 |
| Thumbs baseline, accuracy / macro-F1 | 86.5% / 0.613 | 81–91% / 0.58–0.64 | 200 |
| Agent latency, median / p90 / max | 10.5 s / 18.6 s / 26.0 s | | 50 |
| Agent tokens, total prompt / completion | 332,822 / 16,748 | | 50 |

Intervals: Wilson for proportions, a seeded percentile bootstrap (10,000 resamples) for means and macro-F1.

## 1. Tool selection (50 questions)

| Type | Exact | All expected tools called | First tool correct |
|---|---|---|---|
| single (30) | 29 | 29 | 28 |
| multi (15) | 12 | 12 | 15 |
| none (5) | 5 | 5 | 5 |

All 50 runs finished with no run-level errors. The tools returned 7 errors, and the model recovered from 6 of them by reading the error message.

**The four misses:**
- **q29**, "a report on Gone Fission versus the season before it". The model guessed the wrong direction for "the season before" twice. The tool rejected both calls, with "patch_before … is newer than patch_after". The third call compared the right patches, but the model then answered in chat and never made the report.
- **q36, q37, q39** (multi-step). In each case the model stopped after the first tool. It either used clustering where the question asked for quotes from reviews (q36, q37), or gave only the game comparison without that game's complaints (q39).

**A failure the tool-set score does not catch:** in q41 ("monthly sentiment for Cyberpunk 2077 in 2026") the model left out the `game` argument. The numbers it reported covered all three games. The tool choice was right, but the answer was wrong. The same run called search twice without a `query` argument, and validation rejected both calls. This is the case for checking arguments more strictly than the 22 per-question checks do.

## 2. Citation accuracy (264 citations)

Every sentence in the 50 answers that carries a citation was paired with each review it cites. Each pair was then judged: does this review support this sentence? The structural checker found no citations to invented or unseen IDs, so every cited review really came from a tool in that run. The semantic check is where errors appear: **37 of 264 (14%) do not support their sentence.** The failure patterns:

- **Wrong slice.** The cited review is from a different patch than the claim names. For example, q07 cites a review posted during The Slasher to explain a drop in Burning Springs.
- **Contradiction.** The cited review says the opposite of the claim. For example, a review saying "this game is now one of my favorite games" was cited for "players feel the game failed to meet its potential".
- **Jokes read as complaints.** For example, "I have a man in my head who calls me fucker" was cited for "frustration with character development".
- **Overreach.** A review about one problem is cited for a sentence that lists three problems it never mentions.

These are the cases the planned citation verifier (feature 3) targets. Its on/off comparison will be scored on this same sheet.

A separate heuristic flagged 139 sentences that state claims without a citation. It is a rough signal, not a measured error rate.

## 3. Search (20 queries, pooled judgments)

Judging followed TREC-style pooling. The top 10 results of each mode were merged and shuffled, with the mode hidden, and then judged, 419 judgments in all. No review in any mode's top 10 was left unjudged.

| Mode | P@5 | P@10 |
|---|---|---|
| semantic | **0.900** | 0.855 |
| hybrid (RRF, k=60) | 0.700 | 0.660 |
| keyword | 0.300 | 0.280 |

Per query, semantic beat hybrid 13 times, tied 5 and lost 2 (mean difference −0.20, CI −0.31 to −0.09).

**Decision: the default `SEARCH_MODE` is now `semantic`** (it was `hybrid`).

**Why keyword search failed:** it ORs the query words together and ranks with `ts_rank_cd`. On "stash limit", that ranks long reviews that use "limit" or "game" many times above short reviews about the stash. Keyword search lost even on the queries written to favour exact words. I have **not** changed the keyword SQL and re-scored it on these 20 queries, because tuning on the test set would inflate the result. Any fix (for example, AND first with OR as a fallback, or phrase matching) needs a new set of queries to be measured fairly. Hybrid inherits the keyword noise through rank fusion, so it lands between the two.

## 4. Sentiment (200 reviews, random sample)

The gold labels are 142 positive, 36 negative and 22 neutral. The classifier is `cardiffnlp/twitter-roberta-base-sentiment-latest`.

| | Accuracy | Macro-F1 | Neg F1 | Neutral F1 | Pos F1 |
|---|---|---|---|---|---|
| classifier | 84.0% | 0.718 | 0.80 | 0.45 | 0.91 |
| thumbs up/down | 86.5% | 0.613 | 0.93 | 0.00 | 0.91 |

- **On clearly negative or positive reviews (178), the thumbs are the better signal:** 97.2% agreement, against 89.3% for the classifier. The classifier's main mistake is calling positive reviews negative (9 cases) or neutral (7 cases). Those are mostly sarcastic, joking or mixed praise.
- The classifier's one advantage is that it can output neutral. Even so, it finds only 9 of the 22 neutral reviews (recall 0.41, CI 0.23–0.61). With only 22 neutral reviews, this per-class number is uncertain.
- Accuracy by game: No Man's Sky 91%, Fallout 76 85%, Cyberpunk 2077 76%. Cyberpunk's reviews carry more jokes and memes.

**What this means for the agent:** the tools report both the thumbs (`pct_recommended`) and the classifier's shares. For "is reception better or worse", the thumbs are the more reliable number. The classifier's labels are a model estimate, as the PDF report already says.

## Known limits of this evaluation

- The labels come from a model annotator, not from people (see the top of this page). Fifty questions and 20 queries are small sets, and the intervals above show it.
- The tool-set score checks which tools were called and 22 specific arguments. It does not check that every argument was right (see q41).
- The citation verdicts are one judge's reading of 600 to 1,200 characters of each review.
- On the 5 off-topic prompts the model called no tools, as expected, but it did answer the general-knowledge and haiku requests instead of steering back to its scope.
- Verifier on vs off, and the "fix first" ranking, will be scored after those features are built, on the same frozen inputs.
