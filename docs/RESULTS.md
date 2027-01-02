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
| Citation supports its sentence, **verifier on** | **204/214 (95.3%)** | 92–97% | 214 kept of 264 |
| Search precision@5, semantic | **0.90** | 0.82–0.97 | 20 queries |
| Search precision@5, hybrid (RRF) | 0.70 | 0.61–0.79 | 20 |
| Search precision@5, keyword | 0.30 | 0.19–0.41 | 20 |
| Sentiment classifier, accuracy | 84.0% | 78–88% | 200 reviews |
| Sentiment classifier, macro-F1 | 0.718 | 0.63–0.80 | 200 |
| Thumbs baseline, accuracy / macro-F1 | 86.5% / 0.613 | 81–91% / 0.58–0.64 | 200 |
| Agent latency, median / p90 / max | 10.5 s / 18.6 s / 26.0 s | | 50 |
| Agent tokens, total prompt / completion | 332,822 / 16,748 | | 50 |
| Fix-first #1 unchanged when any one weight moves ±50% | 19–25 of 25 (by weight) | | 25 game × patch slices |
| Fix-first #1 differs from the largest topic | 9/25 | | 25 |
| Spike alerts fired (backtest) | 3 in 22 patch comparisons | | 22 |
| False spikes per comparison, shuffled patch labels | 0.019 (worst pair 0.045) | | 22 × 200 shuffles |
| Simulated 3× rise detected | 72% | | 321 topics × 100 simulations |
| Figures check: answers with a ranking or figure error that it flags | 5/10 (50%) | 24–76% | 50 test answers |
| Figures check: flagged answers that had an error | 5/6 (83%) | 44–97% | 50 |
| Figures check: clean answers wrongly flagged | 1/40 (2.5%) | | 50 |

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

These are the cases the citation verifier (feature 3, section 5) targets.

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

## 5. Citation verifier, on vs off (same 50 answers, same 264 labels)

The verifier asks the chat model, acting as a judge, whether each cited review supports its sentence. The judge sees the user's question, the sentence, and the same 600 characters of the review the agent saw, with its game, patch and date. Citations judged "no" are removed from that sentence, and a sentence left with none is flagged to the user as unverified. Running it over the already-labelled answers means "on" and "off" differ only by the verifier.

**How it was kept honest.** The judge prompt was developed on a separate dev set: the 10 probe questions, which are not in the test set, and their 38 citations. To give the judge some "no" cases to get right, the dev set also included 22 mismatches made by pairing claims with reviews cited for other questions. One change came out of the dev set: passing the user's question, so a claim about one game can't be backed by a review of another. On dev, that caught 20/22 mismatches instead of 18/22, and removed 2 good citations out of 36 instead of 1. The prompt was then frozen and run once on the test set.

| | Verifier off | Verifier on |
|---|---|---|
| Citations shown | 264 | 214 |
| Of those, supported | 227 (86.0%, CI 81–90%) | **204 (95.3%, CI 92–97%)** |
| Bad citations caught | | 27/37 (73%, CI 57–85%) |
| Good citations wrongly removed | | 23/227 (10%) |
| Removals that were right | | 27/50 (54%) |
| Added time per answer, median / max | | 1.5 s / 8.4 s |
| Added tokens, all 50 answers, prompt / completion | | 57,913 / 1,056 |

**The trade-off.** The verifier cuts unsupported citations from 14% of those shown to 5%, but to do so it drops about one good citation in ten. It errs on the strict side: its removals are right only about half the time. For an answer a team acts on, a missing citation costs less than a wrong one, because the sentence stays and is marked unverified. So it is **on by default** (`VERIFY_CITATIONS=true`). In the 50 answers it never failed to return verdicts. If it does fail, citations are kept and shown as "not verified".

**What it still misses (10 of 37).** Mostly subtle cases: a review that mentions the topic but not the specific point, and wrong-patch citations where the claim names no patch.

## 6. Fix-first ranking (25 game × patch slices)

There is no ground truth for "what should be fixed first", so there is no accuracy to report. This section measures what can be measured: how much the ranking depends on its weights, what it changes compared with ranking by volume, and how often the top of the list is within noise. It covers every game × patch with at least 30 reviews and at least 3 ranked topics (25 slices; 22 have a previous patch). The weights (reach 0.5, severity 0.3, trend 0.2) were set before this run and were not changed after it.

**Sensitivity: each weight ×0.5 or ×1.5, the others unchanged**

| Change | #1 unchanged | Same top 3 | Mean top-3 overlap | Median Kendall τ |
|---|---|---|---|---|
| reach ×0.5 | 19/25 | 11/25 | 2.40 / 3 | 0.85 |
| reach ×1.5 | 21/25 | 20/25 | 2.80 / 3 | 0.91 |
| severity ×0.5 | 19/25 | 16/25 | 2.64 / 3 | 0.85 |
| severity ×1.5 | 23/25 | 14/25 | 2.56 / 3 | 0.92 |
| trend ×0.5 | 25/25 | 25/25 | 3.00 / 3 | 1.00 |
| trend ×1.5 | 25/25 | 24/25 | 2.96 / 3 | 1.00 |

The #1 topic holds in at least 19 of 25 slices under every change. The order within the top 3 is less stable: it depends on how reach and severity are balanced.

**Trend rarely scores.** A rise counts only if it is significant after the Benjamini–Hochberg correction, and that happened in 3 of the 22 slices with a previous patch (Cyberpunk 2.5, Fallout 76 Revamp and Burning Springs). So the trend weight barely moves the ranking, as the table shows. Per patch, most topics have 5–25 reviews, which is too few to show a significant change. This is the gate working as designed, but it means the ranking is mostly reach and severity.

**Compared with ranking by volume**

| | Slices |
|---|---|
| Same #1 as the largest topic | 16/25 |
| Same top-3 set | 10/25 |
| Mean top-3 overlap | 2.32 / 3 |
| Largest topic is mostly thumbs-up (under 50% thumbs down) | 8/25 |
| ...and the fix-first ranking moves it off #1 | 7/8 |
| ...but it is still in the fix-first top 3 | 6/8 |

Severity does what it was added for: topics made of emotional praise ("years / great / bought" in No Man's Sky 7.10, 9% thumbs down) lose the #1 spot. But with reach weighted 0.5, a praise topic twice the size of the next one still ranks 2nd or 3rd. This is a known limit of the current weights, not something the evaluation tuned away.

**Noise.** Over 1,000 bootstrap resamples of each patch's reviews, the #1 topic stayed in the top 3 a median 88% of the time, and at least 80% of the time in 17 of 25 slices. All three top topics had a top-3 probability of at least 0.5 in only 15 of 25 slices. Topics have 5–25 reviews per patch, so the order among ranks 2–5 is often a coin flip. The panel and the agent say so when that is the case.

**Agent regression run.** The `cluster_complaints` description and the system prompt changed, so the frozen 50 questions were run again (`agent_fixfirst_20270101T182404Z.json`). This is a new run, reported as is. Nothing was changed after seeing it.

| | First run | After fix-first |
|---|---|---|
| Exact tool set | 46/50 | 45/50 (CI 79–96%) |
| First tool correct | 48/50 | 47/50 |
| Expected arguments | 21/22 | 20/22 |
| Tool errors (recovered) | 7 | 9 |
| Latency median / p90 | 10.5 s / 18.6 s | 11.3 s / 21.2 s |

The differences are within the intervals, but two are worth naming:
- **q17** ("what should the No Man's Sky team fix first") now calls `cluster_complaints` with `order="fix_priority"`, as intended. Its answer ranks the topics but describes severity in words ("a significant portion of players giving thumbs down") instead of giving the score breakdown the prompt asks for.
- **q40** ("search for crash reports and check whether crash complaints grew") regressed. The model called `cluster_complaints` with `fix_priority` instead of `search_reviews` plus `compare_patches`. The new option seems to pull "did it grow" questions toward the fix-first ranking. q15 also dropped its season filter for a date range, which looks like run-to-run variation from the changed prompt, not a pattern.

**Trying to fix q40 on the dev set.** To fix q40 without tuning on the test set, 9 new dev questions were added (d11–d19 in `data/eval/dev_queries.jsonl`): 3 "what to fix first", 4 "did it grow" (one with the same shape as q40: search, then check growth) and 2 "biggest complaints", on different games and patches. The unchanged prompt got all 9 right, with the expected `order` on all 5 argument checks, and a second run made identical calls. So the model is deterministic here, and the q40 miss depends on that question's wording, which the dev set does not reproduce. With no dev failure to work from, any prompt change would be shaped by the test question alone, so the prompt was left as is and q40 stays a known miss. The frozen 50 were not run again, because nothing changed.

## 7. Spike alerts (22 consecutive patch comparisons)

A topic is a spike when its share of all reviews at least doubled, rose by at least 1 percentage point, has at least 10 reviews in the new patch, is significant after the Benjamini–Hochberg correction, and both patches have at least 30 reviews. These thresholds were fixed before the backtest was first run and not changed after. A topic that rises enough but misses a gate is a "watch", shown but never raised as an alert.

**Backtest: what fired.** 3 spikes in 22 comparisons, plus 13 watches and 3 significant drops in % recommended. Reading each spike's example reviews:

| Patch | Topic (keyword label) | Share of reviews | What the reviews say | A defect? |
|---|---|---|---|---|
| Cyberpunk 2.5 | crashes / crashing / update | 1.05% → 2.86% (×2.7) | constant crashes after the update | yes |
| Fallout 76 Revamp (S22) | bethesda / account / support | ×2.4, +2.9 pp | a backlash against the publisher's social media posts, with people cancelling subscriptions | no: an event outside the game |
| Fallout 76 Burning Springs (S23) | bethesda / vegas / better | ×2.2, +1.5 pp | "not my Fallout, give me New Vegas" | no: a change in who is reviewing |

All three are real changes in what players say, but only one is a bug a patch could fix. The detector measures "players talk about this much more". Telling a defect from a review bomb or a new audience takes reading the reviews, so every alert shows its examples and the panel says so. (The reading is a judgement on 3 example reviews per spike, made by the same model annotator as the other labels.) The Revamp label also shows the limit of keyword labels: nothing in "account / support" suggests a controversy.

**False alarms.** The patch labels of the two patches' reviews were shuffled 200 times per comparison, which keeps the sizes and topic mix but removes any real change. The detector then raised 0.019 spikes per comparison on average (worst pair 0.045), or about one false spike per 50 patches.

**Detection power (simulated).** For every topic with at least 5 reviews in the earlier patch (321 topic × comparison cases), its share in the new patch was multiplied by m and the counts drawn at random, 100 times each:

| Rise | Detected | Base share under 1% | 1–3% | 3% or more |
|---|---|---|---|---|
| ×1.5 | 1% | 1% | 1% | 1% |
| ×2 | 18% | 5% | 16% | 42% |
| ×3 | 72% | 40% | 73% | 100% |
| ×4 | 93% | 76% | 95% | 100% |

It is built for sharp rises: it catches most tripled topics and nearly all quadrupled ones, but a true doubling is usually only a watch, because the observed ratio lands below 2 about half the time and small topics rarely reach significance. Catching doublings would mean more false alarms. That trade-off was chosen, not measured to be optimal.

**Time to alert.** Replaying each real spike with the new patch's reviews cut off day by day after release:

| Spike | First watch | First spike |
|---|---|---|
| Cyberpunk 2.5 crashes | day 3 | **day 4** |
| Fallout 76 Revamp backlash | day 12 | day 15 |
| Fallout 76 Burning Springs "Vegas" | day 61 | day 62 |

The one real defect was flagged 4 days after release. The slow audience shift took two months, which fits a gradual change rather than a broken patch.

## 8. Figures check (50 test answers, 10 with an in-scope error)

Added after the README screenshot caught the agent reordering a fix-priority ranking while every citation was valid. The check (`backend/app/agent/figures.py`) compares each answer with the structured tool output of the same run. It is deterministic, costs no LLM call, and reports mismatches under the answer without editing it. It looks for three kinds of error:

- **order:** a numbered list or an ordinal phrase ("the top complaint", "the second priority", "lastly", "rank 2") that places topics differently from the ranking the tool was asked for. Topics are matched by label, or, for paraphrased items, by the topic all their cited example reviews belong to. Tied values count as equal.
- **superlative:** "the highest % recommended", "the most positive reviews" next to a game or patch name, against that group's value.
- **figure:** a %, pp, p-value, decimal score or "N reviews" that matches no number in the tool output after rounding. Quoted review text, patch names and numbers from the question are skipped.

**Method.** The rules were built on the 58 logged dev runs (47 unique answers), never on the test questions. Dev labels were written from reading each answer against its tool data before the first run. One dev label was corrected after a run, because the tool data showed the labelled "made-up" 10.9% was in fact the bugs topic's % recommended, given the wrong meaning. On dev the final rules flag 7 of 7 error answers with no false flags. That is a fitted number, not a result.

The test set is the 50 answers of the frozen test run after the fix-first change (`agent_fixfirst_20270101T182404Z.json`). Its labels were written, and their checksum recorded, before the check ever ran on them: 10 answers with an in-scope error (6 order, 4 superlative, 0 figure) and 3 with a real number given the wrong meaning, which this check does not look for. The labels come from the same LLM annotator as the other labels on this page (a different, larger model than the one under test), and that annotator also wrote the check's rules, so the labels are not independent of them. Before the run, it noted three kinds of superlative the rules would miss. The check ran once on the test set ([`figures_20270102T135403Z.json`](../backend/eval/results/figures_20270102T135403Z.json)); nothing was changed after it.

| | Result | 95% CI |
|---|---|---|
| Error answers flagged (recall) | 5/10 (50%) | 24–76% |
| Flagged answers that had an error (precision) | 5/6 (83%) | 44–97% |
| Clean answers flagged | 1/40 (2.5%) | |
| Order errors caught | 4/6 | |
| Superlative errors caught | 0/4 | |
| Claims checked: order / superlative / figure | 76 / 2 / 119 | |

**What this shows.**

- **Order errors are the common failure, and the check finds most of them.** It caught 4 of 6 on test, including a paraphrased list identified only through its citations. The two misses are paraphrased prose ("the most significant complaint is bugs"), and a "top priority" that contradicts the fix-priority tool while naming a topic that only appears in another tool's rising list. The one false flag lists the same topic twice; the check compares every mention, while the labels use the first.
- **The superlative rule mostly failed on new wording.** Only 2 superlative claims were checked in the whole test set. All three gaps noted before the run occurred: a patch named *after* the superlative ("the most negative sentiment was in Burning Springs"), month groups, and superlatives about a change ("the most significant drop"). Dev had a single superlative case, so the dev score said nothing about this.
- **The model did not invent numbers.** Across 248 checked figures on dev and test, none was missing from the tool output. Its number errors are order, superlative and meaning errors: a real number in the wrong place.
- **Answer-level hit for the wrong reason, once.** Test answer 35 counts as a hit, but the flag is an order issue, not the labelled superlative. Read afterwards, the flag follows the labelling rule and the label missed it. The labels were kept as written, so the order false-flag count (2) may be one too high.

**How it is shown.** The UI shows the warning only when there is a mismatch. With recall at 50%, no flag does not mean the numbers are right, so a clean result is not presented as "verified".

**Code change after the test run.** Lint fixes (line wrapping and renaming one unused loop variable) changed the file after the run. The recorded checksum is of the tested file. The syntax trees of both versions are identical apart from that variable name, so the behaviour is the same.

## Known limits of this evaluation

- All numbers refer to the review snapshot fetched on 2026-12-31 and 2027-01-01 (25,061 reviews). The sync (feature 4) adds new and edited reviews, so after syncing, the evaluations need a re-run and the pooled search labels may not cover new results.

- The labels come from a model annotator, not from people (see the top of this page). Fifty questions and 20 queries are small sets, and the intervals above show it.
- The tool-set score checks which tools were called and 22 specific arguments. It does not check that every argument was right (see q41).
- The citation verdicts are one judge's reading of 600 to 1,200 characters of each review.
- On the 5 off-topic prompts the model called no tools, as expected, but it did answer the general-knowledge and haiku requests instead of steering back to its scope.
- The verifier's judge is the same 8B model that wrote the answers, scored against labels from a larger model. A stronger judge (for example the Gemini provider) may do better; that has not been measured.
- The fix-first ranking has no ground truth: section 6 measures stability and the difference from volume, not whether its advice is right.
- Spike detection has only 3 real events to check, and its power figures come from simulation, not from known past spikes.
- The figures check was measured on 10 error answers, and its test labels come from the same annotator that wrote its rules. Its superlative rule caught none of the 4 test cases. Errors where a real number is given the wrong meaning are outside its scope.
- Two more agent failures were seen outside the test set, while building the demo cache: "What do players say about multiplayer?" (No Man's Sky) was answered with general top complaints, because `cluster_complaints` was picked instead of search, and "How has sentiment changed across patches?" (Cyberpunk) added uncited claims about what players praised. They are not in the scored numbers above.
- Three more were seen on 2027-01-02 while taking the README screenshot, also outside the scored numbers:
  - "What should the Fallout 76 team fix first after the latest patch?" called `cluster_complaints` with `order=fix_priority` but no `patch`, so the ranking covered all patches, not the latest one.
  - "What should the Fallout 76 team fix first in the World Pets update?" passed the patch, but the answer reordered the tool's ranking: the tool gave bethesda / new / buy 79.8, fps / settings / runs 72.9, feels / fun / story 71.9, and the answer put fps first and bethesda last. This led to the figures check in section 8, which flags this answer.
  - "Did crash complaints spike after patch 2.5?" (Cyberpunk) reported the figures correctly but ended with an uncited sentence saying the crashes "were not present in earlier patches", although 2.31 had 43 crash complaints.
