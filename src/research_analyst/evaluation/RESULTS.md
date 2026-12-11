<!-- golden-eval:start -->
# Evaluation results

- queries: **3** (each run once; paired comparison `debate` vs `no_debate`)
- generator: Groq `openai/gpt-oss-20b / openai/gpt-oss-120b`; judge: `qwen/qwen3.8-27b`; judge model family differs from the generator in 6/6 runs
- evidence: recorded search + page fixtures (identical across configs)

| metric | no_debate | debate |
|---|---|---|
| fact_fidelity | 1.0 | 1.0 |
| cited_ratio | 0.79 | 0.913 |
| judge_faithfulness | 0.75 | 0.779 |
| judge_completeness | 4.333 | 3.667 |
| judge_clarity | 5 | 5 |
| uncited | 4 | 2 |
| weakly_supported | 0 | 0 |
| judge_unsupported_claims | 0.667 | 0.667 |
| report_words | 1146.333 | 1169.333 |
| tokens_nominal | 15396 | 26920.667 |
| llm_calls_nominal | 11.667 | 14.667 |
| gaps | 16 | 16 |
| debate_rounds | 0 | 2 |
| review_notes | 0 | 0 |
| sources_cited | 9.667 | 7 |

## Paired difference: `debate` − `no_debate`

| metric | mean Δ | other better | other worse | ties | n |
|---|---|---|---|---|---|
| fact_fidelity (↑ better) | 0.0 | 0 | 0 | 3 | 3 |
| cited_ratio (↑ better) | 0.123 | 2 | 1 | 0 | 3 |
| judge_faithfulness (↑ better) | 0.029 | 1 | 1 | 1 | 3 |
| judge_completeness (↑ better) | -0.667 | 0 | 2 | 1 | 3 |
| judge_clarity (↑ better) | 0 | 0 | 0 | 3 | 3 |
| uncited (↓ better) | -2 | 2 | 1 | 0 | 3 |
| weakly_supported (↓ better) | 0 | 0 | 0 | 3 | 3 |
| judge_unsupported_claims (↓ better) | 0 | 0 | 0 | 3 | 3 |

> Small n, single run per query, LLM-extracted evidence: read these as directional, not significant.
<!-- golden-eval:end -->

<!-- judge-stress-test:start -->
## Judge stress test: are deliberately damaged claims caught?

- claims: **57** cited claims from saved runs that both claude-sonnet-5-5 and claude-opus-5-5 rated *supported* (of 150 checked); damaged copies: **183** (number 16, source_swap 57, negation 56, absolute 54)
- damage: number changed in code · cited source swapped in code for an unrelated one from the same report · negation / absolute word added by claude-sonnet-5-5 (edit verified in code)
- caught = rated *partial* or *unsupported*; wrongly flagged = an original rated *partial* or *unsupported*; [95% Wilson interval]
- each judge used the pipeline's grounding-judge prompt, one claim per call; run 2026-12-10 12:05

| judge | damaged caught | number | source swap | negation | absolute | originals wrongly flagged | errors | tokens | cost (USD) |
|---|---|---|---|---|---|---|---|---|---|
| Gemini fast (gemini-3.5-flash-lite) | 91% (166/183) [86–94] | 88% (14/16) | 100% (57/57) | 95% (53/56) | 78% (42/54) | 4% (2/57) [1–12] | 0 | 142,285 | unpriced |
| claude-haiku-5-5 | 97% (178/183) [94–99] | 94% (15/16) | 100% (57/57) | 100% (56/56) | 93% (50/54) | 7% (4/57) [3–17] | 0 | 238,721 | $0.0413 |
| claude-sonnet-5-5 | 98% (179/183) [95–99] | 94% (15/16) | 100% (57/57) | 100% (56/56) | 94% (51/54) | 2% (1/57) [0–9] | 0 | 225,359 | $0.6839 |
| claude-opus-5-5 | 98% (180/183) [95–99] | 94% (15/16) | 100% (57/57) | 100% (56/56) | 96% (52/54) | 0% (0/57) [0–6] | 0 | 232,369 | $1.5239 |

> Cost: Claude at Anthropic list prices per 1M tokens (Snowflake Cortex bills in credits; set LLM_PRICE_PER_1M_TOKENS for your rates); Gemini only if priced there. Building the test set (consensus + edits) cost $1.6128 (+ edits) more. Biases: the clean set is what Sonnet and Opus already agreed on, so their false-flag rates are optimistic; Sonnet wrote the negation/absolute edits.
<!-- judge-stress-test:end -->

<!-- citation-drift:start -->
## Citation drift: deliberately swapped markers

Each cited sentence of a saved report gets one of its [n] markers swapped for another source's number; the detector (grounding/drift.py, token containment against the sentences that cite the same number) should flag it. The report itself stands in for the draft, so the false-flag rate on untouched sentences is a floor.

| report | swaps | caught | untouched sentences flagged |
|---|---|---|---|
| how-close-are-solid-state-batteries-to-commercial-electric-v | 27 | 27 (100%) | 0/27 |
| what-are-the-main-applications-and-risks-of-large-language-m | 39 | 36 (92%) | 0/40 |
| what-does-the-evidence-say-about-the-effect-of-remote-work-o | 29 | 27 (93%) | 0/29 |
| what-is-the-current-state-of-crispr-based-gene-therapies-in- | 23 | 23 (100%) | 0/23 |
| what-progress-has-been-made-in-quantum-error-correction-and- | 36 | 36 (100%) | 0/36 |
| **all** | **154** | **149 (97%)** | **0/155** |
<!-- citation-drift:end -->

<!-- agent-profile:start -->
## Where a report's tokens, calls and time go (per agent)

Mean per report over 15 saved benchmark report(s), from each run's usage_summary. LLM seconds = summed call latency (parallel branches overlap, so it exceeds wall time); '–' = the saved summaries predate per-agent timing.

| agent | calls | prompt tokens | output tokens | thinking tokens | share of tokens | LLM seconds |
|---|---|---|---|---|---|---|
| reader | 9.8 | 10,964 | 1,778 | 0 | 52% | 15.9 |
| writer | 2.0 | 4,511 | 2,322 | 0 | 28% | 18.5 |
| synthesizer | 4.4 | 2,998 | 919 | 0 | 16% | 6.5 |
| searcher | 4.5 | 759 | 79 | 0 | 3% | 6.3 |
| planner | 1.0 | 235 | 175 | 0 | 2% | 1.8 |

Source: the 15 `cost_baseline` reports of `results/cost_latency_20261210-155225.json` (production pipeline without the review loop; fast agents on gemini-3.5-flash-lite, writer on gemini-3.8-flash).
<!-- agent-profile:end -->
<!-- retry-cooldown:start -->
## Retry cooldown for Gemini 503 "high demand"

Measured on the 2026-12-10 cost benchmark (45 runs, `gemini-3.5-flash-lite` on two free-tier keys), old policy: 4 attempts,
an immediate switch to the other key on odd attempts, 8 s x attempt otherwise (about 12-16 s of total wait).

| measurement | value |
|---|---|
| attempts / of them 503 | 422 / 129 (31%) |
| 503 share in the worst minutes | 43-57%, with successes in the same minute (partial overload, not an outage) |
| P(next attempt also 503), retries 1 -> 2 -> 3 -> 4 | 38% -> 40% -> 58% (retries inside the spike) |
| longest spell with >= 50% 503s | ~2 minutes (15:07-15:08) |
| calls that failed after all retries | 7 (each lost one research branch) |

A 503 is the model overloaded for every account, so the second key fails alike: switching keys without waiting does not
help (it still does for a 429, which is per account).  Google's retry strategy (ai.google.dev/gemini-api/docs/troubleshooting
#retry-strategy): exponential backoff from ~1 s, doubling, with jitter, each wait capped at 60 s.  To outlast a ~120 s
spell the waits must add up to at least 120 s: 1 + 2 + 4 + 8 + 16 + 32 + 60 = **123 s over 7 retries = 8 attempts**
(`LLM_MAX_RETRIES=8`, `LLM_BACKOFF_INITIAL_SECONDS=1`, `LLM_BACKOFF_MAX_SECONDS=60`, up to +20% jitter).  A call that still
fails is retried once on the same model through Snowflake when the role may use it (`SNOWFLAKE_FAILOVER`).
<!-- retry-cooldown:end -->

<!-- cost-latency:start -->
## Cost and latency: cheaper settings for the planner, reader and query rewrite

Baseline `cost_baseline`; a change is kept only if rubric completeness (share of each question's must-cover points covered) stays within 0.05 of the baseline and it is cheaper, or faster at both P95 and mean. Cost per report at Gemini list prices (pipeline only, not the evaluation judge), with the schema tokens Snowflake AI_COMPLETE adds removed so both routes count tokens alike. Latency = a report's summed LLM-call time (recorded per call, so cache replays keep it); P95 = 95th percentile.

| config | change | reports | cost / report | vs baseline | P95 latency | mean latency | completeness | Δ completeness | keep? |
|---|---|---|---|---|---|---|---|---|---|
| cost_baseline | – | 15 | $0.0240 | – | 103s | 49s | 0.491 | – | baseline |
| cheap_all | agent_models=planner=gemini-3.1-flash-lite,reader=gemini-3.1-flash-lite,query_rewrite=gemini-3.1-flash-lite | 15 | $0.0242 | +1% | 82s | 68s | 0.478 | -0.013 | **no** |
| cheap_reader | agent_models=reader=gemini-3.1-flash-lite | 15 | $0.0246 | +3% | 94s | 61s | 0.524 | +0.033 | **no** |

Run: 15 golden queries x 3 configs (`--sample-offset 100`), 2026-12-10, result file `results/cost_latency_20261210-155225.json`
(a replay of the live run `cost_latency_20261210-145547.json` with the 7 branches that had failed on 503s filled in).
Routes: `gemini-3.5-flash-lite` on the Gemini API (two free-tier keys); `gemini-3.8-flash` (writer, all configs) and
`gemini-3.1-flash-lite` on Snowflake Cortex (`SNOWFLAKE_MODELS`), because both returned 503 on the Gemini API.

**Result: no change is kept; the baseline settings stay.**

* The cheaper model does make the agents before the writer cheaper: planner + searcher + reader + synthesizer cost
  $0.0119 per report in the baseline and $0.0106 in `cheap_all` (schema tokens removed).
* But 3.1 Flash-Lite keeps more facts (10.9 vs 9.8 reader calls per report, more sources), so the writer -- on the
  far pricier `gemini-3.8-flash` ($3.75 / 1M output) -- writes ~13% longer reports: $0.0121 -> $0.0136.  Net: +1% to +3%.
* Model time is longer on the Snowflake route (mean 68 s / 61 s vs 49 s); the P95 is within noise at 15 reports.
  Live wall-clock P95 of the first run (132 s / 212 s / 62 s) was dominated by 503 backoff waits, not by the models.
* Completeness moved by -0.013 / +0.033, inside the 0.05 band, so quality is not what rules these out.

Where the money is: the writer is ~50-57% of a report's cost (one or two calls, but `gemini-3.8-flash` output).  The next
lever is the writer, not the planner / reader / query rewrite.
<!-- cost-latency:end -->

<!-- final-benchmark:start -->
## Final benchmark: before vs after (identical evidence)

**Before** = the pipeline on `main` before the quote-anchoring work (f113031); **after** = the current pipeline with
its new defaults (citation-drift retry off, Reader allowed up to 4 facts per source and several per passage, fact
wording checked against its quote). Same 15 golden queries × 3 runs per side, same settings (the `cost_baseline`
eval config: no review loop, no grounding judge, LLM query rewrite), the fast agents on `gemini-3.5-flash` and the
writer on `gemini-3.8-flash`, both through Snowflake Cortex.

**Identical evidence.** Both sides replayed one shared set of planner and query-rewrite answers
(`evaluation/frozen_calls.py`), so they ran the same searches; every search, page and PDF came from the shared
fixture store (0 recorded live, 1,565 replayed per side). The sides differ only in how they read, synthesize and
write from the same evidence.

**Judge.** Every report of both sides is scored by the same code and the same judge (`claude-haiku-5-5`). The judge
checks each cited claim against the stored text of the sources it cites, not against the Reader's extracted facts.
95% CIs: bootstrap over queries and their runs; Δ CI: paired by query.

| metric | before [95% CI] | after [95% CI] | Δ (after − before) [95% CI] | |
|---|---|---|---|---|
| Unsupported claim rate ↓ | 2.7% [0.7%, 5.1%] | 2.7% [0.7%, 5.3%] | +0.0 pp [-2.7 pp, +2.9 pp] | no change |
| Quote-verified fact rate ↑ | n/a | 99.0% [97.8%, 100.0%] | n/a | – |
| Mis-attributed citation rate ↓ | 3.2% [2.2%, 4.3%] | 2.8% [1.8%, 3.9%] | -0.4 pp [-1.6 pp, +0.8 pp] | better (within noise) |
| Citation coverage ↑ | 98.4% [96.9%, 99.6%] | 98.5% [97.1%, 99.6%] | +0.1 pp [-1.7 pp, +1.9 pp] | better (within noise) |
| Rubric completeness ↑ | 60.0% [52.2%, 67.0%] | 54.7% [47.3%, 61.7%] | -5.3 pp [-11.2 pp, +0.4 pp] | **worse** (within noise) |
| Cost per report ↓ | $0.0638 [$0.0610, $0.0660] | $0.0725 [$0.0690, $0.0760] | +0.0087 $ [+0.0055 $, +0.0115 $] | **worse** (CI excludes 0) |
| P95 latency ↓ | 60s [35s, 150s] | 66s [38s, 170s] | +7s [-107s, +133s] | **worse** (within noise) |

Reports scored: before 45 (0 failed runs), after 45 (0 failed runs). ↑ / ↓ = higher / lower is better.

Context (means per report, descriptive only, no CIs):

| | before | after |
|---|---|---|
| facts extracted per report | 24.8 | 20.8 |
| references in the final report | 16.9 | 14.9 |
| report length (characters) | 10,854.0 | 9,840.0 |
| LLM calls per report | 22.8 | 22.9 |
| writer calls per report | 1.0 | 1.0 |
| reader tokens per report | 12,349.5 | 16,118.9 |
| writer tokens per report | 3,773.4 | 3,484.5 |
| total tokens per report | 23,992.0 | 27,125.4 |
| cited sentences flagged as drifted (%) | 0.0 | 21.2 |
| facts whose content was replaced by its quote | 0.0 | 0.7 |

**Worse after the change:** cost per report (+$0.0087, about +14%; CI excludes 0). The Writer now runs once, as on
`main`, so the extra cost is the Reader: its prompts carry passage ids and its answers carry verbatim quotes
(16.1k versus 12.3k Reader tokens per report). Rubric completeness (−5.3 pp) and P95 latency (+7 s) are also lower /
higher, but both CIs include 0.

**Not demonstrated either way:** unsupported claim rate, mis-attributed citation rate and citation coverage moved by
less than their CIs. None of the quality metrics shows an improvement whose CI excludes 0.

**Reading the completeness gap.** With identical evidence, the previous after-pipeline was 7.2 pp below `main`
(CI excludes 0; section "Identical evidence: main vs the previous after-pipeline"), so that drop was not caused by different evidence. The Reader changes recovered part
of it: facts per report rose from 19.1 to 20.8 (`main`: 24.8) and the remaining gap is within noise. The Reader still
proposes fewer facts per call than `main`'s Reader (2.0 versus 2.4); almost none are discarded (99.0% of quotes
verify), so the remaining shortfall is how many facts the model chooses to extract when each needs a quote.

**Limits of this measurement.**
- *Quote-verified rate:* no before value, because `main`'s Reader produces no quotes.
- *Unsupported claim rate:* the judge sees the passages the pipeline stored for each cited source (a few hundred
  characters each), not the full pages, so a claim backed elsewhere on the page can be judged unsupported.
- *Mis-attributed citation rate:* a lexical (BM25 term-overlap) heuristic; no judge.
- *Latency:* both sides ran at the same time against Snowflake and shared its load. The before side runs through a
  polling Snowflake shim, the after side through the pipeline's own client.
- *Cost:* list prices applied to Snowflake's token counts.
- *Judge:* one LLM judge with no human calibration.

Raw records: `results/final_before_20261211-same-evidence.jsonl`, `results/final_after_20261211-same-evidence.jsonl`.
Scores per report: `results/final_after_20261211-same-evidence_scored.json`.
<!-- final-benchmark:end -->
<!-- drift-retry-ablation:start -->
## Ablation: citation-drift retry on vs off

This is an ablation of the Writer's citation-drift retry on the current pipeline (49844f3).
- **with retry:** the "after" records of the final benchmark.
- **no retry:** the same 15 queries × 3 runs with the retry disabled (then an evaluation-side patch, now the
  `WRITER_DRIFT_RETRY` setting, off by default). Drift is still checked on the final report, but it never triggers
  the Writer's retry.

The no-retry run replayed every LLM call from the cache of the first run, with 0 misses and 0 new fixtures:
planner, searches, Reader, Synthesizer and the Writer's first attempt. Each no-retry report is therefore exactly the
Writer's first attempt from the with-retry run, built on identical evidence, so the comparison isolates the retry.

Both sides were scored by one judge (`claude-haiku-5-5`). 95% CIs come from a bootstrap over queries and their runs,
and the Δ CI is paired by query. Latency is not reported, because the replayed run's wall time is not real latency.


Re-scored on 2026-12-11 with the fixed judge (claims checked against the cited sources' text, not the Reader's facts).

| metric | with retry [95% CI] | no retry [95% CI] | Δ (no retry − with retry) [95% CI] | |
|---|---|---|---|---|
| Unsupported claim rate ↓ | 1.6% [0.0%, 3.8%] | 2.4% [0.2%, 5.6%] | +0.9 pp [-1.1 pp, +3.3 pp] | **worse** (within noise) |
| Quote-verified fact rate ↑ | 99.6% [98.8%, 100.0%] | 99.6% [98.8%, 100.0%] | +0.0 pp [-0.5 pp, +0.4 pp] | no change |
| Mis-attributed citation rate ↓ | 2.9% [1.5%, 4.4%] | 3.0% [1.6%, 4.4%] | +0.1 pp [-1.1 pp, +1.3 pp] | **worse** (within noise) |
| Citation coverage ↑ | 94.6% [91.7%, 97.0%] | 98.2% [96.4%, 99.5%] | +3.6 pp [+0.7 pp, +6.5 pp] | better (CI excludes 0) |
| Rubric completeness ↑ | 52.8% [45.6%, 60.1%] | 51.0% [44.3%, 58.1%] | -1.8 pp [-7.0 pp, +3.3 pp] | **worse** (within noise) |
| Cost per report ↓ | $0.0788 [$0.0750, $0.0830] | $0.0698 [$0.0660, $0.0730] | -0.0090 $ [-0.0113 $, -0.0068 $] | better (CI excludes 0) |
| P95 latency ↓ | not measured (cache replay) | | | |

Reports scored: with retry 45 (0 failed runs), no retry 45 (0 failed runs). ↑ / ↓ = higher / lower is better.

Context (means per report, descriptive only, no CIs):

| | with retry | no retry |
|---|---|---|
| facts extracted per report | 19.1 | 19.1 |
| references in the final report | 15.0 | 15.0 |
| report length (characters) | 10,881.9 | 9,841.4 |
| LLM calls per report | 24.3 | 23.3 |
| writer calls per report | 2.0 | 1.0 |
| reader tokens per report | 15,708.1 | 15,708.1 |
| writer tokens per report | 8,980.0 | 3,437.7 |
| total tokens per report | 32,068.3 | 26,526.1 |
| cited sentences flagged as drifted (%) | 10.1 | 20.2 |
| facts whose content was replaced by its quote | 0.0 | 0.0 |

**What the retry buys:** citation drift falls by half. Drift means sentences whose `[n]` no longer matches what that
source supported in the draft.

| | with retry | no retry |
|---|---|---|
| cited sentences flagged as drifted (pooled) | 10.2% | 20.0% |
| reports with any drift | 42 / 45 | 45 / 45 |

These drift figures come from the same lexical check that triggers the retry. They are descriptive and have no CIs.

**What the retry costs:**
- **Cost per report:** +$0.0090 (+13%; CI excludes 0), because the Writer runs twice.
- **Citation coverage:** −3.6 pp (CI excludes 0). A plausible reason, not verified: the retry message tells the
  Writer to keep each `[n]` on its claim or drop it, which leaves some sentences uncited.
- **Other metrics:** completeness, unsupported claims and mis-attributed citations do not change beyond noise.

**Against `main`:** the next section compares `main` with the no-retry run. Without the retry, the branch's citation
coverage and cost are back within noise of `main`. Rubric completeness is still lower (−12.1 pp; CI excludes 0), so
the completeness drop in the final benchmark does not come from the drift retry.
<!-- drift-retry-ablation:end -->
<!-- drift-retry-vs-main:start -->
## main vs the pipeline without the drift retry (2026-12-10 records)

This compares the final benchmark's "before" records (`main`, f113031) with the no-retry run of the drift-retry ablation, with every
metric scored again by the same judge. It answers one question: once the drift retry is removed, which of the
branch's regressions remain?

95% CIs come from a bootstrap over queries and their runs; the Δ CI is paired by query. Latency is not reported,
because the no-retry run was a cache replay.

Re-scored on 2026-12-11 with the fixed judge (claims checked against the cited sources' text).

| metric | main [95% CI] | no retry [95% CI] | Δ (no retry − main) [95% CI] | |
|---|---|---|---|---|
| Unsupported claim rate ↓ | 3.3% [1.3%, 5.6%] | 2.4% [0.2%, 5.6%] | -0.9 pp [-4.0 pp, +2.9 pp] | better (within noise) |
| Quote-verified fact rate ↑ | n/a | 99.6% [98.8%, 100.0%] | n/a | – |
| Mis-attributed citation rate ↓ | 4.1% [2.8%, 5.6%] | 3.0% [1.6%, 4.4%] | -1.1 pp [-2.2 pp, +0.1 pp] | better (within noise) |
| Citation coverage ↑ | 98.9% [97.8%, 99.7%] | 98.2% [96.4%, 99.5%] | -0.7 pp [-2.7 pp, +1.2 pp] | **worse** (within noise) |
| Rubric completeness ↑ | 63.2% [53.4%, 73.0%] | 51.0% [44.3%, 58.1%] | -12.1 pp [-22.3 pp, -3.0 pp] | **worse** (CI excludes 0) |
| Cost per report ↓ | $0.0662 [$0.0640, $0.0680] | $0.0698 [$0.0660, $0.0730] | +0.0036 $ [-0.0010 $, +0.0078 $] | **worse** (within noise) |
| P95 latency ↓ | not measured (cache replay) | | | |

Reports scored: main 45 (0 failed runs), no retry 45 (0 failed runs). ↑ / ↓ = higher / lower is better.

Context (means per report, descriptive only, no CIs):

| | main | no retry |
|---|---|---|
| facts extracted per report | 26.5 | 19.1 |
| references in the final report | 18.0 | 15.0 |
| report length (characters) | 10,938.6 | 9,841.4 |
| LLM calls per report | 23.2 | 23.3 |
| writer calls per report | 1.0 | 1.0 |
| reader tokens per report | 13,044.8 | 15,708.1 |
| writer tokens per report | 3,838.5 | 3,437.7 |
| total tokens per report | 24,848.3 | 26,526.1 |
| cited sentences flagged as drifted (%) | 0.0 | 20.2 |
| facts whose content was replaced by its quote | 0.0 | 0.0 |
<!-- drift-retry-vs-main:end -->
<!-- drift-false-alarms:start -->
## Citation-drift detector: false alarms

Random samples of 120 of the 987 FLAGGED (sentence, cited source) pairs and, as a control, 120 of the 3899 cited pairs the detector did NOT flag, from 90 benchmark reports written without the drift retry (`final_after_20261211-same-evidence.jsonl`, `final_after_no_drift_retry_20261210-1752.jsonl`). Each pair was judged by `claude-haiku-5-5` against the text of the cited source (the detector itself compares with the draft, not the source). A flag on a sentence that its source supports is a false alarm: the Writer reworded a backed claim. 95% CIs: Wilson.

| judge verdict | flagged pairs [95% CI] | not flagged (control) [95% CI] |
|---|---|---|
| supported by the cited source | 25.8% [18.8%, 34.3%] | 47.5% [38.8%, 56.4%] |
| partly supported | 61.7% [52.7%, 69.9%] | 45.0% [36.4%, 53.9%] |
| not supported | 12.5% [7.7%, 19.6%] | 7.5% [4.0%, 13.6%] |

False-alarm rate (flagged but supported): **25.8% [18.8%, 34.3%]**. Judged 120 flagged and 120 control pairs (seed 0).
<!-- drift-false-alarms:end -->

<!-- reader-and-retry-fixes:start -->
## This round's fixes on identical evidence: previous settings vs new defaults

The effect of this round's pipeline changes, on identical evidence: **previous settings** = the previous
after-pipeline (drift retry on, the Reader's old prompt, no fact-wording check), reproduced from cache;
**new defaults** = the current pipeline (retry off by default, the Reader may extract up to 4 facts per source and
several per passage, a fact whose wording shares < 40% of its terms with its quote is replaced by the quote). Both
replay the same plans and fixtures. Latency is not comparable (the first side is a cache replay) and is not reported.
Same judge; 95% CIs from a bootstrap over queries and runs, Δ CI paired by query.

| metric | previous settings [95% CI] | new defaults [95% CI] | Δ (new defaults − previous settings) [95% CI] | |
|---|---|---|---|---|
| Unsupported claim rate ↓ | 1.6% [0.0%, 3.8%] | 2.7% [0.7%, 5.3%] | +1.1 pp [-1.3 pp, +4.0 pp] | **worse** (within noise) |
| Quote-verified fact rate ↑ | 99.6% [98.8%, 100.0%] | 99.0% [97.8%, 100.0%] | -0.6 pp [-1.8 pp, +0.2 pp] | **worse** (within noise) |
| Mis-attributed citation rate ↓ | 2.9% [1.5%, 4.4%] | 2.8% [1.8%, 3.9%] | -0.1 pp [-1.5 pp, +1.1 pp] | better (within noise) |
| Citation coverage ↑ | 94.6% [91.7%, 97.0%] | 98.5% [97.1%, 99.6%] | +3.9 pp [+0.9 pp, +7.0 pp] | better (CI excludes 0) |
| Rubric completeness ↑ | 52.8% [45.6%, 60.1%] | 54.7% [47.3%, 61.7%] | +1.9 pp [-3.4 pp, +7.8 pp] | better (within noise) |
| Cost per report ↓ | $0.0788 [$0.0750, $0.0830] | $0.0725 [$0.0690, $0.0760] | -0.0064 $ [-0.0091 $, -0.0035 $] | better (CI excludes 0) |
| P95 latency ↓ | not measured (one side is a cache replay) | | | |

Reports scored: previous settings 45 (0 failed runs), new defaults 45 (0 failed runs). ↑ / ↓ = higher / lower is better.

Context (means per report, descriptive only, no CIs):

| | previous settings | new defaults |
|---|---|---|
| facts extracted per report | 19.1 | 20.8 |
| references in the final report | 15.0 | 14.9 |
| report length (characters) | 10,881.9 | 9,840.0 |
| LLM calls per report | 24.3 | 22.9 |
| writer calls per report | 2.0 | 1.0 |
| reader tokens per report | 15,708.1 | 16,118.9 |
| writer tokens per report | 8,980.0 | 3,484.5 |
| total tokens per report | 32,068.3 | 27,125.4 |
| cited sentences flagged as drifted (%) | 10.1 | 21.2 |
| facts whose content was replaced by its quote | 0.0 | 0.7 |

- **Better, CI excludes 0:** citation coverage (+3.9 pp) and cost (−$0.0064 per report), both from the Writer no
  longer retrying on drift.
- **Within noise:** completeness +1.9 pp, from 19.1 to 20.8 facts per report. The Reader prompt change raised facts
  per call from 1.7 to 2.0, which is not enough to close the gap to `main` (2.4).
- **Fact-wording check:** 0.7 facts per report (about 3%) had their wording replaced by their quote.
- **Drift without the retry:** 21.2% of cited sentences are flagged (10.1% with the retry). The drift false-alarm study
  shows what those flags are worth.
<!-- reader-and-retry-fixes:end -->

<!-- same-evidence-previous:start -->
## Identical evidence: main vs the previous after-pipeline

Was the completeness drop of the first final benchmark (2026-12-10) caused by the pipeline, or by the two
sides searching differently? This compares `main` with the **previous** after-pipeline (49844f3: drift retry on,
the Reader's old prompt, no fact-wording check) on **identical evidence**: both replay the same planner and
query-rewrite answers and the same fixture store.

The previous after-pipeline's records were reproduced exactly from the LLM cache of the first benchmark (all 45
reports identical, 0 cache misses) while recording its plans; the before side then replayed those plans. Latency is
not reported, because the after side was a cache replay. Same judge (`claude-haiku-5-5`, cited source text); 95% CIs
from a bootstrap over queries and runs, Δ CI paired by query.

| metric | main [95% CI] | previous after [95% CI] | Δ (previous after − main) [95% CI] | |
|---|---|---|---|---|
| Unsupported claim rate ↓ | 2.7% [0.7%, 5.1%] | 1.6% [0.0%, 3.8%] | -1.1 pp [-3.8 pp, +1.3 pp] | better (within noise) |
| Quote-verified fact rate ↑ | n/a | 99.6% [98.8%, 100.0%] | n/a | – |
| Mis-attributed citation rate ↓ | 3.2% [2.2%, 4.3%] | 2.9% [1.5%, 4.4%] | -0.3 pp [-1.6 pp, +1.0 pp] | better (within noise) |
| Citation coverage ↑ | 98.4% [96.9%, 99.6%] | 94.6% [91.7%, 97.0%] | -3.8 pp [-7.1 pp, -0.8 pp] | **worse** (CI excludes 0) |
| Rubric completeness ↑ | 60.0% [52.2%, 67.0%] | 52.8% [45.6%, 60.1%] | -7.2 pp [-13.6 pp, -1.2 pp] | **worse** (CI excludes 0) |
| Cost per report ↓ | $0.0638 [$0.0610, $0.0660] | $0.0788 [$0.0750, $0.0830] | +0.0150 $ [+0.0113 $, +0.0184 $] | **worse** (CI excludes 0) |
| P95 latency ↓ | not measured (one side is a cache replay) | | | |

Reports scored: main 45 (0 failed runs), previous after 45 (0 failed runs). ↑ / ↓ = higher / lower is better.

Context (means per report, descriptive only, no CIs):

| | main | previous after |
|---|---|---|
| facts extracted per report | 24.8 | 19.1 |
| references in the final report | 16.9 | 15.0 |
| report length (characters) | 10,854.0 | 10,881.9 |
| LLM calls per report | 22.8 | 24.3 |
| writer calls per report | 1.0 | 2.0 |
| reader tokens per report | 12,349.5 | 15,708.1 |
| writer tokens per report | 3,773.4 | 8,980.0 |
| total tokens per report | 23,992.0 | 32,068.3 |
| cited sentences flagged as drifted (%) | 0.0 | 10.1 |
| facts whose content was replaced by its quote | 0.0 | 0.0 |

**The drop is real, not an evidence artefact.** On identical evidence the previous after-pipeline is still 7.2 pp
below `main` on rubric completeness (CI excludes 0), with fewer facts per report (19.1 versus 24.8). Citation
coverage (−3.8 pp) and cost (+$0.0150) are worse too; both were traced to the drift retry by the drift-retry ablation.
<!-- same-evidence-previous:end -->
<!-- final-benchmark-2026-12-10:start -->
## Earlier final benchmark (2026-12-10), re-scored with the fixed judge

The first final benchmark (2026-12-10): `main` (f113031) versus the after-pipeline of that day (49844f3: drift
retry on, the Reader's first quote-anchored prompt). Same 15 golden queries × 3 runs and settings as the final benchmark, but the
two sides sampled their own plans and search queries, so they did **not** see identical evidence (before: 582
searches/pages recorded live, 990 replayed; after: 371 recorded, 1,194 replayed). The "Final benchmark"
section replaces it.

Re-scored on 2026-12-11 with the fixed judge, which checks each cited claim against the stored text of its cited
sources instead of the Reader's extracted facts (the old judge was circular: a fact that misstated its source made
the claim look supported). With the old judge the unsupported claim rates were 0.7% (before) and 0.2% (after); the
fixed judge is stricter. 95% CIs: bootstrap over queries and runs, Δ CI paired by query.

| metric | before [95% CI] | after [95% CI] | Δ (after − before) [95% CI] | |
|---|---|---|---|---|
| Unsupported claim rate ↓ | 3.3% [1.3%, 5.6%] | 1.6% [0.0%, 3.8%] | -1.8 pp [-4.4 pp, +1.1 pp] | better (within noise) |
| Quote-verified fact rate ↑ | n/a | 99.6% [98.8%, 100.0%] | n/a | – |
| Mis-attributed citation rate ↓ | 4.1% [2.8%, 5.6%] | 2.9% [1.5%, 4.4%] | -1.2 pp [-2.5 pp, +0.2 pp] | better (within noise) |
| Citation coverage ↑ | 98.9% [97.8%, 99.7%] | 94.6% [91.7%, 97.0%] | -4.3 pp [-7.4 pp, -1.4 pp] | **worse** (CI excludes 0) |
| Rubric completeness ↑ | 63.2% [53.4%, 73.0%] | 52.8% [45.6%, 60.1%] | -10.4 pp [-19.5 pp, -1.6 pp] | **worse** (CI excludes 0) |
| Cost per report ↓ | $0.0662 [$0.0640, $0.0680] | $0.0788 [$0.0750, $0.0830] | +0.0126 $ [+0.0078 $, +0.0171 $] | **worse** (CI excludes 0) |
| P95 latency ↓ | 80s [66s, 180s] | 97s [68s, 102s] | +17s [-99s, +32s] | **worse** (within noise) |

Reports scored: before 45 (0 failed runs), after 45 (0 failed runs). ↑ / ↓ = higher / lower is better.

Context (means per report, descriptive only, no CIs):

| | before | after |
|---|---|---|
| facts extracted per report | 26.5 | 19.1 |
| references in the final report | 18.0 | 15.0 |
| report length (characters) | 10,938.6 | 10,881.9 |
| LLM calls per report | 23.2 | 24.3 |
| writer calls per report | 1.0 | 2.0 |
| reader tokens per report | 13,044.8 | 15,708.1 |
| writer tokens per report | 3,838.5 | 8,980.0 |
| total tokens per report | 24,848.3 | 32,068.3 |
| cited sentences flagged as drifted (%) | 0.0 | 10.1 |
| facts whose content was replaced by its quote | 0.0 | 0.0 |

**Worse after the change:** citation coverage (−4.3 pp), rubric completeness (−10.4 pp) and cost per report
(+$0.0126, about +19%); each CI excludes 0. The drift-retry ablation traces the coverage and cost changes to
the Writer's citation-drift retry. The identical-evidence comparison shows that the completeness drop was not
caused by the different evidence.

Raw records: `results/final_before_20261210-1752.jsonl` and `results/final_after_20261210-1752.jsonl`. Scores per
report: `results/final_after_20261210-1752_scored.json`.
<!-- final-benchmark-2026-12-10:end -->
