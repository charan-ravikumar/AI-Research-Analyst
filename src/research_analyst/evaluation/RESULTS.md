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
## Final benchmark: before vs after

**Before** = the pipeline on `main` (f113031); **after** = the current pipeline (49844f3). Same 15 golden queries x 3 runs per side, same settings (the `cost_baseline` eval config: no review loop, no grounding judge, LLM query rewrite), the fast agents on `gemini-3.5-flash` and the writer on `gemini-3.8-flash`, both through Snowflake Cortex; one shared search / page fixture store. Every report of both sides is scored by the same code and the same judge (`claude-haiku-5-5`). 95% CIs: bootstrap over queries and their runs; Δ CI: paired by query.

| metric | before [95% CI] | after [95% CI] | Δ (after − before) [95% CI] | |
|---|---|---|---|---|
| Unsupported claim rate ↓ | 0.7% [0.0%, 1.8%] | 0.2% [0.0%, 0.9%] | -0.4 pp [-1.6 pp, +0.4 pp] | better (within noise) |
| Quote-verified fact rate ↑ | n/a | 99.6% [98.8%, 100.0%] | n/a | – |
| Mis-attributed citation rate ↓ | 4.1% [2.8%, 5.6%] | 2.9% [1.5%, 4.4%] | -1.2 pp [-2.5 pp, +0.2 pp] | better (within noise) |
| Citation coverage ↑ | 98.9% [97.8%, 99.7%] | 94.6% [91.7%, 97.0%] | -4.3 pp [-7.4 pp, -1.4 pp] | **worse** (CI excludes 0) |
| Rubric completeness ↑ | 64.4% [54.6%, 73.9%] | 52.8% [45.6%, 60.3%] | -11.6 pp [-19.8 pp, -4.1 pp] | **worse** (CI excludes 0) |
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

**Worse after the change:** citation coverage (−4.3 pp), rubric completeness (−11.6 pp) and cost per report
(+$0.0126, about +19%). The 95% CI of each difference excludes 0. P95 latency is also higher (+17 s), but its CI
includes 0. Unsupported claim rate and mis-attributed citation rate are lower, but both CIs include 0, so neither
is a demonstrated improvement.

**Likely causes.** These come from the context table. The drift-retry ablation below tests the retry on its own;
the other causes are not tested.
- *Cost:* the writer now runs twice on almost every report (2.0 calls versus 1.0). The second call is the
  citation-drift retry, and the writer's tokens rose from 3.8k to 9.0k. The ablation confirms it: without the retry,
  cost is within noise of `main`. Reader tokens rose by about 20%: the
  prompts now carry passage ids and the answers carry verbatim quotes.
- *Completeness:* the quote-anchored Reader extracts fewer facts (19.1 versus 26.5 per report), and reports cite
  fewer sources (15 versus 18). Almost all of its quotes verify (99.6%), so the drop is not caused by facts being
  discarded. The Reader proposes fewer facts in the first place, and the writer has less evidence to cover the
  rubric points with.
- *Citation coverage:* explained by the citation-drift retry. With the retry turned off, coverage is back within
  noise of `main` (see the drift-retry ablation below).

**Limits of this measurement.**
- *Quote-verified rate:* has no before value, because main's Reader produces no quotes.
- *Unsupported claim rate:* the judge compares up to 10 cited claims per report with the facts extracted from
  their cited sources. It does not compare them with the full pages.
- *Mis-attributed citation rate:* a lexical (BM25 term-overlap) heuristic. No judge is involved.
- *Same search inputs, not the same searches:* both sides read searches and pages through one shared fixture store,
  but the LLM writes its own search queries, so most searches were new and were recorded live once:
  - before: 582 recorded, 990 replayed;
  - after: 371 recorded, 1,194 replayed.
  The two sides therefore did not see identical evidence.
- *Latency:* both sides ran at the same time against Snowflake, so they shared its load.
- *Cost:* list prices applied to Snowflake's token counts, which include the response schema as prompt tokens on
  both sides.
- *Judge:* a single judge with no human calibration.
- *Commits:* the after side is 49844f3, plus the uncommitted evaluation code, which does not touch the pipeline.

Raw records: `results/final_before_20261210-1752.jsonl` and `results/final_after_20261210-1752.jsonl`. Scores per
report: `results/final_after_20261210-1752_scored.json`.
<!-- final-benchmark:end -->
<!-- drift-retry-ablation:start -->
## Ablation: citation-drift retry on vs off

This is an ablation of the Writer's citation-drift retry on the current pipeline (49844f3).
- **with retry:** the "after" records of the final benchmark.
- **no retry:** the same 15 queries × 3 runs with `final_benchmark after --no-drift-retry`. Drift is still checked
  on the final report, but it never triggers the Writer's retry. No pipeline code changed.

The no-retry run replayed every LLM call from the cache of the first run, with 0 misses and 0 new fixtures:
planner, searches, Reader, Synthesizer and the Writer's first attempt. Each no-retry report is therefore exactly the
Writer's first attempt from the with-retry run, built on identical evidence, so the comparison isolates the retry.

Both sides were scored by one judge (`claude-haiku-5-5`). 95% CIs come from a bootstrap over queries and their runs,
and the Δ CI is paired by query. Latency is not reported, because the replayed run's wall time is not real latency.

| metric | with retry [95% CI] | no retry [95% CI] | Δ (no retry − with retry) [95% CI] | |
|---|---|---|---|---|
| Unsupported claim rate ↓ | 0.2% [0.0%, 0.9%] | 0.4% [0.0%, 1.8%] | +0.2 pp [-0.9 pp, +1.8 pp] | **worse** (within noise) |
| Quote-verified fact rate ↑ | 99.6% [98.8%, 100.0%] | 99.6% [98.8%, 100.0%] | +0.0 pp [-0.5 pp, +0.4 pp] | no change |
| Mis-attributed citation rate ↓ | 2.9% [1.5%, 4.4%] | 3.0% [1.6%, 4.4%] | +0.1 pp [-1.1 pp, +1.3 pp] | **worse** (within noise) |
| Citation coverage ↑ | 94.6% [91.7%, 97.0%] | 98.2% [96.4%, 99.5%] | +3.6 pp [+0.7 pp, +6.5 pp] | better (CI excludes 0) |
| Rubric completeness ↑ | 52.8% [45.6%, 60.3%] | 55.2% [47.3%, 63.1%] | +2.4 pp [-3.0 pp, +8.4 pp] | better (within noise) |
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
coverage and cost are back within noise of `main`. Rubric completeness is still lower (−9.2 pp; CI excludes 0), so
the completeness drop in the final benchmark does not come from the drift retry.
<!-- drift-retry-ablation:end -->
<!-- drift-retry-vs-main:start -->
## main vs the current pipeline without the drift retry

This compares the final benchmark's "before" records (`main`, f113031) with the no-retry run above, with every
metric scored again by the same judge. It answers one question: once the drift retry is removed, which of the
branch's regressions remain?

95% CIs come from a bootstrap over queries and their runs; the Δ CI is paired by query. Latency is not reported,
because the no-retry run was a cache replay.

| metric | main [95% CI] | no retry [95% CI] | Δ (no retry − main) [95% CI] | |
|---|---|---|---|---|
| Unsupported claim rate ↓ | 0.7% [0.0%, 1.8%] | 0.4% [0.0%, 1.8%] | -0.2 pp [-1.6 pp, +1.3 pp] | better (within noise) |
| Quote-verified fact rate ↑ | n/a | 99.6% [98.8%, 100.0%] | n/a | – |
| Mis-attributed citation rate ↓ | 4.1% [2.8%, 5.6%] | 3.0% [1.6%, 4.4%] | -1.1 pp [-2.2 pp, +0.1 pp] | better (within noise) |
| Citation coverage ↑ | 98.9% [97.8%, 99.7%] | 98.2% [96.4%, 99.5%] | -0.7 pp [-2.7 pp, +1.2 pp] | **worse** (within noise) |
| Rubric completeness ↑ | 64.4% [54.6%, 73.9%] | 55.2% [47.3%, 63.1%] | -9.2 pp [-17.8 pp, -1.6 pp] | **worse** (CI excludes 0) |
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
<!-- drift-retry-vs-main:end -->
