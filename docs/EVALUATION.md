# Evaluation: details and history

The headline results are in the [README](../README.md#results). This page holds the full before/after comparison, the definitions of the metrics and the
earlier results. Everything measured is also in [RESULTS.md](../src/research_analyst/evaluation/RESULTS.md).

Commit IDs changed on 27 December 2026, when the history was cleaned up. The saved results keep the IDs from the time of
each run: `caa57ea` is now `28bd467`, `cfed610` is now `810fc56`, and `7e20d6b` is now `be7d27f`. The code is the same.

## Results (before / after)

The final benchmark ([RESULTS.md](../src/research_analyst/evaluation/RESULTS.md), section "Final benchmark: before vs
after (identical evidence)") compares two versions of the pipeline:
- **before:** the pipeline on `main` before the quote-anchoring work (28bd467);
- **after:** the current pipeline with its defaults (810fc56): quote-anchored facts with a fact-wording check,
  citation drift measured but the drift retry off, per-stage checkpointing.

Both sides ran the same 15 golden queries, 3 times each, with the same settings and models (`gemini-3.5-flash` for
the fast agents, `gemini-3.8-flash` for the writer, both through Snowflake Cortex; no review loop). They also used
**identical evidence**: both replayed one shared set of plans and rewritten search queries, so they ran the same
searches and read the same pages from recorded fixtures. One judge (`claude-haiku-5-5`) scored every report, checking
each cited claim against the text of its cited sources. Ranges are 95% bootstrap CIs; Δ is paired by query.

| metric | before [95% CI] | after [95% CI] | Δ (after − before) [95% CI] | |
|---|---|---|---|---|
| Unsupported claim rate ↓ | 2.7% [0.7%, 5.1%] | 2.7% [0.7%, 5.3%] | +0.0 pp [-2.7 pp, +2.9 pp] | no change |
| Quote-verified fact rate ↑ | n/a | 99.0% [97.8%, 100.0%] | n/a | – |
| Mis-attributed citation rate ↓ | 3.2% [2.2%, 4.3%] | 2.8% [1.8%, 3.9%] | -0.4 pp [-1.6 pp, +0.8 pp] | better (within noise) |
| Citation coverage ↑ | 98.4% [96.9%, 99.6%] | 98.5% [97.1%, 99.6%] | +0.1 pp [-1.7 pp, +1.9 pp] | better (within noise) |
| Rubric completeness ↑ | 60.0% [52.2%, 67.0%] | 54.7% [47.3%, 61.7%] | -5.3 pp [-11.2 pp, +0.4 pp] | **worse** (within noise) |
| Cost per report ↓ | $0.0638 [$0.0610, $0.0660] | $0.0725 [$0.0690, $0.0760] | +0.0087 $ [+0.0055 $, +0.0115 $] | **worse** (CI excludes 0) |
| P95 latency ↓ | 60s [35s, 150s] | 66s [38s, 170s] | +7s [-107s, +133s] | **worse** (within noise) |

- **Worse, CI excludes 0:** cost per report, +14%. The Writer runs once, as before; the extra tokens are the
  Reader's passage ids and verbatim quotes (16.1k versus 12.3k Reader tokens per report).
- **Worse, within noise:** rubric completeness (−5.3 pp) and P95 latency.
- **No demonstrated improvement:** unsupported claims, mis-attributed citations and citation coverage moved by
  less than their CIs. The quote-anchored pipeline has not been shown to make reports more faithful on this set.

How the numbers got here (all in RESULTS.md):
- **The earlier completeness drop was real.** On identical evidence, the previous version of the branch was 7.2 pp
  below `main` (CI excludes 0), so the drop was not caused by the two sides searching differently.
- **The Reader fix recovered part of it.** Letting the Reader take several facts from one passage (up to 4 per
  source) raised facts per report from 19.1 to 20.8 (`main`: 24.8); the gap to `main` is now within noise but not
  closed.
- **The drift retry is off by default.** It halved drift, but cost +$0.0090 per report and −3.6 pp citation
  coverage (both CIs exclude 0). A Haiku check of flagged sentences against their sources found that 26% of flags
  were on sentences the source supports (false alarms), against 48% of unflagged sentences; only 12.5% of flags were
  clearly unsupported. Turning the retry off recovered the coverage and most of the cost.

## What is measured and what is not

**Measured** (definitions in [`final_benchmark.py`](../src/research_analyst/evaluation/final_benchmark.py)):
- **Unsupported claim rate:** the share of judged cited claims, up to 10 per report, that the judge rates
  unsupported by the stored text of their cited sources (not by the Reader's extracted facts, which would make the
  check circular).
- **Quote-verified fact rate:** the share of Reader facts whose verbatim quote is found in the passage the fact
  names.
- **Mis-attributed citation rate:** the share of (claim, cited source) pairs where the cited source barely matches
  the claim's terms but another cited source matches them strongly. This is a lexical BM25 heuristic, not a judge.
- **Citation coverage:** the share of claim-section sentences that carry a citation marker.
- **Rubric completeness:** the share of each question's 4–6 must-cover points that the judge finds in the report.
- **Cost:** list prices applied to the token counts.
- **P95 latency:** the 95th percentile of wall time per report.

**Not measured:**
- **Truth.** The judge checks claims against the passages the pipeline stored for each cited source (a few hundred
  characters each), not the full pages or the live web. Neither the judge nor the rubric has been calibrated against
  human labels.
- **Quote-verified rate before the change.** The old Reader produced no quotes, so there is no before value.
- **Latency in isolation.** Both sides ran at the same time against Snowflake, so they shared its load.
- **The app's default setup:** `gemini-3.5-flash-lite` on the Gemini API, the grounding judge on, and ReAct mode.
  The benchmark ran none of these.

## Historical: cost and speed on the earlier Groq setup

**Historical, not comparable with the results above.** These are five sample reports, one run each, from the
earlier Groq setup: free-tier `openai/gpt-oss-20b` for reading and `-120b` for everything else, with the default
settings of the time. They predate the move to Gemini.

| Report | Time | Tokens | LLM calls | Sources cited | Claims cited (final report) | Coverage warnings |
|---|---|---|---|---|---|---|
| LLMs in healthcare | 2:35 | 24,312 | 22 | 20 (7 arXiv) | 40/44 (91%) | 0 |
| Solid-state batteries and EVs | 1:28 | 20,769 | 21 | 12 (2 arXiv) | 27/30 (90%) | 0 |
| CRISPR gene therapies | 2:11 | 20,968 | 22 | 12 (0 arXiv) | 23/28 (82%) | 0 |
| Remote work and productivity | 2:22 | 21,547 | 21 | 13 (0 arXiv) | 29/32 (91%) | 0 |
| Quantum error correction | 2:16 | 24,226 | 22 | 17 (8 arXiv) | 36/41 (88%) | 0 |
| **Median / mean** | **2:16** (median) | **21,547** (median) | **22** (median) | | **88%** (mean) | |

On those free tiers the cost was $0. Most of the time went to search and to the free tier's limit of 8,000 tokens
per minute, not to compute. Set `LLM_PRICE_PER_1M_TOKENS` to see a paid-rate estimate in the UI.
"Claims cited" counts sentences in the Executive Summary, Key Findings and Detailed Analysis that carry a citation
marker in the **final report** (the disclosure sections are legitimately uncited). It measures coverage of
citations, **not** that the claims are true.

## Running the evaluation

The before/after table above comes from `python -m research_analyst.evaluation.final_benchmark`, with the before
side produced by `scripts/final_benchmark_before.py`; both share planner and query-rewrite answers through
`evaluation/frozen_calls.py`. The drift false-alarm study is `python -m
research_analyst.evaluation.drift_false_alarms`. Other measurements are in
[RESULTS.md](../src/research_analyst/evaluation/RESULTS.md): judge stress test, citation drift, cost and latency, and
retry cooldown.

`uv run python -m research_analyst.evaluation.run_eval --queries 3 --configs no_debate,debate` records web search
results, fetched pages, arXiv results and arXiv paper text as fixtures, and caches LLM calls, so both configurations
see identical evidence (`--replay-only` refuses to record anything new). Each config is applied per run, without
touching the global settings. `--repeats 3` runs each config three times per query and reports the mean with a
bootstrap 95% CI. The golden set has 15 public questions; completeness is the fraction of each question's 4–6
must-cover points that the full report covers. Token counts and cost include Gemini thinking tokens. Raw results:
`src/research_analyst/evaluation/results/`. By default the judge is the generator's fast Gemini model, so
self-preference bias is possible. `JUDGE_PROVIDER=anthropic` uses Claude (`JUDGE_MODEL`) instead, which is what
the final benchmark used.

**Historical (Groq era).** The table below was produced on the earlier Groq setup: generator Groq `gpt-oss`, judge
`qwen/qwen3.8-27b`. The judge scored up to 10 cited claims per report against the facts extracted from their cited
sources.

| 3 queries, 1 run each | no review loop | review loop (2 rounds) |
|---|---|---|
| claim sentences that carry a citation (draft) | 79% | 91% |
| judge faithfulness (supported = 1, partial = ½) | 0.75 | 0.78 |
| judge completeness (1–5) | 4.3 | 3.7 |
| tokens per run | 15.4k | 26.9k |
| loop ended at the round cap | – | 3 of 3 |

The review loop mostly adds citation markers; faithfulness is flat, completeness drops, and it costs ~75% more
tokens, so it is **off by default** (a checkbox on the start page, or `DEBATE_MAX_ROUNDS=2`). With n=3 none of this
is statistically meaningful, and the judge only sees extracted facts — it measures "supported by the gathered
evidence", not truth.

**Historical notes.** The review-loop numbers above predate query rewriting, source ranking, arXiv full text,
early-stop reading and the Writer prompt change, so the end-to-end effect of those features on answer quality is
unmeasured. One thing I did observe: the first five sample reports had only **66%** of claim-section sentences
cited in the final text (the draft was ~81%) because the Writer was told to "expand … exhaustive, elaborate" and
padded the analysis with unsourced sentences. After telling it to use only the draft's facts and keep `[n]`
markers, the same five questions came out at **88%** (table above). That before/after is real but uncontrolled —
search results differ between runs, so it is evidence of a direction, not a measured effect size. Queries 4–5 of
the golden set are defined but unrun (provider daily quotas). Scraped page text is not committed (re-fetched on
first run).
