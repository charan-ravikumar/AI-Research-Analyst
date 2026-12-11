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
