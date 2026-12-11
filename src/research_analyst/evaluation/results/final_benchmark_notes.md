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
