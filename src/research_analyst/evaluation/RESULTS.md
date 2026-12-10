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

Mean per report over 5 saved benchmark report(s), from each run's usage_summary. LLM seconds = summed call latency (parallel branches overlap, so it exceeds wall time); '–' = the saved summaries predate per-agent timing.

| agent | calls | prompt tokens | output tokens | thinking tokens | share of tokens | LLM seconds |
|---|---|---|---|---|---|---|
| reader | 9.6 | 8,899 | 1,700 | 0 | 47% | – |
| synthesizer | 5.0 | 4,213 | 1,789 | 0 | 27% | – |
| writer | 1.0 | 2,139 | 1,666 | 0 | 17% | – |
| searcher | 5.0 | 1,309 | 144 | 0 | 6% | – |
| planner | 1.0 | 310 | 196 | 0 | 2% | – |
<!-- agent-profile:end -->
