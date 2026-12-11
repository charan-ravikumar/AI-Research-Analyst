**Before** = the pipeline on `main` before the quote-anchoring work (caa57ea); **after** = the current pipeline with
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
