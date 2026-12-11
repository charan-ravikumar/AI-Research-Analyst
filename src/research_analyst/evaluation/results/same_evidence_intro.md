Was the completeness drop of the first final benchmark (2026-12-10) caused by the pipeline, or by the two
sides searching differently? This compares `main` with the **previous** after-pipeline (7e20d6b: drift retry on,
the Reader's old prompt, no fact-wording check) on **identical evidence**: both replay the same planner and
query-rewrite answers and the same fixture store.

The previous after-pipeline's records were reproduced exactly from the LLM cache of the first benchmark (all 45
reports identical, 0 cache misses) while recording its plans; the before side then replayed those plans. Latency is
not reported, because the after side was a cache replay. Same judge (`claude-haiku-5-5`, cited source text); 95% CIs
from a bootstrap over queries and runs, Δ CI paired by query.
