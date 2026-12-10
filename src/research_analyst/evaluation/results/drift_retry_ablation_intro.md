This is an ablation of the Writer's citation-drift retry on the current pipeline (49844f3).
- **with retry:** the "after" records of the final benchmark.
- **no retry:** the same 15 queries × 3 runs with `final_benchmark after --no-drift-retry`. Drift is still checked
  on the final report, but it never triggers the Writer's retry. No pipeline code changed.

The no-retry run replayed every LLM call from the cache of the first run, with 0 misses and 0 new fixtures:
planner, searches, Reader, Synthesizer and the Writer's first attempt. Each no-retry report is therefore exactly the
Writer's first attempt from the with-retry run, built on identical evidence, so the comparison isolates the retry.

Both sides were scored by one judge (`claude-haiku-5-5`). 95% CIs come from a bootstrap over queries and their runs,
and the Δ CI is paired by query. Latency is not reported, because the replayed run's wall time is not real latency.
