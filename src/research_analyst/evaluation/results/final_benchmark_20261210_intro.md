The first final benchmark (2026-12-10): `main` (caa57ea) versus the after-pipeline of that day (7e20d6b: drift
retry on, the Reader's first quote-anchored prompt). Same 15 golden queries × 3 runs and settings as the final benchmark, but the
two sides sampled their own plans and search queries, so they did **not** see identical evidence (before: 582
searches/pages recorded live, 990 replayed; after: 371 recorded, 1,194 replayed). The "Final benchmark"
section replaces it.

Re-scored on 2026-12-11 with the fixed judge, which checks each cited claim against the stored text of its cited
sources instead of the Reader's extracted facts (the old judge was circular: a fact that misstated its source made
the claim look supported). With the old judge the unsupported claim rates were 0.7% (before) and 0.2% (after); the
fixed judge is stricter. 95% CIs: bootstrap over queries and runs, Δ CI paired by query.
