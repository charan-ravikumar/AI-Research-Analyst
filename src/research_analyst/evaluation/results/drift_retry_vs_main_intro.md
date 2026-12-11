This compares the final benchmark's "before" records (`main`, f113031) with the no-retry run of the drift-retry ablation, with every
metric scored again by the same judge. It answers one question: once the drift retry is removed, which of the
branch's regressions remain?

95% CIs come from a bootstrap over queries and their runs; the Δ CI is paired by query. Latency is not reported,
because the no-retry run was a cache replay.

Re-scored on 2026-12-11 with the fixed judge (claims checked against the cited sources' text).
