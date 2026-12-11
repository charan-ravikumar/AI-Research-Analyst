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
coverage and cost are back within noise of `main`. Rubric completeness is still lower (−12.1 pp; CI excludes 0), so
the completeness drop in the final benchmark does not come from the drift retry.
