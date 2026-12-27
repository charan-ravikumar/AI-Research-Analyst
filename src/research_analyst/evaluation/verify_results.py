"""
evaluation/verify_results.py — recompute the published numbers from the committed result files.

    uv run python -m research_analyst.evaluation.verify_results      # no API key, no network; exit code 1 on a mismatch

It rebuilds the README's benchmark table from the saved per-report scores with the benchmark's own summary code
(bootstrap CIs, paired differences), recomputes the metrics that need no model (quote verification, citation
attribution) from the saved reports, recounts the judge stress test from its individual cases, and looks every value up
in README.md.  So a number cannot change on one side only.

What it does NOT show: that a new run gives the same reports.  The reports and the judge's verdicts are saved model
output; producing new ones needs credentials.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from research_analyst.evaluation import final_benchmark as fb
from research_analyst.evaluation.judge_stress_test import wilson

RESULTS = Path(__file__).parent / "results"
README = Path(__file__).resolve().parents[3] / "README.md"
SCORED = "final_after_20261211-same-evidence_scored.json"
REPORTS = {"before": "final_before_20261211-same-evidence.jsonl", "after": "final_after_20261211-same-evidence.jsonl"}
STRESS = "judge_stress_20261210-120533.json"
STRESS_JUDGES = {"Gemini fast (gemini-3.5-flash-lite)": "gemini-3.5-flash-lite", "claude-haiku-5-5": "claude-haiku-5-5"}


def _load(name: str) -> Any:
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def benchmark_values(rows: list[dict]) -> list[tuple[str, str]]:
    """``(metric and side, the text the README must contain)``, recomputed from the per-report scores."""
    summary = fb.summarize([r for r in rows if r["side"] == "before"], [r for r in rows if r["side"] == "after"])
    return [(f"{s['label']}, {side}", fb._fmt(s[side], s["unit"]) + fb._fmt_ci(s[f"{side}_ci"], s["unit"]))
            for s in summary for side in ("before", "after") if s[side] is not None]


def rescored_mismatches(rows: list[dict]) -> list[str]:
    """Reports whose model-free metrics, recomputed from the saved report itself, differ from the saved score."""
    saved = {(r["side"], r["query_id"], r["sample"]): r["metrics"] for r in rows}
    wrong = []
    for side, name in REPORTS.items():
        for rec in fb.load_records(RESULTS / name):
            metrics = saved.get((side, rec["query_id"], rec["sample"]))
            if metrics is None:
                wrong.append(f"{side} {rec['query_id']} r{rec['sample']}: no saved score")
                continue
            pairs, bad = fb.misattribution(rec)
            again = {"misattributed_rate": round(bad / pairs, 4) if pairs else None, "misattribution_pairs": pairs}
            if side == "after":                              # the old Reader returned no quotes
                rate = fb.quote_rate(rec)
                again["quote_verified_rate"] = None if rate is None else round(rate, 4)
            wrong += [f"{side} {rec['query_id']} r{rec['sample']}: {k} is {v}, saved {metrics[k]}"
                      for k, v in again.items() if metrics[k] != v]
    return wrong


def stress_values(cases: list[dict]) -> list[tuple[str, str]]:
    out = []
    for judge, name in STRESS_JUDGES.items():
        damaged = [c["verdicts"][judge]["verdict"] for c in cases if c["kind"] != "original"]
        originals = [c["verdicts"][judge]["verdict"] for c in cases if c["kind"] == "original"]
        caught = sum(v in ("partial", "unsupported") for v in damaged)
        flagged = sum(v in ("partial", "unsupported") for v in originals)
        lo, hi = wilson(caught, len(damaged)) or (0.0, 0.0)
        out.append((f"judge stress test, {name}, damaged claims caught",
                    f"{caught / len(damaged):.0%} ({caught}/{len(damaged)}) [{lo:.0%}, {hi:.0%}]"))
        out.append((f"judge stress test, {name}, correct claims flagged", f"{flagged / len(originals):.0%} ({flagged}/{len(originals)})"))
    return out


def main(readme: Path = README) -> int:
    rows = _load(SCORED)["rows"]
    text = readme.read_text(encoding="utf-8")
    wrong = rescored_mismatches(rows)
    print(f"{'FAIL' if wrong else 'ok  '}  model-free metrics recomputed from {len(rows)} saved reports" + "".join(f"\n        {w}" for w in wrong))
    failures = len(wrong)
    for name, value in benchmark_values(rows) + stress_values(_load(STRESS)["cases"]):
        found = value in text
        failures += not found
        print(f"{'ok  ' if found else 'FAIL'}  {name}: {value}" + ("" if found else "   <- not in README.md"))
    print(f"\n{failures} problem(s)" if failures else "\nEvery published number matches its evidence.")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
