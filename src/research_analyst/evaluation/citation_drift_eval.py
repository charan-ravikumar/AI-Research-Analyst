"""
evaluation/citation_drift_eval.py — how much deliberate citation drift does the detector catch?

For each saved report (gallery bundles by default), the report's own cited sentences stand in for the draft: we know
which [n] each sentence carried.  Then, one sentence at a time, a marker is swapped for another source's number
(the kind of slip a Writer makes when it rewrites and merges claims) and ``grounding/drift.check_drift`` is asked
whether that sentence drifted.  Also reported: how many untouched sentences it flags.

    uv run python -m research_analyst.evaluation.citation_drift_eval [--sources ...] [--write]

Caveat: the "draft" here is the final report itself, so an untouched sentence always matches its draft twin and the
false-flag rate is a floor; in a live run the Writer paraphrases, which the live ``drift_rate`` reflects.
"""
from __future__ import annotations

import argparse
import json
import random
import re
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

from research_analyst.evaluation import harness as H
from research_analyst.grounding.drift import CitedSentence, DriftReport, _sentences, check_drift, sentence_citations

GALLERY = Path(__file__).resolve().parents[1] / "ui" / "gallery"
_NUM = re.compile(r"\[(\d+)\]")


def load_reports(sources: Iterable[Path]) -> list[tuple[str, str]]:
    """(name, report body without References) from gallery bundles / any JSON with "report" or "final_report"."""
    out = []
    for src in sources:
        files = sorted(src.glob("*.json")) if src.is_dir() else [src]
        for f in files:
            try:
                data = json.loads(f.read_text("utf-8"))
            except (OSError, ValueError):
                continue
            report = data.get("report") or data.get("final_report") if isinstance(data, dict) else None
            if isinstance(report, str) and _NUM.search(report):
                out.append((f.stem, re.split(r"(?im)^#{1,3}\s*references\b", report, maxsplit=1)[0]))
    return out


def swap_cases(body: str, rng: random.Random) -> list[tuple[str, str, int]]:
    """(swapped body, swapped sentence as it now reads, the wrong number) for every cited sentence of ``body``."""
    refs = sorted({int(n) for n in _NUM.findall(body)})
    cases = []
    for s in _sentences(body):
        own = list(dict.fromkeys(int(n) for n in _NUM.findall(s)))
        others = [n for n in refs if n not in own]
        if not own or not others:
            continue
        old, new = rng.choice(own), rng.choice(others)
        swapped_sentence = s.replace(f"[{old}]", f"[{new}]")
        if body.count(s) != 1:
            continue
        cases.append((body.replace(s, swapped_sentence), swapped_sentence, new))
    return cases


def _flagged(report: DriftReport, sentence: str, n: int) -> bool:
    target = re.sub(r"\s+", " ", sentence)[:240]
    return any(d["sentence"] == target and n in d["refs"] for d in report.drifted)


def evaluate(reports: Sequence[tuple[str, str]], seed: int = 0) -> dict[str, Any]:
    rng = random.Random(seed)  # noqa: S311 — reproducible test-case sampling, not security
    rows: list[dict[str, Any]] = []
    for name, body in reports:
        index: list[CitedSentence] = sentence_citations([body])
        clean = check_drift(body, index)
        caught = total = 0
        for swapped, sentence, wrong in swap_cases(body, rng):
            if len(set(_NUM.sub("", sentence).split())) < 3:
                continue
            total += 1
            caught += _flagged(check_drift(swapped, index), sentence, wrong)
        rows.append({"report": name, "swaps": total, "caught": caught,
                     "untouched_checked": clean.checked, "untouched_flagged": len(clean.drifted)})
    swaps = sum(int(r["swaps"]) for r in rows)
    caught = sum(int(r["caught"]) for r in rows)
    checked = sum(int(r["untouched_checked"]) for r in rows)
    flagged = sum(int(r["untouched_flagged"]) for r in rows)
    return {"rows": rows, "swaps": swaps, "caught": caught, "catch_rate": round(caught / swaps, 3) if swaps else None,
            "untouched_checked": checked, "untouched_flagged": flagged,
            "false_flag_rate": round(flagged / checked, 3) if checked else None}


def to_markdown(result: dict[str, Any]) -> str:
    lines = ["## Citation drift: deliberately swapped markers", "",
             "Each cited sentence of a saved report gets one of its [n] markers swapped for another source's number; "
             "the detector (grounding/drift.py, token containment against the sentences that cite the same number) "
             "should flag it. The report itself stands in for the draft, so the false-flag rate on untouched sentences "
             "is a floor.", "",
             "| report | swaps | caught | untouched sentences flagged |", "|---|---|---|---|"]
    for r in result["rows"]:
        lines.append(f"| {r['report'][:60]} | {r['swaps']} | {r['caught']} ({_pct(r['caught'], r['swaps'])}) | "
                     f"{r['untouched_flagged']}/{r['untouched_checked']} |")
    lines.append(f"| **all** | **{result['swaps']}** | **{result['caught']} ({_pct(result['caught'], result['swaps'])})** | "
                 f"**{result['untouched_flagged']}/{result['untouched_checked']}** |")
    return "\n".join(lines)


def _pct(k: int, n: int) -> str:
    return f"{100 * k / n:.0f}%" if n else "–"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Measure how many deliberately swapped citation markers are caught.")
    ap.add_argument("--sources", nargs="*", type=Path, default=[GALLERY])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--write", action="store_true", help="also write the table to evaluation/RESULTS.md")
    a = ap.parse_args(argv)
    result = evaluate(load_reports(a.sources), seed=a.seed)
    md = to_markdown(result)
    print(md)
    if a.write:
        H.write_results_section("citation-drift", md, H.RESULTS_MD)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
