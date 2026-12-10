"""
evaluation/cost_latency.py — where do a report's tokens, calls and seconds go, and which cheaper settings keep quality?

  profile   per-agent calls, tokens and LLM time per report, from the usage_summary of saved benchmark runs
            (run_eval result files; gallery bundles count too, but older ones have no per-agent time)
  compare   for one run_eval result file: cost per report, P95 latency and rubric completeness per config, and whether
            each cheaper config keeps completeness within ``--tolerance`` (default 0.05) of the baseline

    uv run python -m research_analyst.evaluation.run_eval --queries 0 --configs cost_baseline,cheap_all --sample-offset 100
    uv run python -m research_analyst.evaluation.cost_latency profile --write
    uv run python -m research_analyst.evaluation.cost_latency compare results/<file>.json --write

Cost is at LIST prices (``LIST_PRICES``; thinking tokens billed as output) so configs can be compared even on the
free tier, where the real bill is $0.  It covers the research pipeline only: the evaluation judge is measurement, not
part of the product.  Latency is each report's wall time; search / page fixtures recorded during a run add network
time that later replays do not, so run configs of one comparison in the same invocation.
"""
from __future__ import annotations

import argparse
import json
import math
from collections.abc import Iterable, Sequence
from pathlib import Path
from statistics import mean
from typing import Any

from research_analyst.evaluation import harness as H
from research_analyst.observability.usage import DEFAULT_PRICES, output_tokens

# USD per 1M tokens (input, output), Gemini API paid tier, as listed in December 2026 (favtray.com/blog/gemini-api-pricing,
# secondstack.ai, therundown.ai).  Gemini 3.8 Flash is at its introductory price until 2026-12-31 ($1.50 / $7.50 after).
LIST_PRICES: dict[str, tuple[float, float]] = {
    "gemini-3.8-flash": (0.75, 3.75),
    "gemini-3.5-flash-lite": (0.30, 2.50),
    "gemini-3.1-flash-lite": (0.25, 1.50),
    **DEFAULT_PRICES,
}
GALLERY = Path(__file__).resolve().parents[1] / "ui" / "gallery"


# ── loading ───────────────────────────────────────────────────────────────────

def load_usages(sources: Iterable[Path]) -> list[dict]:
    """One usage summary per saved report: run_eval rows ("usage") and gallery bundles ("usage")."""
    out: list[dict] = []
    for src in sources:
        files = sorted(src.glob("*.json")) if src.is_dir() else [src]
        for f in files:
            try:
                data = json.loads(f.read_text("utf-8"))
            except (OSError, ValueError):
                continue
            if not isinstance(data, dict):
                continue
            raw_rows = data.get("rows")
            rows: list[Any] = raw_rows if isinstance(raw_rows, list) else [data]
            out.extend(r["usage"] for r in rows if isinstance(r, dict) and isinstance(r.get("usage"), dict)
                       and r["usage"].get("by_agent"))
    return out


# ── per-agent profile ─────────────────────────────────────────────────────────

def profile(usages: Sequence[dict]) -> list[dict]:
    """Per agent, the mean per report of calls, prompt / output / thinking tokens and LLM seconds (None when the saved
    summaries carry no time), and the agent's share of all tokens.  Busiest agent first."""
    n = len(usages)
    agents: dict[str, dict[str, Any]] = {}
    for u in usages:
        for agent, b in (u.get("by_agent") or {}).items():
            a = agents.setdefault(agent, {"calls": 0, "prompt": 0, "output": 0, "thinking": 0, "total": 0,
                                          "seconds": 0.0, "timed": 0})
            a["calls"] += int(b.get("calls") or 0)
            a["prompt"] += int(b.get("prompt_tokens") or 0)
            a["output"] += int(b.get("completion_tokens") or 0)
            a["thinking"] += int(b.get("thinking_tokens") or 0)
            a["total"] += int(b.get("total_tokens") or 0)
            if "latency_s" in b:
                a["seconds"] += float(b.get("latency_s") or 0.0)
                a["timed"] += 1
    grand = sum(a["total"] for a in agents.values()) or 1
    rows = [{"agent": name, "reports": n, "calls": a["calls"] / n, "prompt_tokens": a["prompt"] / n,
             "output_tokens": a["output"] / n, "thinking_tokens": a["thinking"] / n, "total_tokens": a["total"] / n,
             "llm_seconds": a["seconds"] / a["timed"] if a["timed"] else None, "token_share": a["total"] / grand}
            for name, a in agents.items()] if n else []
    return sorted(rows, key=lambda r: -r["total_tokens"])


def profile_markdown(rows: Sequence[dict], n_reports: int) -> str:
    lines = ["## Where a report's tokens, calls and time go (per agent)", "",
             f"Mean per report over {n_reports} saved benchmark report(s), from each run's usage_summary. "
             "LLM seconds = summed call latency (parallel branches overlap, so it exceeds wall time); "
             "'–' = the saved summaries predate per-agent timing.", "",
             "| agent | calls | prompt tokens | output tokens | thinking tokens | share of tokens | LLM seconds |",
             "|---|---|---|---|---|---|---|"]
    for r in rows:
        secs = f"{r['llm_seconds']:.1f}" if r["llm_seconds"] is not None else "–"
        lines.append(f"| {r['agent']} | {r['calls']:.1f} | {r['prompt_tokens']:,.0f} | {r['output_tokens']:,.0f} | "
                     f"{r['thinking_tokens']:,.0f} | {100 * r['token_share']:.0f}% | {secs} |")
    return "\n".join(lines)


# ── before / after ────────────────────────────────────────────────────────────

def report_cost(usage: dict, prices: dict[str, tuple[float, float]] | None = None) -> float | None:
    """List-price cost of one report from its per-model usage; None if a model has no price."""
    prices = prices or LIST_PRICES
    total = 0.0
    for model, b in (usage.get("by_model") or {}).items():
        if model not in prices:
            return None
        p_in, p_out = prices[model]
        total += int(b.get("prompt_tokens") or 0) / 1e6 * p_in + output_tokens(b) / 1e6 * p_out
    return total


def p95(values: Sequence[float]) -> float | None:
    """Nearest-rank 95th percentile."""
    if not values:
        return None
    s = sorted(values)
    return s[max(0, math.ceil(0.95 * len(s)) - 1)]


def compare(rows: Sequence[dict], baseline: str, tolerance: float = 0.05) -> list[dict]:
    """Per config: reports, cost per report, P95 latency, mean completeness, and (for non-baseline configs) whether
    completeness stays within ``tolerance`` of the baseline's.  Rows without a completeness score are skipped."""
    by_cfg: dict[str, list[dict]] = {}
    for r in rows:
        if r.get("metrics", {}).get("judge_completeness") is not None:
            by_cfg.setdefault(r["config"], []).append(r)
    out = []
    base_c = None
    for cfg in sorted(by_cfg, key=lambda c: (c != baseline, c)):
        rs = by_cfg[cfg]
        costs = [c for c in (report_cost(r.get("usage") or {}) for r in rs) if c is not None]
        comp = mean(float(r["metrics"]["judge_completeness"]) for r in rs)
        if cfg == baseline:
            base_c = comp
        delta = None if base_c is None or cfg == baseline else comp - base_c
        out.append({"config": cfg, "reports": len(rs),
                    "cost_per_report": mean(costs) if costs else None,
                    "p95_latency_s": p95([float(r["metrics"]["wall_s"]) for r in rs if r["metrics"].get("wall_s") is not None]),
                    "completeness": comp, "completeness_delta": delta,
                    "keep": None if delta is None else delta >= -tolerance})
    return out


def compare_markdown(rows: Sequence[dict], baseline: str, tolerance: float, configs: dict[str, Any]) -> str:
    base = next((r for r in rows if r["config"] == baseline), None)
    lines = ["## Cost and latency: cheaper settings for the planner, reader and query rewrite", "",
             f"Baseline `{baseline}`; a change is kept only if rubric completeness (share of each question's "
             f"must-cover points covered) stays within {tolerance:.2f} of the baseline. Cost per report at Gemini list "
             "prices (pipeline only, not the evaluation judge); P95 latency = 95th percentile of per-report wall time.",
             "", "| config | change | reports | cost / report | vs baseline | P95 latency | completeness | Δ completeness | keep? |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        change = _change(configs.get(r["config"], {}), configs.get(baseline, {}))
        cost = f"${r['cost_per_report']:.4f}" if r["cost_per_report"] is not None else "unpriced"
        rel = ("–" if r["config"] == baseline or not base or not base["cost_per_report"] or r["cost_per_report"] is None
               else f"{100 * (r['cost_per_report'] / base['cost_per_report'] - 1):+.0f}%")
        lat = f"{r['p95_latency_s']:.0f}s" if r["p95_latency_s"] is not None else "–"
        delta = "–" if r["completeness_delta"] is None else f"{r['completeness_delta']:+.3f}"
        keep = "baseline" if r["keep"] is None else ("yes" if r["keep"] else "**no**")
        lines.append(f"| {r['config']} | {change} | {r['reports']} | {cost} | {rel} | {lat} | {r['completeness']:.3f} | "
                     f"{delta} | {keep} |")
    return "\n".join(lines)


def _change(cfg: dict, base: dict) -> str:
    diff = {k: v for k, v in cfg.items() if base.get(k) != v}
    return ", ".join(f"{k}={v}" for k, v in diff.items()) or "–"


# ── CLI ───────────────────────────────────────────────────────────────────────

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Per-agent cost profile and before/after comparison of cheaper settings.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("profile")
    p.add_argument("--sources", nargs="*", type=Path, default=[H.RESULTS, GALLERY])
    p.add_argument("--write", action="store_true")
    c = sub.add_parser("compare")
    c.add_argument("result", type=Path, help="a run_eval result file")
    c.add_argument("--baseline", default="cost_baseline")
    c.add_argument("--tolerance", type=float, default=0.05)
    c.add_argument("--write", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "profile":
        usages = load_usages(a.sources)
        md = profile_markdown(profile(usages), len(usages))
        section = "agent-profile"
    else:
        data = json.loads(a.result.read_text("utf-8"))
        rows = compare(data.get("rows", []), a.baseline, a.tolerance)
        md = compare_markdown(rows, a.baseline, a.tolerance, (data.get("meta") or {}).get("configs") or {})
        section = "cost-latency"
    print(md)
    if a.write:
        H.write_results_section(section, md, H.RESULTS_MD)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
