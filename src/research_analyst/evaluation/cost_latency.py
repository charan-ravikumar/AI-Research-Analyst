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
import copy
import json
import math
from collections.abc import Iterable, Sequence
from pathlib import Path
from statistics import mean
from typing import Any

from research_analyst.config import _pairs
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

# Snowflake AI_COMPLETE counts the response_format JSON schema as prompt tokens; the Gemini API does not count
# response_schema that way.  Per-call extra prompt tokens of each agent's schema on AI_COMPLETE, measured 2026-12-10 by
# sending the same prompt with and without the schema (planner PlannerOut, reader ReaderOut, query rewrite RewriteOut;
# the planner's 144 matches the 235 -> 378 gap between its identical baseline and Snowflake calls).  Subtracted from
# Snowflake-served calls so both routes are priced on the same token count.
SNOWFLAKE_SCHEMA_TOKENS: dict[str, int] = {"planner": 144, "reader": 160, "searcher": 62}
_ROLE_AGENT = {"query_rewrite": "searcher"}          # AGENT_MODELS role -> the agent its calls are booked under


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


def normalize_snowflake(usage: dict, overrides: dict, snowflake_models: set[str] | frozenset[str]) -> dict:
    """``usage`` with the schema tokens AI_COMPLETE adds removed from the calls this config sent to Snowflake (an
    AGENT_MODELS model listed in SNOWFLAKE_MODELS).  Agents on the tier models are left as they are."""
    out = copy.deepcopy(usage)
    for role, model in _pairs(str(overrides.get("agent_models", ""))).items():
        agent = _ROLE_AGENT.get(role, role)
        extra = SNOWFLAKE_SCHEMA_TOKENS.get(agent)
        a = (out.get("by_agent") or {}).get(agent)
        m = (out.get("by_model") or {}).get(model)
        if model not in snowflake_models or not extra or not a or not m:
            continue
        cut = min(int(a.get("calls") or 0) * extra, int(a.get("prompt_tokens") or 0), int(m.get("prompt_tokens") or 0))
        a["prompt_tokens"] = int(a.get("prompt_tokens") or 0) - cut
        m["prompt_tokens"] = int(m.get("prompt_tokens") or 0) - cut
    return out


def p95(values: Sequence[float]) -> float | None:
    """Nearest-rank 95th percentile."""
    if not values:
        return None
    s = sorted(values)
    return s[max(0, math.ceil(0.95 * len(s)) - 1)]


def compare(rows: Sequence[dict], baseline: str, tolerance: float = 0.05, configs: dict[str, Any] | None = None,
            snowflake_models: set[str] | frozenset[str] = frozenset()) -> list[dict]:
    """Per config: reports, cost per report, P95 latency, mean completeness, and (for non-baseline configs) whether to
    keep it: completeness within ``tolerance`` of the baseline's AND cheaper or faster (P95 and mean) -- a
    "cheaper setting" that saves neither is not worth its quality risk.  Rows without a completeness score are skipped;
    Snowflake-served calls are priced on Gemini API token counts (``normalize_snowflake``)."""
    configs = configs or {}
    by_cfg: dict[str, list[dict]] = {}
    for r in rows:
        if r.get("metrics", {}).get("judge_completeness") is not None:
            by_cfg.setdefault(r["config"], []).append(r)
    out: list[dict] = []
    base: dict | None = None
    for cfg in sorted(by_cfg, key=lambda c: (c != baseline, c)):
        rs = by_cfg[cfg]
        costs = [c for c in (report_cost(normalize_snowflake(r.get("usage") or {}, configs.get(cfg, {}), snowflake_models))
                             for r in rs) if c is not None]
        comp = mean(float(r["metrics"]["judge_completeness"]) for r in rs)
        secs = [s for s in (report_seconds(r) for r in rs) if s is not None]
        row: dict[str, Any] = {"config": cfg, "reports": len(rs), "cost_per_report": mean(costs) if costs else None,
               "p95_latency_s": p95(secs), "mean_latency_s": mean(secs) if secs else None,
               "completeness": comp, "completeness_delta": None, "keep": None}
        if cfg == baseline:
            base = row
        elif base is not None:
            row["completeness_delta"] = delta = comp - base["completeness"]
            cheaper = _lower(row["cost_per_report"], base["cost_per_report"])
            # with ~15 reports the P95 is nearly the single slowest one, so "faster" needs the mean to agree
            faster = (_lower(row["p95_latency_s"], base["p95_latency_s"])
                      and _lower(row["mean_latency_s"], base["mean_latency_s"]))
            row["keep"] = delta >= -tolerance and (cheaper or faster)
        out.append(row)
    return out


def report_seconds(row: dict) -> float | None:
    """A report's latency: the summed time of its LLM calls (recorded with each call, so it survives cache replays,
    whose wall time is replay time), else its wall time.  Parallel branches overlap, so this exceeds a live wall time."""
    times = [b.get("latency_s") for b in ((row.get("usage") or {}).get("by_model") or {}).values()]
    if times and all(t is not None for t in times):
        return float(sum(times))
    wall = (row.get("metrics") or {}).get("wall_s")
    return float(wall) if wall is not None else None


def _lower(value: float | None, base: float | None) -> bool:
    return value is not None and base is not None and value < base


def compare_markdown(rows: Sequence[dict], baseline: str, tolerance: float, configs: dict[str, Any]) -> str:
    base = next((r for r in rows if r["config"] == baseline), None)
    lines = ["## Cost and latency: cheaper settings for the planner, reader and query rewrite", "",
             f"Baseline `{baseline}`; a change is kept only if rubric completeness (share of each question's "
             f"must-cover points covered) stays within {tolerance:.2f} of the baseline and it is cheaper, or faster at "
             "both P95 and mean. Cost per report at Gemini list prices (pipeline only, not the evaluation judge), with "
             "the schema tokens Snowflake AI_COMPLETE adds removed so both routes count tokens alike. Latency = a "
             "report's summed LLM-call time (recorded per call, so cache replays keep it); P95 = 95th percentile.",
             "", "| config | change | reports | cost / report | vs baseline | P95 latency | mean latency | completeness "
             "| Δ completeness | keep? |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        change = _change(configs.get(r["config"], {}), configs.get(baseline, {}))
        cost = f"${r['cost_per_report']:.4f}" if r["cost_per_report"] is not None else "unpriced"
        rel = ("–" if r["config"] == baseline or not base or not base["cost_per_report"] or r["cost_per_report"] is None
               else f"{100 * (r['cost_per_report'] / base['cost_per_report'] - 1):+.0f}%")
        lat = f"{r['p95_latency_s']:.0f}s" if r["p95_latency_s"] is not None else "–"
        avg = f"{r['mean_latency_s']:.0f}s" if r.get("mean_latency_s") is not None else "–"
        delta = "–" if r["completeness_delta"] is None else f"{r['completeness_delta']:+.3f}"
        keep = "baseline" if r["keep"] is None else ("yes" if r["keep"] else "**no**")
        lines.append(f"| {r['config']} | {change} | {r['reports']} | {cost} | {rel} | {lat} | {avg} | {r['completeness']:.3f} | "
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
    c.add_argument("--snowflake-models", default=None,
                   help="models the run served through Snowflake (default: the result's meta, else SNOWFLAKE_MODELS)")
    a = ap.parse_args(argv)
    if a.cmd == "profile":
        usages = load_usages(a.sources)
        md = profile_markdown(profile(usages), len(usages))
        section = "agent-profile"
    else:
        data = json.loads(a.result.read_text("utf-8"))
        meta = data.get("meta") or {}
        configs = meta.get("configs") or {}
        raw = a.snowflake_models if a.snowflake_models is not None else meta.get("snowflake_models", H.settings.snowflake_models)
        sf = frozenset(m.strip() for m in str(raw).split(",") if m.strip())
        rows = compare(data.get("rows", []), a.baseline, a.tolerance, configs, sf)
        md = compare_markdown(rows, a.baseline, a.tolerance, configs)
        section = "cost-latency"
    print(md)
    if a.write:
        H.write_results_section(section, md, H.RESULTS_MD)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
