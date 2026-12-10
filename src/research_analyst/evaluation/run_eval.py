"""
Run the golden-set evaluation.   LIVE: uses real LLM/search quota unless fixtures + cache exist.

    uv run python -m research_analyst.evaluation.run_eval --queries 15 --configs no_debate,debate --repeats 3

Each config is run ``--repeats`` times per query; results report the mean with a bootstrap 95% CI.  Repeats are ordered
outermost (every query once, then every query again ...), so a run stopped by the token cap still holds complete repeats.

Safety rails for free tiers: --max-new-tokens counts only *uncached* tokens and aborts the whole
evaluation when exceeded; a provider "per day" quota error aborts immediately.  --replay-only never touches the
search/fetch/arXiv network: a missing fixture fails that run instead of recording a new one.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path
from typing import Any

from research_analyst import llm
from research_analyst.config import settings
from research_analyst.evaluation import harness as H


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--queries", type=int, default=3, help="first N golden queries (0 = all)")
    ap.add_argument("--configs", default="no_debate,debate")
    ap.add_argument("--repeats", type=int, default=1, help="runs per (query, config); 3 gives a usable CI")
    ap.add_argument("--bootstrap", type=int, default=2000, help="bootstrap resamples for the 95%% CIs")
    ap.add_argument("--replay-only", action="store_true", help="fail on a missing search/page/arXiv fixture")
    ap.add_argument("--max-new-tokens", type=int, default=120_000)
    ap.add_argument("--out", default=None)
    ap.add_argument("--results-section", default="golden-eval",
                    help='RESULTS.md section to (re)write with the A/B table; "" = leave RESULTS.md alone')
    ap.add_argument("--sample-offset", type=int, default=0,
                    help="start repeat indexes here: a fresh LLM cache slot, so every call is made (and timed) anew")
    a = ap.parse_args(argv)
    if a.repeats < 1:
        ap.error("--repeats must be >= 1")
    return a


async def main(argv: list[str] | None = None) -> int:
    a = _parse_args(argv)
    from research_analyst.llm.preflight import assert_models_available
    assert_models_available()

    golden = H.load_golden()
    queries = golden[: a.queries] if a.queries else golden
    try:
        configs = [H.get_config(c) for c in a.configs.split(",")]
    except KeyError as exc:
        raise SystemExit(str(exc)) from None

    from research_analyst.retrieval.arxiv import fetch_pdf_text, search_arxiv
    from research_analyst.retrieval.fetch import fetch_many
    from research_analyst.retrieval.web_search import search_web
    live: dict[str, Any] = {} if a.replay_only else {
        "live_search": search_web, "live_fetch": fetch_many, "live_arxiv": search_arxiv, "live_pdf": fetch_pdf_text}
    store = H.FixtureStore(**live)
    cached = H.CachedLLM(llm.generate)
    llm.generate = cached
    judge_cached = H.CachedLLM(llm.judge_generate)         # judge calls (Gemini or Claude) are cached too: keyed by model
    llm.judge_generate = judge_cached  # type: ignore[assignment]
    judge = llm.judge_info()

    rows: list[dict] = []
    errors: list[dict] = []
    stop = ""
    with store.install():
        for sample in range(a.sample_offset, a.sample_offset + a.repeats):
            for q in queries:
                for cfg in configs:
                    if cached.miss_tokens + judge_cached.miss_tokens > a.max_new_tokens:
                        stop = f"new-token cap {a.max_new_tokens} reached"
                        break
                    t0 = time.time()
                    tag = f"[{q['id']}/{cfg.name}/r{sample}]"
                    try:
                        res = await H.run_one(q["query"], cfg, must_cover=q.get("must_cover", ()), sample=sample)
                        rows.append({"query_id": q["id"], "config": cfg.name, "sample": sample, "metrics": res["metrics"],
                                     **judge, "usage": _usage_of(res["state"]), "verify": _verify_of(res["state"])})
                        m = res["metrics"]
                        print(f"{tag} {time.time()-t0:.0f}s  cited={m['cited_ratio']} fidelity={m['fact_fidelity']} "
                              f"judge_faith={m['judge_faithfulness']} complete={m['judge_completeness']} "
                              f"thinking={m['thinking_tokens']} cost={m['cost_usd']} "
                              f"| llm cache hits={cached.hits} misses={cached.misses} new_tokens={cached.miss_tokens}",
                              flush=True)
                    except Exception as exc:  # noqa: BLE001
                        errors.append({"query_id": q["id"], "config": cfg.name, "sample": sample,
                                       "error": f"{type(exc).__name__}: {str(exc)[:300]}"})
                        print(f"{tag} FAILED {type(exc).__name__}: {str(exc)[:200]}", flush=True)
                        if "per day" in str(exc).lower() or "quota" in str(exc).lower():
                            stop = "daily quota error"
                            break
                if stop:
                    break
            if stop:
                break
    if stop:
        print(f"STOP: {stop}")

    names = [c.name for c in configs]
    base, other = names[0], names[-1]
    agg = H.aggregate(rows, base, other, n_boot=a.bootstrap) if len(names) > 1 else {}
    from research_analyst.observability import prompt_store
    meta = {"prompt_label": settings.langfuse_prompt_label, "prompts_used": prompt_store.used(),
            "models": f"{settings.gemini_fast_model} / {settings.gemini_strong_model}", **judge,
            "configs": {c.name: dict(c.overrides) for c in configs}, "snowflake_models": settings.snowflake_models, "repeats": a.repeats, "stopped": stop or None,
            "new_tokens": cached.miss_tokens + judge_cached.miss_tokens, "llm_cache_hits": cached.hits + judge_cached.hits,
            "llm_cache_misses": cached.misses + judge_cached.misses,
            "fixtures_recorded": store.recorded, "fixtures_replayed": store.replayed, "replay_only": a.replay_only}
    H.RESULTS.mkdir(exist_ok=True)
    out = Path(a.out) if a.out else H.RESULTS / f"{time.strftime('%Y%m%d-%H%M%S')}.json"
    out.write_text(json.dumps({"meta": meta, "rows": rows, "errors": errors, "aggregate": agg}, indent=1, default=str), "utf-8")
    if agg and a.results_section:
        H.write_results_section(a.results_section, H.to_markdown(agg, base, other, meta), H.RESULTS_MD)
    print(f"\nwrote {out}  | new tokens spent: {cached.miss_tokens}  fixtures recorded/replayed: "
          f"{store.recorded}/{store.replayed}  errors: {len(errors)}")
    return 1 if errors and not rows else 0


def _usage_of(state: dict) -> dict:
    """The run's usage summary (calls, tokens, LLM seconds per agent and per model) for evaluation/cost_latency.py."""
    us = state.get("usage_summary") or {}
    return {k: us.get(k) for k in ("calls", "prompt_tokens", "completion_tokens", "thinking_tokens", "total_tokens",
                                    "latency_s", "by_agent", "by_model", "estimated_cost_usd")}


def _verify_of(state: dict) -> dict:
    """The report's cited claims + the evidence behind each reference (the verify-panel payload).  Saved with every
    row so later tools (judge_stress_test.py) can re-judge real claims without re-running the pipeline."""
    from research_analyst.grounding.verify import verify_payload
    v = verify_payload(state["final_report"], state.get("search_results", []), state.get("extracted_facts", []),
                       state.get("references", []))
    return {"query": state.get("query", ""), "claims": v["claims"], "evidence": v["evidence"]}


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
