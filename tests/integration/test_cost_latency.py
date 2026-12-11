"""Per-agent model / thinking settings, and the cost & latency report (evaluation/cost_latency.py)."""
import json

import pytest

from research_analyst.config import Settings, override_settings, settings
from research_analyst.evaluation import cost_latency as CL
from research_analyst.evaluation import harness as H
from research_analyst.evaluation import run_eval
from research_analyst.llm.preflight import configured_models
from tests.helpers import FakeLLM, make_search

N = 4


# ── per-agent settings ────────────────────────────────────────────────────────

def test_per_agent_pairs_are_parsed_and_missing_agents_fall_back():
    s = Settings(_env_file=None, agent_models=" planner = m-cheap , reader=m2,broken, =x",
                 agent_thinking_levels="Reader=minimal")
    assert s.agent_model("planner") == "m-cheap" and s.agent_model("reader") == "m2"
    assert s.agent_model("writer") is None and s.agent_thinking("reader") == "minimal" and s.agent_thinking("planner") is None


class _Recorder(FakeLLM):
    """FakeLLM that also records, per role, the model and the thinking level in effect for the call."""

    def __init__(self, n):
        super().__init__(n, {"rewriter": lambda p, k: json.dumps({"queries": ["a rewritten keyword query"]})})
        self.seen: dict[str, set] = {}

    def __call__(self, prompt, **kw):
        role = self.role_of(prompt)
        self.seen.setdefault(role, set()).add((kw.get("model"), settings.gemini_thinking_level))
        return super().__call__(prompt, **kw)


def test_each_agent_gets_its_own_model_and_thinking_level(run_graph, monkeypatch):
    monkeypatch.setattr(settings, "query_rewrite", "llm")
    monkeypatch.setattr(settings, "search_queries_per_subq", 2)
    monkeypatch.setattr(settings, "agent_models", "planner=cheap-model,query_rewrite=rewrite-model")
    monkeypatch.setattr(settings, "agent_thinking_levels", "reader=minimal,query_rewrite=low")
    fake = _Recorder(N)
    run_graph(fake, make_search(2))
    assert fake.seen["planner"] == {("cheap-model", "")}
    assert fake.seen["rewriter"] == {("rewrite-model", "low")}            # the searcher's rewrite call, by its own key
    assert fake.seen["reader"] == {(None, "minimal")}
    assert fake.seen["synth"] == {(None, "")} and fake.seen["writer"] == {(None, "")}
    assert settings.gemini_thinking_level == ""                          # only inside those calls


def test_judges_ignore_the_per_agent_overrides(monkeypatch):
    from research_analyst.agents.grounding_judge import GroundingJudgeAgent
    monkeypatch.setattr(settings, "agent_models", "grounding_judge=cheap-model")
    monkeypatch.setattr(settings, "agent_thinking_levels", "grounding_judge=minimal")
    assert GroundingJudgeAgent()._llm_choice(None) == (None, None)


def test_preflight_checks_per_agent_models_too(monkeypatch):
    monkeypatch.setattr(settings, "agent_models", "planner=gemini-3.1-flash-lite")
    assert "gemini-3.1-flash-lite" in configured_models()


def test_cached_answers_are_keyed_by_thinking_level(tmp_path):
    inner = FakeLLM(4)
    c = H.CachedLLM(inner, tmp_path)
    msg = [{"role": "system", "content": "research writer"}, {"role": "user", "content": "x"}]
    c(msg, return_usage=True)
    with override_settings(gemini_thinking_level="minimal"):
        c(msg, return_usage=True)
    c(msg, return_usage=True)
    assert inner.total == 2 and c.hits == 1                              # "minimal" is a different request


def test_eval_rows_carry_the_usage_summary_and_runs_can_use_a_fresh_cache_slot():
    a = run_eval._parse_args(["--sample-offset", "100", "--results-section", ""])
    assert a.sample_offset == 100 and a.results_section == ""
    usage = run_eval._usage_of({"usage_summary": {"calls": 3, "total_tokens": 9, "latency_s": 1.5,
                                                  "by_agent": {"reader": {"calls": 3}}, "by_model": {}, "budget": 0}})
    assert usage["by_agent"] == {"reader": {"calls": 3}} and usage["latency_s"] == 1.5 and "budget" not in usage


# ── cost & latency report ─────────────────────────────────────────────────────

def _usage(reader_tokens, model="gemini-3.5-flash-lite", seconds=2.0):
    return {"by_agent": {"reader": {"calls": 2, "prompt_tokens": reader_tokens, "completion_tokens": 100,
                                    "thinking_tokens": 0, "total_tokens": reader_tokens + 100, "latency_s": seconds},
                         "planner": {"calls": 1, "prompt_tokens": 50, "completion_tokens": 50, "total_tokens": 100,
                                     "latency_s": 1.0}},
            "by_model": {model: {"prompt_tokens": 1_000_000, "completion_tokens": 100_000, "thinking_tokens": 100_000}}}


def test_profile_averages_per_report_and_ranks_by_tokens():
    rows = CL.profile([_usage(900), _usage(1900)])
    assert [r["agent"] for r in rows] == ["reader", "planner"]
    reader = rows[0]
    assert reader["calls"] == 2 and reader["prompt_tokens"] == 1400 and reader["llm_seconds"] == 2.0
    assert reader["token_share"] == pytest.approx(1500 / 1600)
    old = CL.profile([{"by_agent": {"reader": {"calls": 1, "total_tokens": 5}}}])
    assert old[0]["llm_seconds"] is None and "| reader | 1.0 |" in CL.profile_markdown(old, 1)


def test_report_cost_uses_list_prices_and_bills_thinking_as_output():
    assert CL.report_cost(_usage(1)) == pytest.approx(0.30 + 0.2 * 2.50)
    assert CL.report_cost({"by_model": {"mystery-model": {"prompt_tokens": 1}}}) is None


def test_p95_is_nearest_rank():
    assert CL.p95([]) is None and CL.p95([5.0]) == 5.0
    assert CL.p95([float(i) for i in range(1, 21)]) == 19.0 and CL.p95([float(i) for i in range(1, 101)]) == 95.0


def _row(cfg, completeness, wall, model="gemini-3.5-flash-lite"):
    return {"config": cfg, "metrics": {"judge_completeness": completeness, "wall_s": wall}, "usage": _usage(1, model)}


def test_compare_keeps_a_change_only_within_the_tolerance():
    rows = ([_row("base", 0.80, 60), _row("base", 0.90, 80)] + [_row("cheap", 0.82, 40, "gemini-3.1-flash-lite")] * 2
            + [_row("bad", 0.70, 30)] * 2 + [{"config": "x", "metrics": {"judge_completeness": None}}])
    out = {r["config"]: r for r in CL.compare(rows, "base")}
    assert set(out) == {"base", "cheap", "bad"} and out["base"]["keep"] is None
    assert out["cheap"]["keep"] is True and out["cheap"]["completeness_delta"] == pytest.approx(-0.03)
    assert out["bad"]["keep"] is False and out["base"]["p95_latency_s"] == 80
    assert out["cheap"]["cost_per_report"] < out["base"]["cost_per_report"]
    md = CL.compare_markdown(CL.compare(rows, "base"), "base", 0.05,
                             {"base": {"a": 1}, "cheap": {"a": 1, "agent_models": "reader=gemini-3.1-flash-lite"}})
    assert "| cheap | agent_models=reader=gemini-3.1-flash-lite | 2 |" in md and "| **no** |" in md


def test_a_change_that_saves_neither_cost_nor_time_is_not_kept():
    rows = [_row("base", 0.80, 60)] * 2 + [_row("same", 0.80, 90)] * 2       # same model (same cost), slower
    out = {r["config"]: r for r in CL.compare(rows, "base")}
    assert out["same"]["completeness_delta"] == 0 and out["same"]["keep"] is False


def test_latency_is_summed_llm_time_when_recorded_else_wall_time():
    row = {"metrics": {"wall_s": 5.0}, "usage": {"by_model": {"a": {"latency_s": 30.0}, "b": {"latency_s": 12.5}}}}
    assert CL.report_seconds(row) == 42.5                       # replayed runs keep the recorded call times
    assert CL.report_seconds({"metrics": {"wall_s": 5.0}, "usage": {"by_model": {"a": {}}}}) == 5.0


def test_faster_needs_both_p95_and_mean_lower():
    def r(cfg, secs):
        return {"config": cfg, "metrics": {"judge_completeness": 0.8, "wall_s": secs}, "usage": _usage(1)}
    rows = [r("base", s) for s in (10, 10, 10, 100)] + [r("spiky", s) for s in (40, 40, 40, 90)]
    out = {x["config"]: x for x in CL.compare(rows, "base")}
    assert out["spiky"]["p95_latency_s"] < out["base"]["p95_latency_s"]          # lower P95 ...
    assert out["spiky"]["mean_latency_s"] > out["base"]["mean_latency_s"]        # ... but slower on average
    assert out["spiky"]["keep"] is False


def _sf_usage(agent_calls, agent_prompt, model="gemini-3.1-flash-lite"):
    return {"by_agent": {"planner": {"calls": agent_calls, "prompt_tokens": agent_prompt}},
            "by_model": {model: {"calls": agent_calls, "prompt_tokens": agent_prompt, "completion_tokens": 0}}}


def test_snowflake_schema_tokens_are_removed_only_for_snowflake_served_agents():
    usage = _sf_usage(2, 1000)
    cfg = {"agent_models": "planner=gemini-3.1-flash-lite"}
    out = CL.normalize_snowflake(usage, cfg, frozenset({"gemini-3.1-flash-lite"}))
    cut = 2 * CL.SNOWFLAKE_SCHEMA_TOKENS["planner"]
    assert out["by_agent"]["planner"]["prompt_tokens"] == 1000 - cut
    assert out["by_model"]["gemini-3.1-flash-lite"]["prompt_tokens"] == 1000 - cut
    assert usage["by_model"]["gemini-3.1-flash-lite"]["prompt_tokens"] == 1000              # input not mutated
    assert CL.normalize_snowflake(usage, cfg, frozenset()) == usage                          # not on Snowflake
    assert CL.normalize_snowflake(usage, {}, frozenset({"gemini-3.1-flash-lite"})) == usage   # tier model, no override
    tiny = CL.normalize_snowflake(_sf_usage(2, 50), cfg, frozenset({"gemini-3.1-flash-lite"}))
    assert tiny["by_model"]["gemini-3.1-flash-lite"]["prompt_tokens"] == 0                    # never negative


def test_query_rewrite_role_is_booked_under_the_searcher():
    usage = {"by_agent": {"searcher": {"calls": 3, "prompt_tokens": 600}},
             "by_model": {"m": {"calls": 3, "prompt_tokens": 600, "completion_tokens": 0}}}
    out = CL.normalize_snowflake(usage, {"agent_models": "query_rewrite=m"}, frozenset({"m"}))
    assert out["by_agent"]["searcher"]["prompt_tokens"] == 600 - 3 * CL.SNOWFLAKE_SCHEMA_TOKENS["searcher"]


def test_cli_writes_both_sections_without_touching_other_results(tmp_path, monkeypatch):
    results = tmp_path / "RESULTS.md"
    results.write_text("<!-- golden-eval:start -->\nkeep me\n<!-- golden-eval:end -->\n")
    monkeypatch.setattr(H, "RESULTS_MD", results)
    run = tmp_path / "run.json"
    run.write_text(json.dumps({"meta": {"configs": {"base": {}, "cheap": {}}},
                               "rows": [_row("base", 0.8, 50), _row("cheap", 0.8, 40)]}))
    assert CL.main(["profile", "--sources", str(tmp_path), "--write"]) == 0
    assert CL.main(["compare", str(run), "--baseline", "base", "--write"]) == 0
    text = results.read_text()
    assert "keep me" in text and "<!-- agent-profile:start -->" in text and "<!-- cost-latency:start -->" in text
