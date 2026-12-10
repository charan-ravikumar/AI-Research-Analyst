import json

import pytest

from research_analyst.config import settings
from research_analyst.observability.usage import BudgetExceeded, estimate_cost, tracker
from tests.helpers import FakeLLM, make_search


def u(model="m", p=100, c=50, fr="stop"):
    return {"model": model, "prompt_tokens": p, "completion_tokens": c, "total_tokens": p + c, "finish_reason": fr}


def test_tracker_aggregates_by_agent_and_model():
    tracker.record("s", "reader", u("small", 100, 10))
    tracker.record("s", "reader", u("small", 200, 20))
    tracker.record("s", "writer", u("big", 300, 300, fr="length"))
    s = tracker.summary("s")
    assert s["calls"] == 3 and s["total_tokens"] == 110 + 220 + 600
    assert s["by_agent"]["reader"]["calls"] == 2 and s["by_model"]["big"]["completion_tokens"] == 300
    assert s["truncated_calls"] == 1 and s["estimated_cost_usd"] is None


def test_cost_estimate_from_price_table(monkeypatch):
    monkeypatch.setattr(settings, "llm_price_per_1m_tokens", json.dumps({"small": [1.0, 2.0]}))
    tracker.record("s", "a", u("small", 1_000_000, 500_000))
    tracker.record("s", "a", u("other", 10, 10))
    s = tracker.summary("s")
    assert s["estimated_cost_usd"] == pytest.approx(2.0) and s["unpriced_models"] == ["other"]
    assert estimate_cost(u("small", 1_000_000, 0)) == pytest.approx(1.0) and estimate_cost(u("zzz")) is None


def test_bad_price_table_is_ignored(monkeypatch):
    monkeypatch.setattr(settings, "llm_price_per_1m_tokens", "not json")
    tracker.record("s", "a", u())
    assert tracker.summary("s")["estimated_cost_usd"] is None


def test_budget_check(monkeypatch):
    monkeypatch.setattr(settings, "token_budget_per_run", 100)
    tracker.check("s")                         # nothing spent yet
    tracker.record("s", "a", u(p=60, c=40))
    with pytest.raises(BudgetExceeded):
        tracker.check("s")
    tracker.check("other-session")             # budgets are per session


def test_sessions_are_bounded():
    for i in range(tracker._MAX_SESSIONS + 20):
        tracker.record(f"s{i}", "a", u())
    assert len(tracker._s) == tracker._MAX_SESSIONS


def test_run_reports_usage_summary(run_graph):
    res = run_graph(FakeLLM(4), make_search(2))
    s = res["usage_summary"]
    assert s["calls"] == 1 + 4 + 4 + 1 + 1 and s["by_agent"]["reader"]["calls"] == 4
    assert tracker.total(res["session_id"]) == 0          # popped after the run (memory node)


def test_budget_exhaustion_degrades_instead_of_failing(run_graph, monkeypatch):
    # fake usage is 2 tokens/call: planner(2)+4 readers+4 synth = 18 tokens before the debate starts
    monkeypatch.setattr(settings, "token_budget_per_run", 18)
    res = run_graph(FakeLLM(4), make_search(2))
    assert res["debate_budget_exhausted"] is True and res["final_report"]
    assert any("BUDGET_EXHAUSTED" in r for r in res["routing_history"])


def test_budget_exhausted_before_branches_fails_run_clearly(run_graph, monkeypatch):
    monkeypatch.setattr(settings, "token_budget_per_run", 2)       # planner spends it all
    with pytest.raises(RuntimeError, match="research branch"):
        run_graph(FakeLLM(4), make_search(2))


def test_writer_note_when_budget_exhausted(run_graph, monkeypatch):
    monkeypatch.setattr(settings, "token_budget_per_run", 18)
    fake = FakeLLM(4)
    run_graph(fake, make_search(2))
    writer_prompt = [p for r, p in fake.prompts if r == "writer"][0][1]["content"]
    assert "token budget was exhausted" in writer_prompt


# ── Gemini thinking tokens ────────────────────────────────────────────────────

def test_thinking_tokens_are_counted_and_priced_as_output(monkeypatch):
    monkeypatch.setattr(settings, "llm_price_per_1m_tokens", json.dumps({"g": [1.0, 4.0]}))
    call = {"model": "g", "prompt_tokens": 1_000_000, "completion_tokens": 250_000, "thinking_tokens": 750_000,
            "total_tokens": 2_000_000}
    assert estimate_cost(call) == pytest.approx(1.0 + 4.0)            # (250k + 750k) output tokens at $4/1M
    tracker.record("think", "writer", call)
    tracker.record("think", "reader", {"model": "g", "prompt_tokens": 10, "completion_tokens": 5, "thinking_tokens": 20})
    s = tracker.summary("think")
    assert s["thinking_tokens"] == 750_020 and s["by_agent"]["reader"]["thinking_tokens"] == 20
    assert s["by_agent"]["reader"]["total_tokens"] == 35                 # no total reported: prompt + answer + thinking
    assert s["estimated_cost_usd"] == pytest.approx(5.0 + (10 + 4 * 25) / 1e6)
    tracker.pop("think")


def test_restored_counters_from_before_thinking_tokens_still_accumulate():
    old = {"all": {"calls": 1, "prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2, "latency_s": 0.0},
           "by_agent": {}, "by_model": {}, "by_key": {}, "truncated_calls": 0}
    tracker.restore("old-export", old)
    tracker.record("old-export", "a", {"model": "m", "prompt_tokens": 1, "completion_tokens": 1, "thinking_tokens": 3})
    assert tracker.summary("old-export")["thinking_tokens"] == 3
    tracker.pop("old-export")


def test_gemini_usage_reports_thoughts_token_count():
    from types import SimpleNamespace

    from research_analyst.llm.gemini_client import _finish_and_usage
    um = SimpleNamespace(prompt_token_count=10, candidates_token_count=5, thoughts_token_count=40, total_token_count=55)
    usage = _finish_and_usage(SimpleNamespace(candidates=[], usage_metadata=um), "gemini-x", 0.1)
    assert usage["thinking_tokens"] == 40 and usage["completion_tokens"] == 5 and usage["total_tokens"] == 55
    no_thinking = SimpleNamespace(prompt_token_count=1, candidates_token_count=1, thoughts_token_count=None, total_token_count=2)
    assert _finish_and_usage(SimpleNamespace(candidates=[], usage_metadata=no_thinking), "m", 0)["thinking_tokens"] is None
