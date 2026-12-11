"""Unit tests for evaluation/final_benchmark.py (portable records, metric definitions, aggregation, table)."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from research_analyst.evaluation import final_benchmark as FB

PAGE_A = "Aspirin reduces the risk of heart attack in adults over fifty according to a large randomized trial."
PAGE_B = "The Eiffel Tower in Paris was completed in 1889 for the World Fair and is made of wrought iron."


def _rec(report: str, refs: list[tuple[int, str]], sources: dict[str, str], **kw: object) -> dict:
    return {"side": "after", "query_id": "q1", "query": "q", "sample": 300, "wall_s": 10.0, "error": None,
            "final_report": report, "references": [{"n": n, "url": u, "title": ""} for n, u in refs],
            "facts": [], "sources": [{"url": u, "title": "", "text": t} for u, t in sources.items()],
            "citation_stats": {}, "usage": {}, "branch_failures": 0, **kw}


def test_record_from_state_is_plain_json_and_keeps_longest_source_text() -> None:
    short = SimpleNamespace(url="u1", title="T", full_text="", snippet="short")
    long_ = SimpleNamespace(url="u1", title="T", full_text="a much longer body text", snippet="s")
    fact = SimpleNamespace(content="c", source_url="u1", quote=None, passage_id=None)
    state = {"final_report": "R", "references": [{"n": "1", "url": "u1", "title": "T"}],
             "search_results": [short, long_], "extracted_facts": [fact], "citation_stats": {"quotes": 2},
             "usage_summary": {"calls": 3}, "routing_history": ["planner", "branch_failed | [x] read | boom", "writer"]}
    rec = FB.record_from_state(state, side="after", query_id="q1", query="q", sample=300, wall_s=1.234)
    json.dumps(rec)
    assert rec["sources"] == [{"url": "u1", "title": "T", "text": "a much longer body text"}]
    assert rec["references"][0]["n"] == 1
    assert rec["facts"] == [{"content": "c", "source_url": "u1", "quote": "", "passage_id": ""}]
    assert rec["branch_failures"] == 1 and rec["wall_s"] == 1.23


def test_report_cost_uses_list_prices_and_refuses_unknown_models() -> None:
    usage = {"by_model": {"gemini-3.5-flash": {"prompt_tokens": 1_000_000, "completion_tokens": 100_000}}}
    assert FB.report_cost(usage) == pytest.approx(1.50 + 0.90)
    assert FB.report_cost({"by_model": {"mystery-model": {"prompt_tokens": 1}}}) is None
    assert FB.report_cost({}) == 0.0


def test_quote_rate() -> None:
    assert FB.quote_rate({"citation_stats": {"quotes": 4, "quotes_verified": 3}}) == 0.75
    assert FB.quote_rate({"citation_stats": {}}) is None          # the before pipeline has no quotes


def test_misattribution_flags_a_claim_backed_by_the_other_source() -> None:
    claim = "Aspirin reduces the risk of heart attack in adults over fifty"
    refs, sources = [(1, "a"), (2, "b")], {"a": PAGE_A, "b": PAGE_B}
    right = FB.misattribution(_rec(f"## Findings\n\n{claim} [1].\n", refs, sources))
    wrong = FB.misattribution(_rec(f"## Findings\n\n{claim} [2].\n", refs, sources))
    assert right == (1, 0)
    assert wrong == (1, 1)


def test_misattribution_ignores_refs_without_source_text() -> None:
    rec = _rec("## Findings\n\nAspirin reduces heart attack risk in older adults [1].\n", [(1, "a")], {})
    assert FB.misattribution(rec) == (0, 0)


def _rows(side: str, values: dict[str, list[float]], key: str) -> list[dict]:
    return [{"side": side, "query_id": q, "sample": i, "metrics": {key: v}}
            for q, vs in values.items() for i, v in enumerate(vs)]


def test_summarize_flags_direction_and_significance() -> None:
    qs = [f"q{i}" for i in range(8)]
    before = _rows("before", {q: [0.2, 0.22, 0.21] for q in qs}, "unsupported_claim_rate")
    after = _rows("after", {q: [0.4, 0.42, 0.41] for q in qs}, "unsupported_claim_rate")
    s = {x["key"]: x for x in FB.summarize(before, after, n_boot=200)}["unsupported_claim_rate"]
    assert s["worse"] is True and s["significant"] is True
    assert s["diff"] == pytest.approx(0.2, abs=1e-9)
    assert s["diff_ci"][0] > 0
    lo, hi = s["before_ci"]
    assert lo <= s["before"] <= hi


def test_summarize_higher_is_better_and_missing_side() -> None:
    qs = ["q1", "q2", "q3"]
    before = _rows("before", {q: [0.5, 0.6] for q in qs}, "completeness")
    after = _rows("after", {q: [0.7, 0.8] for q in qs}, "completeness")
    out = {x["key"]: x for x in FB.summarize(before, after, n_boot=100)}
    assert out["completeness"]["worse"] is False
    assert out["quote_verified_rate"]["before"] is None and out["quote_verified_rate"]["worse"] is None


def test_p95_latency_statistic() -> None:
    groups = {"q1": [float(v) for v in range(1, 21)]}
    assert FB._stat(groups, "wall_s") == 19.0
    assert FB._stat(groups, "cost_usd") == pytest.approx(10.5)


def test_markdown_marks_worse_metrics() -> None:
    qs = [f"q{i}" for i in range(5)]
    before = _rows("before", {q: [10.0, 11.0] for q in qs}, "wall_s")
    after = _rows("after", {q: [20.0, 21.0] for q in qs}, "wall_s")
    meta = {"before_commit": "abc", "after_commit": "def", "queries": 5, "repeats": 2, "judge_model": "j",
            "n_before": 10, "n_after": 10, "errors_before": 0, "errors_after": 0}
    md = FB.markdown(FB.summarize(before, after, n_boot=100), meta)
    row = next(line for line in md.splitlines() if line.startswith("| P95 latency"))
    assert "**worse**" in row and "11s" in row and "21s" in row
    assert "| Quote-verified fact rate ↑ | n/a | n/a | n/a | – |" in md


def test_markdown_custom_labels_title_and_skipped_metric() -> None:
    qs = [f"q{i}" for i in range(4)]
    before = _rows("before", {q: [0.5, 0.5] for q in qs}, "completeness")
    after = _rows("after", {q: [0.6, 0.6] for q in qs}, "completeness")
    meta = {"before_commit": "a", "after_commit": "b", "queries": 4, "repeats": 2, "judge_model": "j",
            "n_before": 8, "n_after": 8, "errors_before": 0, "errors_after": 0, "title": "Ablation X",
            "intro": "Custom intro.", "labels": ("with retry", "no retry"), "skip": {"wall_s": "not measured"}}
    md = FB.markdown(FB.summarize(before, after, n_boot=50), meta)
    assert md.startswith("## Ablation X\n\nCustom intro.")
    assert "| metric | with retry [95% CI] | no retry [95% CI] | Δ (no retry − with retry) [95% CI] | |" in md
    assert "| P95 latency ↓ | not measured | | | |" in md
    assert "Reports scored: with retry 8" in md


def test_judge_sees_the_cited_sources_text_not_the_extracted_facts() -> None:
    rec = _rec("## Findings\nAspirin lowers heart attack risk in adults over fifty [1]. Paris has a tower [2].\n",
               [(1, "https://a"), (2, "https://b")], {"https://a": PAGE_A, "https://b": PAGE_B},
               facts=[{"content": "A misleading paraphrase of source one.", "source_url": "https://a", "quote": "",
                       "passage_id": ""}])
    seen: list = []

    def judge(messages, **kw):
        seen.append(messages[1]["content"])
        return json.dumps({"claims": [{"id": 1, "verdict": "supported"}], "coverage": [], "clarity": 4}), {}

    FB.judge_record(rec, (), judge)
    claims = seen[0].split("<claims>")[1].split("</claims>")[0]
    assert "[source 1] " + PAGE_A in claims
    assert "misleading paraphrase" not in claims
    assert "## Findings" not in claims                      # headings are not part of a claim


def test_long_source_text_is_cut_to_the_passages_that_match_the_claim() -> None:
    from research_analyst.evaluation import harness as H
    filler = "\n\n".join(f"Unrelated paragraph {i} about gardening tools and soil." for i in range(80))
    text = filler + "\n\nAspirin reduces heart attack risk in adults over fifty.\n\n" + filler
    ev = H.source_evidence("aspirin heart attack risk adults", text, budget=500)
    assert "Aspirin reduces heart attack risk" in ev and len(ev) <= 600


def test_frozen_calls_share_planner_and_rewrite_answers_and_pass_everything_else(tmp_path) -> None:
    from research_analyst.evaluation.frozen_calls import FrozenCalls
    calls: list = []

    def inner(prompt, **kw):
        calls.append(prompt)
        text = f"answer {len(calls)}"
        return (text, {"total_tokens": 7}) if kw.get("return_usage") else text

    planner = [{"role": "system", "content": "You are a research planning assistant.\nmore"},
               {"role": "user", "content": "Query: batteries"}]
    reader = [{"role": "system", "content": "You are a fact-extraction assistant."},
              {"role": "user", "content": "x"}]
    a, b = FrozenCalls(inner, tmp_path), FrozenCalls(inner, tmp_path)     # two sides, one store
    assert a(planner, return_usage=True) == ("answer 1", {"total_tokens": 7})
    assert b(planner) == "answer 1" and len(calls) == 1                 # replayed for the other side
    b.sample = 1
    assert b(planner) == "answer 2"                                       # another repeat samples its own plan
    assert a(reader) == "answer 3" and b(reader) == "answer 4"           # not shared: every side calls the model
    assert (a.recorded, b.replayed, b.recorded) == (1, 1, 1)
    streamed: list = []
    a(planner, on_text=streamed.append)
    assert streamed == ["answer 1"]


def test_drift_false_alarm_pairs_and_verdict_counts(monkeypatch) -> None:
    from research_analyst.evaluation import drift_false_alarms as D
    rec = _rec("Aspirin cuts heart attacks in older adults [1].", [(1, "https://a"), (2, "https://b")],
               {"https://a": PAGE_A, "https://b": PAGE_B},
               citation_stats={"citation_drift": [{"sentence": "Aspirin cuts heart attacks in older adults.",
                                                   "refs": [1, 3], "scores": {"1": 0.2, "3": 0.0}}]})
    pairs = D.flagged_pairs([rec, {**rec, "error": "boom"}])
    assert [(p["ref"], p["score"]) for p in pairs] == [(1, 0.2)]          # [3] has no source text: skipped
    seen: list = []

    def judge(messages, **kw):
        seen.append(messages[1]["content"])
        return json.dumps({"items": [{"id": 1, "verdict": "Supported"}]}), {}

    monkeypatch.setattr("research_analyst.llm.judge_info", lambda: {"judge_model": "claude-haiku-x"})
    assert D._judge_batch(pairs, judge) == ["supported"]
    assert PAGE_A in seen[0] and "SENTENCE: Aspirin cuts heart attacks" in seen[0]
    assert D.wilson(0, 0) is None and D.wilson(5, 10) == (0.2366, 0.7634)
