import asyncio
import json
import re

import pytest

from research_analyst.evaluation import harness as H
from tests.helpers import FakeLLM, make_search


def _points_in(user_msg: str) -> int:
    block = user_msg.split("<must_cover>")[1].split("</must_cover>")[0]
    return len(re.findall(r"^\[\d+\] ", block, flags=re.M))


def _judge_llm(claims_ok=True, provider="other", model="qwen/qwen3.8-27b", covered=None, seen=None):
    """Fake judge (default: a model family different from Gemini).  ``covered``: ids of must-cover points marked covered
    (default: all).  ``seen`` collects the user messages it was sent."""
    def gen(prompt, *, return_usage=False, **kw):
        user = prompt[1]["content"]
        if seen is not None:
            seen.append(user)
        n = user.count("CLAIM:")
        verdicts = [{"id": i, "verdict": "supported" if claims_ok else "unsupported"} for i in range(1, n + 1)]
        k = _points_in(user)
        coverage = [{"id": i, "covered": covered is None or i in covered} for i in range(1, k + 1)]
        out = json.dumps({"claims": verdicts, "coverage": coverage, "clarity": 5})
        return (out, {"provider": provider, "model": model, "total_tokens": 10}) if return_usage else out
    return gen


def _cited_fake():
    return FakeLLM(4, {
        "reader": lambda p, n: json.dumps({"facts": [{"source": 1, "content": "Machine learning shortens drug screening.", "confidence": 0.9}]}),
        "synth": lambda p, n: json.dumps({"synthesis": "Machine learning shortens early drug screening cycles. [F1]", "contradictions": [], "gaps": []}),
        "writer": lambda p, n: ("## Executive Summary\nShort.\n## Key Findings\n- Machine learning shortens early drug screening cycles [1]\n"
                                "## Detailed Analysis\nMachine learning shortens early drug screening cycles for many teams [1].\n"
                                "## Contradictions and Conflicting Evidence\nNone.\n## Knowledge Gaps and Limitations\n- limits"),
    })


def test_cached_llm_hits_on_identical_request_and_counts_new_tokens(tmp_path):
    inner = FakeLLM(4)
    c = H.CachedLLM(inner, tmp_path)
    msg = [{"role": "system", "content": "research writer"}, {"role": "user", "content": "x"}]
    a = c(msg, return_usage=True, json_mode=False)
    b = c(msg, return_usage=True, json_mode=False)
    assert a == b and c.hits == 1 and c.misses == 1 and inner.total == 1 and c.miss_tokens == 2
    c(msg, return_usage=True, json_mode=True)                       # different request -> miss
    assert c.misses == 2


def test_fixture_store_records_then_replays(tmp_path):
    calls = {"s": 0, "f": 0}
    live = make_search(2)

    async def live_search(q, **kw):
        calls["s"] += 1
        return await live(q, **kw)

    async def live_fetch(urls, **kw):
        calls["f"] += 1
        return dict.fromkeys(urls, "page text " * 20)

    st = H.FixtureStore(tmp_path, live_search, live_fetch)
    r1 = asyncio.run(st.search("q", sub_question="q"))
    r2 = asyncio.run(st.search("q", sub_question="q"))
    f1 = asyncio.run(st.fetch([r1[0].url]))
    f2 = asyncio.run(st.fetch([r1[0].url]))
    assert [x.url for x in r1] == [x.url for x in r2] and f1 == f2 and calls == {"s": 1, "f": 1}


def test_run_one_scores_a_report_without_touching_global_settings(monkeypatch, tmp_path):
    from research_analyst.config import current_settings, settings
    fake = _cited_fake()
    cached = H.CachedLLM(fake, tmp_path)
    monkeypatch.setattr("research_analyst.llm.generate", cached)
    monkeypatch.setattr("research_analyst.agents.searcher.search_web", make_search(2, snippet="Machine learning shortens drug screening cycles a lot."))
    global_obj = current_settings()
    before = global_obj.model_dump()
    assert settings.debate_max_rounds == 3                         # conftest default; the config overrides it to 0
    res = asyncio.run(H.run_one("What is X?", H.CONFIGS["no_debate"], must_cover=["drug screening", "costs"],
                                generate=_judge_llm(covered={1})))
    m = res["metrics"]
    assert current_settings() is global_obj and global_obj.model_dump() == before
    assert m["judge_faithfulness"] == 1.0 and m["judge_independent"] is True
    assert m["judge_completeness"] == 0.5 and m["judge_missed_points"] == ["costs"] and m["judge_must_cover_points"] == 2
    assert m["fact_fidelity"] == 1.0 and m["cited_ratio"] == 1.0 and m["debate_rounds"] == 0


def test_judge_flags_same_family_model_as_not_independent(monkeypatch):
    state = {"query": "q", "final_report": "## A\nMachine learning shortens early drug screening cycles a lot [1].\n## References\n[1] t - u",
             "references": [{"n": 1, "url": "https://a", "title": "t"}], "extracted_facts": []}
    out = H.judge_report(state, _judge_llm(provider="gemini", model="gemini-3.5-flash-lite"))
    assert out["judge_independent"] is False and out["unsupported_claims"] == 0


def test_second_config_reuses_cached_pipeline(monkeypatch, tmp_path):
    fake = _cited_fake()
    cached = H.CachedLLM(fake, tmp_path)
    monkeypatch.setattr("research_analyst.llm.generate", cached)
    monkeypatch.setattr("research_analyst.agents.searcher.search_web", make_search(2))
    asyncio.run(H.run_one("What is X?", H.CONFIGS["no_debate"], generate=_judge_llm()))
    misses_after_first = cached.misses
    asyncio.run(H.run_one("What is X?", H.CONFIGS["debate"], generate=_judge_llm()))
    # planner/reader/synth/writer prompts are identical when the critic approves -> only the critic call is new
    assert cached.misses - misses_after_first <= 2 and cached.hits >= 8


def test_aggregate_paired_deltas():
    rows = []
    for q, (a, b) in {"q1": (0.5, 0.8), "q2": (0.7, 0.7), "q3": (0.9, 0.6)}.items():
        rows.append({"query_id": q, "config": "no_debate", "metrics": {"judge_faithfulness": a, "uncited": 3, "judge_independent": True}})
        rows.append({"query_id": q, "config": "debate", "metrics": {"judge_faithfulness": b, "uncited": 1 if q != "q3" else 5, "judge_independent": True}})
    agg = H.aggregate(rows, "no_debate", "debate")
    p = agg["paired"]["judge_faithfulness"]
    assert (p["other_better"], p["other_worse"], p["ties"], p["n"]) == (1, 1, 1, 3) and p["mean_delta"] == 0.0
    u = agg["paired"]["uncited"]                                    # lower is better: 2 queries improved
    assert (u["other_better"], u["other_worse"]) == (2, 1)
    md = H.to_markdown(agg, "no_debate", "debate", {"models": "g", "judge_model": "j"})
    assert "Paired difference" in md and "judge model family differs from the generator in 6/6" in md


def test_cached_llm_does_not_forward_none_args(tmp_path):
    seen = {}

    def inner(prompt, **kw):
        seen.update(kw)
        return "ok", {"total_tokens": 1}

    H.CachedLLM(inner, tmp_path)("hello", return_usage=True)
    assert "tier" not in seen and "prefer" not in seen and seen["return_usage"] is True


def test_truncated_judge_is_an_error_not_a_zero_score():
    def truncated(prompt, *, return_usage=False, **kw):
        return ('{"claims": [{"id": 1, "verdict": "supp', {"provider": "gemini", "model": "gemini-3.5-flash-lite", "finish_reason": "length"})

    state = {"query": "q", "final_report": "## A\nMachine learning shortens early drug screening cycles a lot [1].\n## References\n[1] t - u",
             "references": [{"n": 1, "url": "https://a", "title": "t"}], "extracted_facts": []}
    with pytest.raises(ValueError, match="truncated"):
        H.judge_report(state, truncated)


def test_truncated_responses_are_not_cached(tmp_path):
    inner = lambda p, **kw: ("cut", {"finish_reason": "length", "total_tokens": 5})  # noqa: E731
    c = H.CachedLLM(inner, tmp_path)
    c("x", return_usage=True)
    c("x", return_usage=True)
    assert c.misses == 2 and c.hits == 0


def test_non_independent_judge_scores_are_excluded_from_aggregates():
    rows = [
        {"query_id": "q1", "config": "a", "metrics": {"judge_faithfulness": 0.9, "judge_independent": True}},
        {"query_id": "q1", "config": "b", "metrics": {"judge_faithfulness": 0.1, "judge_independent": False}},
    ]
    agg = H.aggregate(rows, "a", "b")
    assert agg["paired"]["judge_faithfulness"]["n"] == 0 and agg["configs"]["b"]["judge_faithfulness"] is None


def test_family_helper():
    assert H._family("openai/gpt-oss-120b") == "openai" and H._family("gemini-2.5-flash") == "google"
    assert H._independent("qwen/qwen3.8-27b") and H._independent("openai/gpt-oss-20b")
    assert not H._independent("gemini-3.5-flash-lite") and not H._independent("gemini-3.8-flash")   # Gemini-only project


# ── config objects: per-run overrides, never global mutation ──────────────────

def test_eval_config_rejects_unknown_settings_and_is_read_only():
    with pytest.raises(ValueError, match="debate_rounds_typo"):
        H.EvalConfig("bad", {"debate_rounds_typo": 1})
    cfg = H.EvalConfig("x", {"debate_max_rounds": 1})
    with pytest.raises(TypeError):
        cfg.overrides["debate_max_rounds"] = 5                     # type: ignore[index]
    with pytest.raises(KeyError, match="choose from"):
        H.get_config("nope")


def test_concurrent_runs_each_see_only_their_own_config(monkeypatch, tmp_path):
    """The old harness setattr'd the global settings, so two concurrent runs overwrote each other's config."""
    from research_analyst.config import settings
    monkeypatch.setattr("research_analyst.llm.generate", H.CachedLLM(_cited_fake(), tmp_path))
    seen: list[int] = []

    async def search(query, *, sub_question="", max_results=5):
        seen.append(max_results)
        await asyncio.sleep(0.01)                                  # interleave the two runs
        return await make_search(max_results)(query, sub_question=sub_question, max_results=max_results)

    monkeypatch.setattr("research_analyst.agents.searcher.search_web", search)
    a = H.EvalConfig("a", {"search_max_results": 2, "debate_max_rounds": 0, "grounding_judge": False})
    b = H.EvalConfig("b", {"search_max_results": 4, "debate_max_rounds": 0, "grounding_judge": False})
    default = settings.search_max_results

    async def both():
        return await asyncio.gather(H.run_one("Question A?", a, generate=_judge_llm()),
                                    H.run_one("Question B?", b, generate=_judge_llm()))

    ra, rb = asyncio.run(both())
    per_subq = lambda st: max(sum(1 for r in st["search_results"] if r.sub_question == q) for q in st["sub_questions"])  # noqa: E731
    assert per_subq(ra["state"]) == 2 and per_subq(rb["state"]) == 4
    assert sorted(set(seen)) == [2, 4] and settings.search_max_results == default


# ── fixtures: pages, arXiv results and arXiv paper text ───────────────────────

def test_fixture_store_records_and_replays_arxiv_results_and_pdf_text(tmp_path):
    calls = {"arxiv": 0, "pdf": 0}
    paper = make_search(2)

    async def live_arxiv(q, **kw):
        calls["arxiv"] += 1
        return await paper(q, **kw)

    async def live_pdf(url):
        calls["pdf"] += 1
        return None if url.endswith("missing") else f"full text of {url}"

    st = H.FixtureStore(tmp_path, live_arxiv=live_arxiv, live_pdf=live_pdf)
    a1 = asyncio.run(st.arxiv("transformers", sub_question="sq", max_results=2))
    a2 = asyncio.run(st.arxiv("transformers", sub_question="sq", max_results=2))
    asyncio.run(st.arxiv("transformers", sub_question="other sub-question", max_results=2))   # reranked differently: own key
    p1 = asyncio.run(st.pdf_text("https://arxiv.org/abs/1"))
    p2 = asyncio.run(st.pdf_text("https://arxiv.org/abs/1"))
    n1 = asyncio.run(st.pdf_text("https://arxiv.org/abs/missing"))
    n2 = asyncio.run(st.pdf_text("https://arxiv.org/abs/missing"))   # a recorded failure replays as a failure
    assert [r.url for r in a1] == [r.url for r in a2] and p1 == p2 == "full text of https://arxiv.org/abs/1"
    assert n1 is None and n2 is None and calls == {"arxiv": 2, "pdf": 2}
    assert len(list(tmp_path.glob("arxiv_*.json"))) == 2 and len(list(tmp_path.glob("pdf_*.json"))) == 2
    assert not list(tmp_path.glob(".*.tmp"))                       # atomic writes leave no temp files


def test_failed_page_fetch_is_recorded_and_not_retried(tmp_path):
    calls = []

    async def live_fetch(urls, **kw):
        calls.append(list(urls))
        return {"https://ok": "page text " * 10}

    st = H.FixtureStore(tmp_path, live_fetch=live_fetch)
    first = asyncio.run(st.fetch(["https://ok", "https://blocked"]))
    second = asyncio.run(st.fetch(["https://ok", "https://blocked"]))
    assert first == second == {"https://ok": "page text " * 10} and calls == [["https://ok", "https://blocked"]]


def test_replay_only_store_refuses_to_go_live(tmp_path):
    st = H.FixtureStore(tmp_path)                                  # no live functions at all
    for coro in (st.search("q"), st.arxiv("q"), st.fetch(["https://x"]), st.pdf_text("https://arxiv.org/abs/1")):
        with pytest.raises(H.FixtureMissing, match="replay-only"):
            asyncio.run(coro)


def test_install_routes_searcher_and_react_reads_through_the_store_and_restores(tmp_path):
    import research_analyst.agents.react_search as RS
    import research_analyst.agents.searcher as S
    originals = (S.search_web, S.fetch_many, S.search_arxiv, S.fetch_pdf_text, RS.search_web, RS.fetch_many, RS.search_arxiv)
    st = H.FixtureStore(tmp_path)
    with st.install():
        assert S.fetch_pdf_text == st.pdf_text and S.search_arxiv == st.arxiv and RS.fetch_many == st.fetch
        assert S.search_web == st.search == RS.search_web
    assert (S.search_web, S.fetch_many, S.search_arxiv, S.fetch_pdf_text, RS.search_web, RS.fetch_many, RS.search_arxiv) == originals


def test_full_run_replays_identically_from_fixtures(monkeypatch, tmp_path):
    """Record once, then a replay-only store reproduces the same evidence with no live calls."""
    monkeypatch.setattr("research_analyst.llm.generate", H.CachedLLM(_cited_fake(), tmp_path / "cache"))
    live_calls: list[str] = []
    rec = H.FixtureStore(tmp_path / "fx", live_search=make_search(2, calls=live_calls),
                         live_fetch=lambda urls, **kw: _pages(urls))
    cfg = H.EvalConfig("fetch", {"debate_max_rounds": 0, "grounding_judge": False, "fetch_pages": True})
    with rec.install():
        first = asyncio.run(H.run_one("What is X?", cfg, generate=_judge_llm()))
    with H.FixtureStore(tmp_path / "fx").install():                # replay-only
        second = asyncio.run(H.run_one("What is X?", cfg, generate=_judge_llm()))
    ev = lambda r: sorted((x.url, x.full_text) for x in r["state"]["search_results"])  # noqa: E731
    assert live_calls and rec.recorded > 0 and ev(first) == ev(second)
    assert any(t for _, t in ev(first))                            # page text was fetched, recorded and replayed


async def _pages(urls):
    return {u: f"This aspect of the topic is explained on page {u}: machine learning shortens drug screening. " * 5 for u in urls}


# ── repeats: separate LLM samples, cached ─────────────────────────────────────

def test_repeat_index_gets_its_own_cache_slot_and_repeat_zero_keeps_old_keys(tmp_path):
    inner = FakeLLM(4)
    c = H.CachedLLM(inner, tmp_path)
    msg = [{"role": "system", "content": "research writer"}, {"role": "user", "content": "x"}]
    c(msg, return_usage=True)
    old_key = H._h(msg, None, None, None, None, False, None, None)
    assert (tmp_path / f"{old_key}.json").exists()                 # historical cache files stay valid
    token = H._SAMPLE.set(1)
    try:
        c(msg, return_usage=True)
        c(msg, return_usage=True)
    finally:
        H._SAMPLE.reset(token)
    assert c.misses == 2 and c.hits == 1


# ── judge: completeness over the FULL report ──────────────────────────────────

def test_completeness_is_the_fraction_of_must_cover_points_and_uses_the_full_report():
    tail = "TAIL-MARKER about storage costs"
    report = ("## A\nMachine learning shortens early drug screening cycles a lot [1].\n" + "filler words. " * 800
              + f"\n{tail}\n## References\n[1] t - u")
    assert len(report) > 6000
    state = {"query": "q", "final_report": report, "references": [{"n": 1, "url": "https://a", "title": "t"}],
             "extracted_facts": []}
    seen: list[str] = []
    out = H.judge_report(state, _judge_llm(covered={1, 3}, seen=seen), must_cover=["a", "b", "c", "d"])
    assert tail in seen[0]
    assert out["completeness"] == 0.5 and out["covered_points"] == 2 and out["missed_points"] == ["b", "d"]
    assert out["faithfulness"] == 1.0 and out["tokens"] == 10


def test_completeness_is_none_without_must_cover_points_and_report_without_claims_is_still_scored():
    state = {"query": "q", "final_report": "## A\nNo citations here.\n", "references": [], "extracted_facts": []}
    assert H.judge_report(state, _judge_llm())["completeness"] is None             # nothing to judge: no call
    out = H.judge_report(state, _judge_llm(covered=set()), must_cover=["x", "y"])
    assert out["completeness"] == 0.0 and out["faithfulness"] is None and out["judged_claims"] == 0


def test_judge_without_coverage_verdicts_is_an_error():
    def no_cov(prompt, *, return_usage=False, **kw):
        return json.dumps({"claims": [], "clarity": 4}), {"model": "qwen/x"}

    state = {"query": "q", "final_report": "## A\nNo citations here.\n", "references": [], "extracted_facts": []}
    with pytest.raises(ValueError, match="must-cover"):
        H.judge_report(state, no_cov, must_cover=["x"])


# ── bootstrap CIs over repeats ────────────────────────────────────────────────

def test_bootstrap_ci_is_deterministic_and_brackets_the_mean():
    groups = [[0.2, 0.3, 0.25], [0.6, 0.7, 0.65], [0.4, 0.5, 0.45], [0.9, 0.8, 0.85]]
    ci = H.bootstrap_ci(groups, n_boot=1000, seed=1)
    assert ci == H.bootstrap_ci(groups, n_boot=1000, seed=1)
    mean = sum(sum(g) / len(g) for g in groups) / len(groups)
    assert ci is not None and ci[0] < mean < ci[1] and ci[0] >= 0.2 and ci[1] <= 0.9
    assert H.bootstrap_ci([[0.5, 0.5], [0.5]]) == (0.5, 0.5)       # no spread, no width
    assert H.bootstrap_ci([]) is None and H.bootstrap_ci([[]]) is None
    wide = H.bootstrap_ci([[0.0, 1.0]] * 4, n_boot=1000)
    narrow = H.bootstrap_ci([[0.49, 0.51]] * 4, n_boot=1000)
    assert wide and narrow and (wide[1] - wide[0]) > (narrow[1] - narrow[0])


def test_aggregate_with_repeats_reports_means_cis_and_paired_deltas():
    rows = []
    for q, base_vals in {"q1": [0.5, 0.6, 0.7], "q2": [0.4, 0.4, 0.4], "q3": [0.8, 0.7, 0.9]}.items():
        for k, v in enumerate(base_vals):
            rows.append({"query_id": q, "config": "a", "sample": k,
                         "metrics": {"judge_faithfulness": v, "thinking_tokens": 100 + k, "judge_independent": True}})
            rows.append({"query_id": q, "config": "b", "sample": k,
                         "metrics": {"judge_faithfulness": v + 0.1, "thinking_tokens": 50, "judge_independent": True}})
    agg = H.aggregate(rows, "a", "b", n_boot=500)
    assert agg["repeats"] == 3 and agg["n_queries"] == 3
    assert agg["configs"]["a"]["judge_faithfulness"] == 0.6 and agg["configs"]["a"]["thinking_tokens"] == 101
    lo, hi = agg["ci95"]["a"]["judge_faithfulness"]
    assert lo < 0.6 < hi
    p = agg["paired"]["judge_faithfulness"]
    assert p["mean_delta"] == 0.1 and p["ci95"] == [0.1, 0.1] and p["other_better"] == 3 and p["n_pairs"] == 9
    md = H.to_markdown(agg, "a", "b", {"models": "g", "judge_model": "j"})
    assert "run **3×**" in md and "0.6 [" in md and "95% bootstrap CI" in md


def test_aggregate_pairs_only_repeats_present_for_both_configs():
    rows = [{"query_id": "q1", "config": "a", "sample": 0, "metrics": {"cited_ratio": 0.5}},
            {"query_id": "q1", "config": "a", "sample": 1, "metrics": {"cited_ratio": 0.9}},
            {"query_id": "q1", "config": "b", "sample": 0, "metrics": {"cited_ratio": 0.7}}]
    p = H.aggregate(rows, "a", "b", n_boot=100)["paired"]["cited_ratio"]
    assert p["mean_delta"] == 0.2 and p["n_pairs"] == 1


# ── golden set ────────────────────────────────────────────────────────────────

def test_golden_set_has_15_public_questions_with_4_to_6_must_cover_points():
    golden = H.load_golden()
    assert len(golden) == 15 and len({q["id"] for q in golden}) == 15
    for q in golden:
        assert q["query"].strip().endswith("?")
        assert 4 <= len(q["must_cover"]) <= 6, q["id"]
        assert all(isinstance(p, str) and len(p) > 10 for p in q["must_cover"])
        assert len(set(q["must_cover"])) == len(q["must_cover"])


def test_load_golden_rejects_duplicate_ids(tmp_path):
    p = tmp_path / "g.json"
    p.write_text(json.dumps([{"id": "a", "query": "x?", "must_cover": []}] * 2))
    with pytest.raises(ValueError, match="duplicate"):
        H.load_golden(p)


# ── judge provider/model recorded on every evaluation result ─────────────────

def test_every_judge_result_records_provider_model_and_endpoint(monkeypatch):
    from research_analyst.config import settings
    state = {"query": "q", "final_report": "## A\nNo citations here.\n", "references": [], "extracted_facts": []}
    blank = H.judge_report(state, _judge_llm())                         # nothing to judge, still recorded
    assert (blank["judge_provider"], blank["judge_model"], blank["judge_endpoint"]) == ("gemini", settings.gemini_fast_model, "gemini")
    monkeypatch.setattr(settings, "judge_provider", "anthropic")
    monkeypatch.setattr(settings, "judge_model", "claude-opus-5-5")
    seen = {}

    def gen(prompt, *, return_usage=False, **kw):
        seen.update(kw)
        return json.dumps({"claims": [], "coverage": [{"id": 1, "covered": True}], "clarity": 4}), \
            {"total_tokens": 7, "prompt_tokens": 5, "completion_tokens": 2}    # a provider that names nothing
    out = H.judge_report(state, gen, must_cover=["x"])
    assert seen["model"] == "claude-opus-5-5"
    assert (out["judge_provider"], out["judge_model"], out["judge_endpoint"]) == ("anthropic", "claude-opus-5-5", "unconfigured")
    assert out["judge_independent"] is True and out["cost_usd"] == pytest.approx((5 * 4 + 2 * 20) / 1e6)


def test_run_eval_row_carries_judge_and_claim_payload():
    from research_analyst.evaluation import run_eval
    from research_analyst.models.search_result import SearchResult
    st = {"query": "q", "final_report": "## A\nMachine learning shortens early drug screening cycles a lot [1].\n## References\n[1] t",
          "references": [{"n": 1, "url": "https://a", "title": "t"}],
          "search_results": [SearchResult(sub_question="q", url="https://a", title="t", snippet="s", full_text="ML shortens screening.")],
          "extracted_facts": []}
    v = run_eval._verify_of(st)
    assert v["query"] == "q" and v["claims"][0]["refs"] == [1] and "1" in v["evidence"]


def test_results_sections_do_not_erase_each_other(tmp_path):
    p = tmp_path / "RESULTS.md"
    p.write_text("# Evaluation results\nold golden table\n")               # legacy, unmarked
    H.write_results_section("judge-stress-test", "## stress v1", p)
    text = p.read_text()
    assert "old golden table" in text and "<!-- golden-eval:start -->" in text and "## stress v1" in text
    H.write_results_section("golden-eval", "# new golden", p)
    H.write_results_section("judge-stress-test", "## stress v2", p)
    text = p.read_text()
    assert "old golden table" not in text and "# new golden" in text and "## stress v2" in text and "stress v1" not in text
    assert text.index("# new golden") < text.index("## stress v2") and text.count("judge-stress-test:start") == 1
    fresh = tmp_path / "new.md"
    H.write_results_section("golden-eval", "# only", fresh)
    assert fresh.read_text().startswith("<!-- golden-eval:start -->")
