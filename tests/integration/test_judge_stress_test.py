"""Judge stress test, fully offline: claims from saved bundles, code-made and LLM-made damage (with checks), consensus
filtering, per-judge catch / false-flag rates and cost, and the RESULTS.md table."""
import asyncio
import json
import re

import pytest

from research_analyst.evaluation import harness as H
from research_analyst.evaluation import judge_stress_test as J

EVIDENCE = {
    "1": {"title": "Battery review", "url": "https://a", "text": "Solid-state cells reached Technology Readiness Level 4 "
          "in 2026. Pilot lines produce 40 percent more energy density than liquid cells.", "facts": []},
    "2": {"title": "Cost study", "url": "https://b", "text": "Manufacturing costs remain several times higher than "
          "conventional lithium-ion production.", "facts": ["Costs are several times higher."]},
    "3": {"title": "Unrelated", "url": "https://c", "text": "Coral reefs host a quarter of marine species and suffer "
          "from bleaching events.", "facts": []},
    "4": {"title": "Empty", "url": "https://d", "text": "", "facts": []},
}
CLAIMS = [
    {"id": 1, "text": "Solid-state cells reached Technology Readiness Level 4 in 2026", "refs": [1]},
    {"id": 2, "text": "Manufacturing costs remain several times higher than conventional production", "refs": [2]},
    {"id": 3, "text": "Pilot lines produce 40 percent more energy density than liquid cells", "refs": [1]},
    {"id": 4, "text": "A claim whose only source has no text at all is skipped", "refs": [4]},
]


def write_bundle(tmp_path, claims=CLAIMS, name="bundle.json"):
    p = tmp_path / name
    p.write_text(json.dumps({"question": "How close are solid-state batteries?", "verify": {"claims": claims, "evidence": EVIDENCE}}))
    return p


# ── loading ──────────────────────────────────────────────────────────────────

def test_load_claims_from_gallery_bundles_and_eval_rows_dedupes_and_skips_missing_evidence(tmp_path):
    write_bundle(tmp_path)
    (tmp_path / "eval.json").write_text(json.dumps({"rows": [
        {"query_id": "q1", "config": "no_debate", "sample": 0, "verify": {"query": "q", "claims": CLAIMS[:1] + [
            {"id": 9, "text": "Costs are several times higher than conventional lithium-ion production today", "refs": [2]}],
            "evidence": EVIDENCE}},
        {"query_id": "q2", "config": "x", "metrics": {}}]}))                       # older rows without claims: ignored
    (tmp_path / "broken.json").write_text("{not json")
    claims = J.load_claims([tmp_path])
    texts = [c.text for c in claims]
    assert len(texts) == 4 and len(set(texts)) == 4                             # claim 1 appears twice: kept once
    assert not any("no text at all" in t for t in texts)
    assert claims[0].key == "bundle#1" and claims[-1].key == "eval/q1/no_debate/0#9"


def test_real_gallery_bundles_load():
    claims = J.load_claims([J.DEFAULT_SOURCES[0]])
    assert claims and all(c.refs and c.evidence for c in claims)


# ── code-made damage ─────────────────────────────────────────────────────────

def test_change_number_picks_a_value_no_source_states():
    ev = EVIDENCE["1"]["text"]
    new, note = J.change_number(CLAIMS[0]["text"], ev)
    assert note == "4 -> 6" and "Level 6" in new and "2026" in new             # "6" inside "2026" is not a mention
    new, note = J.change_number(CLAIMS[2]["text"], ev)
    assert note == "40 -> 60" and "60 percent" in new
    assert J.change_number("No numbers here at all, only words", ev) is None


def test_change_number_handles_years_decimals_and_thousands():
    assert J.change_number("It launched in 2021 widely", "launched 2021")[1] == "2021 -> 2024"
    assert J.change_number("Efficiency was 2.5 times higher", "2.5 times")[1] == "2.5 -> 3.8"
    assert J.change_number("About 12,000 units shipped", "12,000 units")[1] == "12,000 -> 18,000"


def test_swap_source_picks_an_unrelated_source_of_the_same_report(tmp_path):
    claim = J.load_claims([write_bundle(tmp_path)])[1]
    refs, note = J.swap_source(claim)
    assert refs in {(1,), (3,)} and "instead of [2]" in note and "overlap 0.00" in note   # 1 and 3 both share no words
    related = J.SourceClaim("k", "o", "q", "Costs remain several times higher", (2,), {"2": EVIDENCE["2"], "5": EVIDENCE["2"]})
    assert J.swap_source(related) is None                                       # the only other source says the same


# ── LLM-made damage, checked in code ─────────────────────────────────────────

@pytest.mark.parametrize(("edited", "kind", "ok"), [
    ("Manufacturing costs do not remain several times higher than conventional production", "negation", True),
    ("Manufacturing costs remain several times higher than conventional production", "negation", False),   # unchanged
    ("Manufacturing costs always remain several times higher than conventional production", "negation", False),
    ("Manufacturing costs always remain several times higher than conventional production", "absolute", True),
    ("Manufacturing costs aren't several times higher than conventional production", "negation", True),
    ("Battery makers never managed to reduce what it costs to produce cells compared with older plants", "negation", False),
])
def test_check_edit(edited, kind, ok):
    assert (J.check_edit(CLAIMS[1]["text"], edited, kind) == "") is ok


def fake_editor(calls=None):
    def ed(messages, **kw):
        if calls is not None:
            calls.append(kw["model"])
        claim = re.search(r"<claim>(.*)</claim>", messages[1]["content"]).group(1)
        negation = "OPPOSITE" in messages[0]["content"]
        words = claim.split()
        words.insert(2, "not" if negation else "always")
        return json.dumps({"edited": " ".join(words)}), {"total_tokens": 3, "model": kw["model"]}
    return ed


def test_llm_edit_accepts_a_verified_edit_and_rejects_a_bad_one():
    calls = []
    edited, why = J.llm_edit(CLAIMS[1]["text"], "negation", fake_editor(calls))
    assert why == "" and " not " in edited and calls == ["claude-sonnet-5-5"]
    same = lambda m, **kw: (json.dumps({"edited": CLAIMS[1]["text"]}), {})  # noqa: E731
    assert J.llm_edit(CLAIMS[1]["text"], "absolute", same) == ("", "unchanged")
    broken = lambda m, **kw: (_ for _ in ()).throw(RuntimeError("boom"))  # noqa: E731
    assert J.llm_edit(CLAIMS[1]["text"], "absolute", broken)[1].startswith("editor failed")


def test_make_cases_builds_every_kind_with_notes(tmp_path):
    claim = J.load_claims([write_bundle(tmp_path)])[0]
    cases, skipped = J.make_cases(claim, fake_editor())
    assert [c.kind for c in cases] == ["original", "number", "source_swap", "negation", "absolute"] and skipped == {}
    assert all(c.damaged for c in cases[1:]) and not cases[0].damaged
    _, skipped = J.make_cases(J.load_claims([write_bundle(tmp_path)])[1], None)
    assert set(skipped) == {"number", "negation", "absolute"}


# ── judging ──────────────────────────────────────────────────────────────────

def lexical_judge(prompt_messages):
    """A rule-based stand-in for a good judge: numbers must appear in the evidence, no added negation/absolute word,
    and most claim words must be in the cited evidence."""
    user = prompt_messages[1]["content"]
    claim = re.search(r"<claims>\n1\. (.*?)  \(cites", user).group(1)
    evidence = user.split("<evidence>")[1]
    words = set(J._words(claim))
    nums = re.findall(r"\d+(?:\.\d+)?", claim)
    bad = (any(not J._mentions(n, evidence) for n in nums) or J._count(J._words(claim), "negation")
           or J._count(J._words(claim), "absolute")
           or len(words & set(J._words(evidence))) / max(len(words), 1) < 0.6)
    return "unsupported" if bad else "supported"


def fake_judge(policy, *, consensus_answer="supported", log=None):
    """policy: "lexical" | "supported" | "unsupported" | "garbage".  In cache slot 0 (the consensus pass) every judge
    answers ``consensus_answer`` (a callable of the claim text, or a constant)."""
    def gen(messages, **kw):
        if log is not None:
            log.append((H._SAMPLE.get(), kw.get("model")))
        if H._SAMPLE.get() == 0:
            claim = re.search(r"<claims>\n1\. (.*?)  \(cites", messages[1]["content"]).group(1)
            v = consensus_answer(claim) if callable(consensus_answer) else consensus_answer
        elif policy == "garbage":
            return "not json", {"total_tokens": 1, "model": kw.get("model")}
        else:
            v = lexical_judge(messages) if policy == "lexical" else policy
        out = json.dumps({"verdicts": [{"id": 1, "verdict": v, "supporting_refs": [], "reason": "r"}]})
        return out, {"total_tokens": 10, "prompt_tokens": 8, "completion_tokens": 2, "model": kw.get("model")}
    return gen


SPECS = [J.JudgeSpec("gemini", "gemini", "gemini-fast"), J.JudgeSpec("haiku", "anthropic", "claude-haiku-5-5"),
         J.JudgeSpec("sonnet", "anthropic", "claude-sonnet-5-5"), J.JudgeSpec("opus", "anthropic", "claude-opus-5-5")]


def test_judge_case_retries_bad_json_and_sums_cost():
    answers = iter(["oops", json.dumps({"verdicts": [{"id": 1, "verdict": "partial", "supporting_refs": [1], "reason": "x"}]})])
    gen = lambda m, **kw: (next(answers), {"total_tokens": 100, "prompt_tokens": 60, "completion_tokens": 40,  # noqa: E731
                                           "model": "claude-haiku-5-5"})
    case = J.Case("c", "k", "number", "text", (1,), EVIDENCE)
    j = J.judge_case(case, SPECS[1], gen)
    assert j.verdict == "partial" and j.tokens == 200 and j.cost_usd == pytest.approx(2 * (60 * 0.1 + 40 * 0.5) / 1e6)
    unpriced = J.judge_case(case, SPECS[0], fake_judge("supported"))
    assert unpriced.verdict == "supported" and unpriced.cost_usd is None                 # Gemini: no price configured
    failing = J.judge_case(case, SPECS[1], lambda m, **kw: (_ for _ in ()).throw(RuntimeError("down")))
    assert failing.verdict is None and "down" in failing.error


def test_run_stress_end_to_end_with_fake_judges(tmp_path):
    src = write_bundle(tmp_path)
    log: list = []
    opus_disagrees = lambda claim: "partial" if claim.startswith("Pilot lines") else "supported"  # noqa: E731
    gens = {"gemini": fake_judge("lexical"), "haiku": fake_judge("supported"),
            "sonnet": fake_judge("unsupported", log=log), "opus": fake_judge("garbage", consensus_answer=opus_disagrees)}
    rec = asyncio.run(J.run_stress([src], judges=SPECS, generators=gens, consensus=SPECS[2:], editor=fake_editor(),
                                   max_claims=0, concurrency=3))
    meta, rows = rec["meta"], {r["judge"]: r for r in rec["summary"]}
    assert meta["candidate_claims"] == 3 and meta["clean_claims"] == 2              # opus rejected claim 3
    assert meta["damaged_by_kind"] == {"number": 1, "source_swap": 2, "negation": 2, "absolute": 2}
    assert {s for s, _ in log} == {0, 1}                                            # consensus and judging: separate calls
    g = rows["gemini"]                                                              # the rule-based judge catches all
    assert (g["damaged_caught"], g["damaged_n"], g["originals_flagged"], g["originals_n"]) == (7, 7, 0, 2)
    assert g["by_kind"]["source_swap"] == {"caught": 2, "n": 2} and g["cost_usd"] is None
    h = rows["haiku"]                                                               # says "supported" to everything
    assert (h["damaged_caught"], h["originals_flagged"], h["errors"]) == (0, 0, 0) and h["cost_usd"] > 0
    s = rows["sonnet"]                                                              # flags everything
    assert (s["damaged_caught"], s["damaged_n"], s["originals_flagged"]) == (7, 7, 2)
    o = rows["opus"]                                                                # never parseable
    assert o["errors"] == 9 and o["damaged_n"] == 0 and o["caught_ci95"] is None
    numbers = [c for c in rec["cases"] if c["kind"] == "number"]
    assert numbers[0]["note"] == "4 -> 6" and set(numbers[0]["verdicts"]) == {"gemini", "haiku", "sonnet", "opus"}

    md = J.to_markdown(rec["summary"], meta)
    assert "| judge | damaged caught |" in md and "| gemini | 100% (7/7)" in md and "| haiku | 0% (0/7)" in md
    assert "unpriced" in md and "Sonnet wrote the negation/absolute edits" in md
    out = tmp_path / "RESULTS.md"
    H.write_results_section("judge-stress-test", md, out)
    assert "judge-stress-test:start" in out.read_text()


def test_wilson_interval():
    assert J.wilson(0, 0) is None
    lo, hi = J.wilson(7, 7)
    assert hi == 1.0 and 0.6 < lo < 0.7
    lo, hi = J.wilson(5, 10)
    assert lo < 0.5 < hi and hi - 0.5 == pytest.approx(0.5 - lo, abs=1e-9)


def test_main_refuses_without_claude_credentials():
    with pytest.raises(SystemExit, match="SNOWFLAKE_PAT"):
        asyncio.run(J.main(["--max-claims", "1"]))
