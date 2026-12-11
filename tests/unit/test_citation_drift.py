"""Citation drift: index the numbered draft, check the Writer's cited sentences against it, and the swap benchmark."""
import json

from research_analyst.evaluation import citation_drift_eval as E
from research_analyst.grounding.drift import CitedSentence, check_drift, drift_problems, sentence_citations

DRAFT = [
    "Ceramic electrolytes conduct lithium ions at room temperature. [1] Pilot lines reached eighty percent yield. [2]",
    "Manufacturing costs remain four times higher than conventional cells. [2][3] Short. [1]",
]


def test_draft_sentences_are_indexed_with_their_markers():
    idx = sentence_citations(DRAFT)
    assert idx[0] == CitedSentence("Ceramic electrolytes conduct lithium ions at room temperature.", (1,))
    assert idx[2].refs == (2, 3) and "[" not in idx[2].text
    assert len(idx) == 4                                          # sentences without markers are not indexed


def test_a_faithful_rewrite_is_not_flagged():
    final = ("## Key Findings\n- Ceramic electrolytes now conduct lithium ions at room temperature [1].\n"
             "Costs remain about four times higher than for conventional cells [2][3].")
    r = check_drift(final, sentence_citations(DRAFT))
    assert r.checked == 2 and r.drifted == [] and r.rate == 0.0


def test_a_marker_moved_to_another_claim_is_flagged():
    final = "Ceramic electrolytes conduct lithium ions at room temperature [3]."
    r = check_drift(final, sentence_citations(DRAFT))
    assert r.rate == 1.0 and r.drifted[0]["refs"] == [3] and r.drifted[0]["scores"][3] < 0.34


def test_a_number_the_draft_never_cited_drifts_and_short_sentences_are_skipped():
    r = check_drift("Ceramic electrolytes conduct lithium ions [9]. Short claim [1].", sentence_citations(DRAFT))
    assert r.checked == 1 and r.drifted[0]["refs"] == [9]
    assert check_drift("No markers in this sentence at all.", sentence_citations(DRAFT)).rate is None


def test_multi_source_sentences_need_each_source_to_back_part_of_it():
    idx = sentence_citations(DRAFT)
    ok = check_drift("Electrolytes conduct lithium ions while pilot lines reached eighty percent yield [1][2].", idx)
    bad = check_drift("Electrolytes conduct lithium ions while pilot lines reached eighty percent yield [1][3].", idx)
    assert ok.drifted == [] and bad.drifted[0]["refs"] == [3]


def test_retry_messages_name_the_sentence_and_the_marker():
    r = check_drift("Ceramic electrolytes conduct lithium ions at room temperature [3].", sentence_citations(DRAFT))
    [msg] = drift_problems(r)
    assert msg.startswith("CITATION DRIFT") and "[3]" in msg and "Ceramic electrolytes" in msg


# ── the swap benchmark script ──────────────────────────────────────────────────

REPORT = ("## Key Findings\n"
          "- Ceramic electrolytes conduct lithium ions at room temperature without liquid [1].\n"
          "- Pilot production lines reached eighty percent yield during the past year [2].\n"
          "- Manufacturing costs remain about four times higher than conventional cells [3].\n"
          "## References\n[1] A — https://a\n[2] B — https://b\n[3] C — https://c\n")


def test_swap_benchmark_catches_swapped_markers_and_writes_a_section(tmp_path, monkeypatch):
    (tmp_path / "r.json").write_text(json.dumps({"report": REPORT}))
    (tmp_path / "skip.json").write_text(json.dumps({"report": "no markers here"}))
    reports = E.load_reports([tmp_path])
    assert [n for n, _ in reports] == ["r"] and "## References" not in reports[0][1]
    res = E.evaluate(reports)
    assert res["swaps"] == 3 and res["catch_rate"] == 1.0 and res["false_flag_rate"] == 0.0
    out = tmp_path / "RESULTS.md"
    monkeypatch.setattr(E.H, "RESULTS_MD", out)
    assert E.main(["--sources", str(tmp_path), "--write"]) == 0
    text = out.read_text()
    assert "<!-- citation-drift:start -->" in text and "| **all** | **3** | **3 (100%)** | **0/3** |" in text
