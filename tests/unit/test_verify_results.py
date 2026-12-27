"""evaluation/verify_results.py: README numbers equal the saved evidence, and the check notices when they do not."""
import copy

from research_analyst.evaluation import verify_results as vr


def test_every_published_number_matches_its_evidence(capsys):
    assert vr.main() == 0, capsys.readouterr().out


def test_a_number_missing_from_the_readme_fails(tmp_path, capsys):
    readme = tmp_path / "README.md"
    readme.write_text("no numbers", encoding="utf-8")
    assert vr.main(readme) == 1
    assert "not in README.md" in capsys.readouterr().out


def test_an_edited_score_is_caught_by_rescoring_the_saved_report():
    rows = copy.deepcopy(vr._load(vr.SCORED)["rows"])
    assert vr.rescored_mismatches(rows) == []
    rows[0]["metrics"]["misattributed_rate"] = 0.5
    assert len(vr.rescored_mismatches(rows)) == 1


def test_stress_counts_come_from_the_individual_verdicts():
    cases = vr._load(vr.STRESS)["cases"]
    before = dict(vr.stress_values(cases))
    damaged = next(c for c in cases if c["kind"] != "original" and c["verdicts"]["claude-haiku-5-5"]["verdict"] == "unsupported")
    damaged["verdicts"]["claude-haiku-5-5"]["verdict"] = "supported"
    after = dict(vr.stress_values(cases))
    key = "judge stress test, claude-haiku-5-5, damaged claims caught"
    assert "(178/183)" in before[key] and "(177/183)" in after[key]
