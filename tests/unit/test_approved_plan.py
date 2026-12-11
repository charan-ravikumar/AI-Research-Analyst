"""The approved plan is capped and validated (UI, job store, and the pipeline's plan node)."""
import pytest

from research_analyst.safety.sanitize import validate_sub_questions


@pytest.fixture(autouse=True)
def _cap(monkeypatch):
    from research_analyst.config import settings
    monkeypatch.setattr(settings, "max_approved_sub_questions", 3)
    monkeypatch.setattr(settings, "max_query_chars", 50)


def test_blank_lines_and_duplicates_are_dropped_and_whitespace_normalised():
    assert validate_sub_questions(["  What  is A? ", "", "What is A?", "\tHow B?\x07"]) == ["What is A?", "How B?"]


def test_more_than_the_cap_is_refused():
    with pytest.raises(ValueError, match="Too many sub-questions"):
        validate_sub_questions(["a?", "b?", "c?", "d?"])


def test_each_sub_question_is_validated_like_a_query():
    with pytest.raises(ValueError, match="Sub-question 2: Query too long"):
        validate_sub_questions(["fine?", "x" * 51])


@pytest.mark.parametrize("bad", [[], ["", "  "], "one string, not a list", None, {"a": 1}])
def test_empty_or_malformed_plans_are_refused(bad):
    with pytest.raises(ValueError):
        validate_sub_questions(bad)


def test_the_job_store_refuses_an_oversized_plan_before_touching_redis():
    from research_analyst.jobs.store import RunStore
    store = RunStore.__new__(RunStore)            # no Redis needed: validation happens first
    with pytest.raises(ValueError, match="Too many"):
        store.approve("run-1", ["a?", "b?", "c?", "d?"])
