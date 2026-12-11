"""The Reader's content-vs-quote check: a verified quote proves the source, the overlap check that the paraphrase
says what the quote says."""
import json

import pytest

from research_analyst.agents import reader as R
from research_analyst.models.search_result import SearchResult

PASSAGE = ("Ceramic electrolytes conduct lithium ions at room temperature. Manufacturing costs remain about four "
           "times higher than for liquid cells.")


def _shown():
    return R._sources_block([SearchResult(sub_question="q", url="https://a.example", title="A", snippet=PASSAGE)])[1]


@pytest.fixture(autouse=True)
def _threshold(monkeypatch):
    from research_analyst.config import settings
    monkeypatch.setattr(settings, "reader_min_content_overlap", 0.4)


def test_content_matches_quote_by_word_overlap():
    q = "Ceramic electrolytes conduct lithium ions at room temperature"
    assert R.content_matches_quote("Ceramic electrolytes conduct lithium ions at room temperature.", q)
    assert R.content_matches_quote("At room temperature, ceramic electrolytes conduct lithium.", q)
    assert not R.content_matches_quote("Solid-state batteries will reach mass production by 2027.", q)
    assert not R.content_matches_quote("", q)
    assert R.content_matches_quote("anything", q, threshold=0.0)          # 0 disables the check


def test_a_paraphrase_its_quote_does_not_back_is_replaced_by_the_quote():
    raw = json.dumps({"facts": [
        {"passage_id": "P1", "quote": "Ceramic electrolytes conduct lithium ions at room temperature",
         "content": "Ceramic electrolytes conduct lithium ions at room temperature.", "confidence": 0.9},
        {"passage_id": "P1", "quote": "Manufacturing costs remain about four times higher",
         "content": "Solid-state batteries will be cheaper than liquid cells by 2027.", "confidence": 0.9},
    ]})
    parsed = R._parse_and_build_facts(raw, "q", _shown())
    assert [f.content for f in parsed.facts] == ["Ceramic electrolytes conduct lithium ions at room temperature.",
                                                 "Manufacturing costs remain about four times higher"]
    assert (parsed.quotes, parsed.verified, parsed.replaced) == (2, 2, 1)
    assert parsed.facts[1].quote == "Manufacturing costs remain about four times higher"


def test_several_facts_may_quote_the_same_passage():
    raw = json.dumps({"facts": [
        {"passage_id": "P1", "quote": "Ceramic electrolytes conduct lithium ions at room temperature",
         "content": "Ceramic electrolytes conduct lithium ions at room temperature.", "confidence": 0.9},
        {"passage_id": "P1", "quote": "Manufacturing costs remain about four times higher than for liquid cells",
         "content": "Manufacturing costs remain about four times higher than for liquid cells.", "confidence": 0.9},
    ]})
    parsed = R._parse_and_build_facts(raw, "q", _shown())
    assert len(parsed.facts) == 2 and {f.passage_id for f in parsed.facts} == {parsed.facts[0].passage_id}
