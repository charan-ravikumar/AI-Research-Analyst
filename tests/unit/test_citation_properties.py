"""Property tests for the citation pipeline: whatever text the models write, the final report's [n] markers and its
References list must match exactly, and a reference may only point at a source the synthesizer actually cited."""
from __future__ import annotations

import re

from hypothesis import given, settings, strategies as st

from research_analyst.agents.synthesizer import _only_own_markers
from research_analyst.agents.writer import finalize_report
from research_analyst.grounding.citations import (
    convert_fact_markers, normalize_citation_brackets, number_citations,
)
from research_analyst.models.citation import Citation

# Fragments that have broken citations before, or could: web footnotes, lists, ranges, years, full-width brackets,
# nested markers, links / HTML the sanitiser removes, and our own internal markers.
_FRAGMENTS = [
    "[1]", "[2]", "[3]", "[7]", "[0]", "[12]", "[ 2 ]", "[1, 2]", "[2-4]", "[1;3]", "[2021, 2022]", "[2023]",
    "【2】", "［1］", "[2†source]", "[[1]2]", "[[7]1]", "[F1]", "[F2]", "[F9]", "[F1, F2]", "[S:abc123]",
    "](javascript:x)", "](http://a.example)", "(", ")", "[", "]", "<b>", "</b>", "<script>[1]</script>",
    "![img](http://i.example)", "## References\n", "\n## Key Findings\n", "\n", " ", "-", ".", "text",
]
_text = st.lists(st.one_of(st.sampled_from(_FRAGMENTS), st.text(max_size=6)), max_size=40).map("".join)

URLS = [f"https://source{i}.example/page" for i in range(1, 5)]


def _refs(titles: list[str]) -> list[dict]:
    return [{"n": i, "url": f"https://example.com/{i}", "title": t} for i, t in enumerate(titles, 1)]


def _split(report: str) -> tuple[str, list[str]]:
    *body_parts, refs_block = re.split(r"(?m)^## References$", report)     # the heading the code writes
    body = "## References".join(body_parts)
    return body, [ln for ln in refs_block.splitlines() if ln.startswith("[")]


def _check_report(report: str) -> set[int]:
    """Every [n] in the body is listed under References, every listed reference is cited, and reference lines carry
    no marker other than their own number.  Returns the listed numbers."""
    body, lines = _split(report)
    listed = [int(re.match(r"\[(\d+)\]", ln).group(1)) for ln in lines]          # type: ignore[union-attr]
    in_body = {int(n) for n in re.findall(r"\[(\d+)\]", body)}
    assert len(listed) == len(set(listed)), report
    assert in_body <= set(listed), f"[n] without a reference: {in_body - set(listed)}\n{report}"
    assert set(listed) <= in_body, f"reference never cited: {set(listed) - in_body}\n{report}"
    for ln, n in zip(lines, listed):
        assert re.findall(r"\[(\d+)\]", ln) == [str(n)], ln
    return set(listed)


@settings(max_examples=400, deadline=None)
@given(text=_text, titles=st.lists(_text, max_size=6))
def test_writer_output_any_text_gives_matching_markers_and_references(text, titles):
    refs = _refs(titles)
    report, *_ = finalize_report(normalize_citation_brackets(text, max_ref=len(refs)), refs)
    _check_report(report)


@settings(max_examples=300, deadline=None)
@given(sections=st.lists(_text, min_size=1, max_size=4), titles=st.lists(_text, min_size=4, max_size=4))
def test_pipeline_references_only_sources_the_synthesizer_cited(sections, titles):
    """Synthesizer text -> [S:key] -> numbered draft -> writer (echoes the draft) -> final report."""
    id_to_url = {f"F{i}": u for i, u in enumerate(URLS, 1)}
    cited_urls: set[str] = set()
    converted = []
    for s in sections:
        clean = _only_own_markers(s)
        assert not re.search(r"\[\s*\d{1,3}\s*\]", clean), clean          # no bare [n] survives the synthesizer
        cited_urls |= {id_to_url[f] for f in re.findall(r"F\d+", " ".join(re.findall(r"\[F[^\]]*\]", clean)))
                       if f in id_to_url}
        converted.append(convert_fact_markers(clean, id_to_url)[0])
    citations = [Citation(url=u, title=t, snippet="s") for u, t in zip(URLS, titles)]
    numbered, refs, _ = number_citations(converted, citations)
    report, *_ = finalize_report("## Executive Summary\n" + "\n\n".join(numbered), refs)
    listed = _check_report(report)
    listed_urls = {r["url"] for r in refs if r["n"] in listed}
    assert listed_urls <= cited_urls, f"reference to a source no [F#] cited: {listed_urls - cited_urls}"


@settings(max_examples=300, deadline=None)
@given(text=_text)
def test_synthesizer_normalisation_never_expands_lists(text):
    out = normalize_citation_brackets(text, expand_lists=False)
    assert out.count("[2021, 2022]") >= text.count("[2021, 2022]")
