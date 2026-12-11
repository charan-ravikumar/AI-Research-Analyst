"""
grounding/drift.py — citation drift: did the Writer attach [n] to a sentence the draft never backed with source n?

The draft is numbered in code (``number_citations``), so for every draft sentence we know exactly which sources it
cites.  The Writer then rewrites the draft into the final report, and can move a marker onto the wrong sentence, or
merge two claims and keep only one source's number.  This module checks each cited sentence of the final report
against the draft sentences that cite the same number:

  score(final sentence, n) = share of the final sentence's content tokens found in the best-matching draft sentence
                             that also cites n   (token containment; same tokenizer as the BM25 passage ranker)

A (sentence, n) pair "drifts" when that score is below ``threshold`` — or below ``multi_threshold`` when the sentence
cites several sources, since each source then backs only part of it.  A number the draft never cited at all always
drifts.  Lexical, deterministic and cheap: it catches a marker moved to an unrelated claim, not a subtle change in
meaning (that is the grounding judge's job).
"""
from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field

from research_analyst.retrieval.passages import tokenize

_NUM = re.compile(r"\[(\d+)\]")
_SENT_SPLIT = re.compile(r"(?:(?<=[.!?])|(?<=\]))\s+(?=[A-Z\"'(])")
_MIN_TOKENS = 3                 # shorter sentences ("Detail [1].") carry too little to compare

THRESHOLD = 0.34
MULTI_THRESHOLD = 0.2


@dataclass(frozen=True)
class CitedSentence:
    text: str                   # sentence without markers
    refs: tuple[int, ...]       # [n] markers it carries, first-appearance order


@dataclass
class DriftReport:
    checked: int = 0                                   # final sentences with at least one [n] (long enough to compare)
    drifted: list[dict] = field(default_factory=list)  # {"sentence", "refs": [n...], "scores": {n: score}}

    @property
    def rate(self) -> float | None:
        return round(len(self.drifted) / self.checked, 3) if self.checked else None


def _sentences(text: str) -> list[str]:
    out: list[str] = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        line = re.sub(r"^[-*•]\s+", "", line)
        out.extend(s.strip() for s in _SENT_SPLIT.split(line) if s.strip())
    return out


def sentence_citations(sections: Sequence[str]) -> list[CitedSentence]:
    """Every sentence of the numbered draft with the [n] markers it carries (sentences without markers are skipped)."""
    out = []
    for sec in sections:
        for s in _sentences(sec):
            refs = tuple(dict.fromkeys(int(n) for n in _NUM.findall(s)))
            if refs:
                out.append(CitedSentence(re.sub(r"\s+", " ", _NUM.sub("", s)).strip(), refs))
    return out


def _containment(sentence_tokens: set[str], other: str) -> float:
    return len(sentence_tokens & set(tokenize(other))) / len(sentence_tokens) if sentence_tokens else 0.0


def check_drift(final_body: str, draft_index: Sequence[CitedSentence], threshold: float = THRESHOLD,
                multi_threshold: float = MULTI_THRESHOLD) -> DriftReport:
    """Compare each cited sentence of the final report with the draft sentences citing the same numbers."""
    by_ref: dict[int, list[str]] = {}
    for cs in draft_index:
        for n in cs.refs:
            by_ref.setdefault(n, []).append(cs.text)
    report = DriftReport()
    for s in _sentences(final_body):
        refs = list(dict.fromkeys(int(n) for n in _NUM.findall(s)))
        toks = set(tokenize(_NUM.sub("", s)))
        if not refs or len(toks) < _MIN_TOKENS:
            continue
        report.checked += 1
        need = threshold if len(refs) == 1 else multi_threshold
        scores = {n: round(max((_containment(toks, d) for d in by_ref.get(n, [])), default=0.0), 3) for n in refs}
        bad = [n for n in refs if scores[n] < need]
        if bad:
            report.drifted.append({"sentence": re.sub(r"\s+", " ", s)[:240], "refs": bad, "scores": scores})
    return report


def drift_problems(report: DriftReport, limit: int = 8) -> list[str]:
    """Writer-retry messages for the drifted sentences."""
    return [f"CITATION DRIFT: \"{d['sentence'][:160]}\" cites {', '.join(f'[{n}]' for n in d['refs'])}, but no draft "
            "sentence citing that source says this. Keep each [n] on the claim it supported in the draft, or drop it."
            for d in report.drifted[:limit]]
