"""
grounding/quotes.py — quote-anchored facts: does a fact's quote really appear in the passage it names?

The Reader must return, with every fact, a verbatim quote and the id of the passage it copied it from.  Code keeps the
fact only if the quote is found in that passage after normalising both sides the same way:

  * unicode: NFKD, combining marks dropped ("é" -> "e"), compatibility forms folded ("ﬁ" -> "fi"), case folded
  * quote marks and dashes: curly / angle quotes -> ' or ", every dash -> "-", "…" -> "..."
  * whitespace: any run of whitespace (incl. line breaks) -> one space; zero-width characters dropped

Matching is a plain substring test on the normalised text, so a paraphrase, an elision ("…") inside the quote or a
quote stitched from two places does not verify.  ``find_quote`` maps the match back to the ORIGINAL passage, which is
what the verify panel highlights.
"""
from __future__ import annotations

import html
import unicodedata

MIN_QUOTE_CHARS = 15            # shorter "quotes" ("the", "in 2023") prove nothing
MIN_QUOTE_WORDS = 3

_FOLD = str.maketrans({
    "‘": "'", "’": "'", "‚": "'", "‛": "'", "′": "'", "`": "'", "´": "'",
    "“": '"', "”": '"', "„": '"', "‟": '"', "″": '"', "«": '"', "»": '"', "‹": "'", "›": "'",
    "‐": "-", "‑": "-", "‒": "-", "–": "-", "—": "-", "―": "-", "−": "-",
    "…": "...",
})
_EDGE = " \"'.,;:-"             # stripped from both ends of a quote (models wrap quotes in marks or add "...")


def normalize_with_map(text: str) -> tuple[str, list[int]]:
    """(normalised text, index in ``text`` of each normalised character)."""
    out: list[str] = []
    idx: list[int] = []
    space = True                                        # collapse leading whitespace too
    for i, ch in enumerate(text):
        for c in unicodedata.normalize("NFKD", ch):
            if unicodedata.category(c) in ("Mn", "Cf"):  # combining marks, zero-width / format characters
                continue
            for d in c.translate(_FOLD).casefold():
                if d.isspace():
                    if space:
                        continue
                    d, space = " ", True
                else:
                    space = False
                out.append(d)
                idx.append(i)
    while out and out[-1] == " ":
        out.pop()
        idx.pop()
    return "".join(out), idx


def normalize(text: str) -> str:
    return normalize_with_map(text)[0]


def normalize_quote(quote: str) -> str:
    return normalize(quote).strip(_EDGE)


def is_substantial(quote: str) -> bool:
    q = normalize_quote(quote)
    return len(q) >= MIN_QUOTE_CHARS and len(q.split()) >= MIN_QUOTE_WORDS


def find_quote(passage: str, quote: str) -> tuple[int, int] | None:
    """(start, end) of ``quote`` in the ORIGINAL ``passage`` after normalisation, or None.  Too-short quotes never match."""
    if not is_substantial(quote):
        return None
    q = normalize_quote(quote)
    norm, idx = normalize_with_map(passage)
    at = norm.find(q)
    if at < 0:
        return None
    return idx[at], idx[at + len(q) - 1] + 1


def quote_in_passage(passage: str, quote: str) -> bool:
    return find_quote(passage, quote) is not None


def highlight_quote(passage: str, quote: str) -> str:
    """HTML for ``passage`` with the verified ``quote`` wrapped in <mark>; every text segment is escaped.  When the
    quote is not found the passage is returned escaped, without a mark."""
    span = find_quote(passage, quote) if quote else None
    if span is None:
        return html.escape(passage)
    a, b = span
    return f"{html.escape(passage[:a])}<mark>{html.escape(passage[a:b])}</mark>{html.escape(passage[b:])}"
