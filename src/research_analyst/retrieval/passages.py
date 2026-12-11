"""
tools/passages.py — split page text into passages and rank them against the
sub-question with BM25.  No embeddings, no vector store: a page has a handful of
passages, so lexical BM25 over them is cheap, deterministic and testable.
"""
from __future__ import annotations

import math
import re
from collections import Counter

_TOKEN = re.compile(r"[a-z0-9]{3,}")
_STOP = frozenset(
    ["the", "and", "for", "are", "was", "were", "has", "have", "had", "its", "this", "that", "these", "those", "with", "from", "into", "over", "than", "then", "what", "how", "why", "when", "where", "which", "who", "does", "did", "been", "being", "will", "would", "could", "should", "may", "might", "can", "but", "not", "all", "any", "about", "also", "more", "most", "some", "such", "their", "there", "they", "them", "your", "you", "our", "out", "use", "used", "using"]
)
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOP]


def _is_heading(line: str) -> bool:
    """A short title-like line: 1-12 words, <= 90 chars, no sentence punctuation at the end."""
    words = line.split()
    return 0 < len(words) <= 12 and len(line) <= 90 and not line.endswith((".", "!", "?", ":", ";", ",")) \
        and any(c.isalpha() for c in line)


def passage_spans(text: str, target: int = 500, max_len: int = 900) -> list[tuple[int, str, str]]:
    """Paragraph-aware chunks of roughly ``target`` chars (never > ``max_len``) as (offset, heading, text).

    ``offset`` is where the chunk's first paragraph starts in ``text``; ``heading`` is the nearest heading-like line
    at or above it.  Chunks shorter than 40 chars are dropped."""
    chunks: list[tuple[int, str, str]] = []
    cur, cur_off, cur_head = "", 0, ""
    heading = ""
    for m in re.finditer(r"[^\n]+", text):
        para = m.group(0).strip()
        if not para:
            continue
        para_off = m.start() + len(m.group(0)) - len(m.group(0).lstrip())
        if _is_heading(para):
            heading = para
        pieces = [(para_off, para)]
        if len(para) > max_len:                       # split oversized paragraphs on sentence boundaries
            pieces = []
            buf, buf_off, cursor = "", para_off, 0
            for sent in _SENT_SPLIT.split(para):
                at = para.find(sent, cursor)
                s_off = para_off + (at if at >= 0 else cursor)
                cursor = (at if at >= 0 else cursor) + len(sent)
                if buf and len(buf) + len(sent) + 1 > max_len:
                    pieces.append((buf_off, buf))
                    buf, buf_off = sent, s_off
                else:
                    if not buf:
                        buf_off = s_off
                    buf = f"{buf} {sent}".strip()
            if buf:
                pieces.append((buf_off, buf))
        for off, piece in pieces:
            if cur and len(cur) + len(piece) + 1 > target:
                chunks.append((cur_off, cur_head, cur))
                cur, cur_off, cur_head = piece, off, heading
            else:
                if not cur:
                    cur_off, cur_head = off, heading
                cur = f"{cur}\n{piece}".strip()
    if cur:
        chunks.append((cur_off, cur_head, cur))
    return [(off, head, c[:max_len]) for off, head, c in chunks if len(c) >= 40]


def split_passages(text: str, target: int = 500, max_len: int = 900) -> list[str]:
    """Paragraph-aware chunks of roughly ``target`` chars (never > ``max_len``)."""
    return [c for _, _, c in passage_spans(text, target=target, max_len=max_len)]


def bm25_rank(query: str, passages: list[str], k1: float = 1.5, b: float = 0.75) -> list[tuple[int, float]]:
    """Return [(passage_index, score)] best-first.  Zero-score passages are dropped."""
    q = set(tokenize(query))
    docs = [tokenize(p) for p in passages]
    if not q or not docs:
        return []
    n = len(docs)
    avg = (sum(len(d) for d in docs) / n) or 1.0
    df = Counter(t for d in docs for t in set(d) if t in q)
    scores: list[tuple[int, float]] = []
    for i, d in enumerate(docs):
        tf = Counter(d)
        s = 0.0
        for t in q:
            if t not in tf:
                continue
            idf = math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5))
            s += idf * tf[t] * (k1 + 1) / (tf[t] + k1 * (1 - b + b * len(d) / avg))
        if s > 0:
            scores.append((i, s))
    return sorted(scores, key=lambda x: -x[1])


def select_passage_spans(query: str, text: str, k: int = 3, max_chars: int = 1200, target: int = 350
                         ) -> list[tuple[int, str, str]]:
    """Top-``k`` BM25 passages as (offset, heading, text), in page order, capped at ``max_chars`` in total."""
    spans = passage_spans(text, target=target)
    top = [i for i, _ in bm25_rank(query, [c for _, _, c in spans])[:k]]
    out: list[tuple[int, str, str]] = []
    used = 0
    for i in sorted(top):
        off, head, p = spans[i]
        if used + len(p) > max_chars:
            p = p[: max(0, max_chars - used)]
        if not p:
            break
        out.append((off, head, p))
        used += len(p)
    return out


def select_passages(query: str, text: str, k: int = 3, max_chars: int = 1200, target: int = 350) -> str:
    """Top-``k`` BM25 passages (kept in page order for readability), capped at ``max_chars``."""
    return "\n…\n".join(p for _, _, p in select_passage_spans(query, text, k=k, max_chars=max_chars, target=target))
