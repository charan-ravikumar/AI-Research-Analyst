from __future__ import annotations

import asyncio
import re
from dataclasses import dataclass, field
from typing import Any


from research_analyst.agents.base import BaseAgent, StateLike
from research_analyst.observability.prompt_store import resolve
from research_analyst.config import settings
from research_analyst.llm.json_parse import parse_json
from research_analyst.safety.sanitize import clean_untrusted, safe_url
from research_analyst.llm.schemas import ReaderOut
from research_analyst.grounding.quotes import quote_in_passage
from research_analyst.models import Fact, Passage
from research_analyst.models.search_result import SearchResult
from research_analyst.retrieval.passages import tokenize
from research_analyst.agents.prompts import reader as prompts

# ── prompts ───────────────────────────────────────────────────────────────────


class ReaderError(RuntimeError):
    """Raised when the Reader cannot determine which sub-question to process."""


class ReaderAgent(BaseAgent):
    """
    Extracts structured facts from a sub-question's sources in ONE batched LLM call.

    Reads  : state["current_sub_question"], state["search_results"]
    Writes : state["extracted_facts"]  (appended via operator.add reducer)

    Quote-anchored: every source is shown as its passages (ids P1..Pn).  Each fact must come with the passage id and
    a verbatim quote; code keeps the fact only if the normalised quote is found in that passage
    (grounding/quotes.py).  A verified quote proves the source, not the paraphrase, so the fact's content must also
    share at least ``reader_min_content_overlap`` of its terms with the quote, else the content becomes the quote
    (``content_matches_quote``).  ``reader_stats`` reports quotes / quotes_verified / content_replaced for the branch.

    Batching (one call per sub-question instead of one per source) cuts the Reader's
    LLM calls from N*R to N — the dominant cost and the cause of the Groq 429
    storms seen in logs/agent_traces.jsonl.  Evidence per source is the fetched
    BM25 passages when available, else the search snippet, capped at
    settings.evidence_chars_per_source; at most settings.reader_max_sources sources, read in batches of
    settings.reader_batch_size with early stopping (see _read_until_enough)
    are sent (fetched pages first).

    An LLM/transport failure propagates (the branch wrapper records it); an
    unparseable answer after one retry yields no facts for the branch.
    """

    name = "reader"
    response_schema = ReaderOut
    max_tokens = 1500

    def __init__(self) -> None:
        super().__init__()
        self._sems: dict[asyncio.AbstractEventLoop, asyncio.Semaphore] = {}

    @property
    def sem(self) -> asyncio.Semaphore:
        loop = asyncio.get_running_loop()
        if loop not in self._sems:
            self._sems[loop] = asyncio.Semaphore(settings.reader_max_concurrent_llm_calls)
        return self._sems[loop]

    async def run(self, state: StateLike) -> dict[str, Any]:
        sub_question = state.get("current_sub_question", "").strip()
        if not sub_question:
            raise ReaderError(
                "current_sub_question is missing or empty — "
                "the orchestrator must set it before dispatching the Reader."
            )

        session_id = state["session_id"]
        iteration = state.get("iteration", 0)

        my_results: list[SearchResult] = [
            r for r in state["search_results"] if r.sub_question == sub_question
        ]
        batches = _source_batches(my_results)
        sources = batches[0] if batches else []

        self.log.info(
            f"extracting facts from {len(sources)}/{len(my_results)} source(s) for: {sub_question!r}",
            step="reader_start",
            session_id=session_id,
            iteration=iteration,
        )

        if not sources:
            self.log.warning(
                f"no usable sources for sub-question: {sub_question!r}",
                step="reader_empty",
                session_id=session_id,
                iteration=iteration,
            )
            return {**state, "extracted_facts": []}

        facts, stats = await self._read_until_enough(batches, sub_question, state)
        stats["sources_available"] = len(my_results)

        self.log.info(
            f"extracted {len(facts)} fact(s) from {stats['sources_read']} source(s) in {stats['batches']} call(s); "
            f"stopped: {stats['stopped']}",
            step="reader_done",
            session_id=session_id,
            iteration=iteration,
        )
        return {**state, "extracted_facts": facts, "reader_stats": stats}

    async def _read_until_enough(
        self, batches: list[list[SearchResult]], sub_question: str, state: StateLike
    ) -> tuple[list[Fact], dict[str, Any]]:
        """Read sources batch by batch (best sources first) and stop as soon as more reading is unlikely to help.

        Stops when (a) enough distinct facts were collected, or (b) after the first batch, a further batch
        added fewer than ``reader_min_new_facts`` NEW facts (the evidence has saturated).  A first batch that
        yields nothing simply moves on to the next-best sources.  Facts that merely restate an earlier one
        do not count as new.
        """
        collected: list[Fact] = []
        sources_read = calls = quotes = verified = replaced = 0
        stopped = "no_more_sources"
        for i, batch in enumerate(batches):
            if i > 0:
                self.log.info(f"reading the next {len(batch)} source(s)", step="reader_next_batch",
                              session_id=state["session_id"], iteration=state.get("iteration", 0))
            parsed = await self._extract(batch, sub_question, state)
            sources_read += len(batch)
            calls += 1
            quotes += parsed.quotes
            verified += parsed.verified
            replaced += parsed.replaced
            fresh = novel_facts(parsed.facts, collected)
            collected.extend(fresh)
            if len(collected) >= settings.reader_target_facts:
                stopped = "enough_facts"
                break
            if i >= 1 and len(fresh) < settings.reader_min_new_facts:
                stopped = "saturated"
                break
        return collected, {"sources_read": sources_read, "batches": calls, "stopped": stopped,
                           "quotes": quotes, "quotes_verified": verified, "content_replaced": replaced}

    # ── private helpers ───────────────────────────────────────────────────────

    async def _extract(
        self, sources: list[SearchResult], sub_question: str, state: StateLike
    ) -> ParsedFacts:
        block, shown = _sources_block(sources)
        messages: list[dict] = [
            {"role": "system", "content": resolve("reader-quote-system").text},
            {"role": "user", "content": prompts.USER.format(sub_question=sub_question, sources_block=block)},
        ]
        parsed, _err = await self.generate_parsed(
            messages, lambda raw: _parse_and_build_facts(raw, sub_question, shown, self.log, state), state,
            retry_message=prompts.RETRY, step="reader_parse_error", guard=self.sem,   # sem: rate control across branches
        )
        if parsed is not None:
            return parsed

        self.log.warning(
            f"no facts after 2 failed parse attempts for: {sub_question!r}",
            step="reader_skip",
            session_id=state["session_id"],
            iteration=state.get("iteration", 0),
        )
        return ParsedFacts()


# ── module-level helpers ──────────────────────────────────────────────────────

@dataclass
class ShownPassage:
    """A passage as the Reader saw it in the prompt (label P<k>), with the source it belongs to."""
    label: str
    source: SearchResult
    passage: Passage
    text: str                       # the sanitised text that was shown: quotes are checked against this


@dataclass
class ParsedFacts:
    facts: list[Fact] = field(default_factory=list)
    quotes: int = 0                 # facts that named a real passage
    verified: int = 0               # ... whose quote was found in it
    replaced: int = 0               # ... whose content did not match the quote and was replaced by it


def _evidence_text(r: SearchResult) -> str:
    return r.evidence_text()[: settings.evidence_chars_per_source]


def _source_batches(results: list[SearchResult]) -> list[list[SearchResult]]:
    """Usable sources, fetched pages first (richer evidence), capped at ``reader_max_sources`` and split into
    batches of ``reader_batch_size``."""
    usable = [r for r in results if _evidence_text(r)]
    usable.sort(key=lambda r: 0 if r.passages else 1)            # stable: keeps the Searcher's ranking
    usable = usable[: max(1, settings.reader_max_sources)]
    k = max(1, settings.reader_batch_size)
    return [usable[i:i + k] for i in range(0, len(usable), k)]


def novel_facts(candidates: list[Fact], existing: list[Fact], threshold: float = 0.7) -> list[Fact]:
    """Facts from ``candidates`` that do not merely restate one in ``existing`` (or an earlier candidate)."""
    seen = [set(tokenize(f.content)) for f in existing]
    out: list[Fact] = []
    for f in candidates:
        toks = set(tokenize(f.content))
        if toks and any(len(toks & s) / len(toks | s) >= threshold for s in seen if s):
            continue
        seen.append(toks)
        out.append(f)
    return out


def _sources_block(sources: list[SearchResult]) -> tuple[str, dict[str, ShownPassage]]:
    """The prompt's <source> blocks, each with its passages labelled P1..Pn across the batch, and that label map."""
    shown: dict[str, ShownPassage] = {}
    blocks = []
    for i, r in enumerate(sources, 1):
        budget = settings.evidence_chars_per_source
        parts = []
        for p in r.reader_passages():
            text = clean_untrusted(p.text, budget).strip()
            if not text:
                continue
            budget -= len(text)
            label = f"P{len(shown) + 1}"
            shown[label] = ShownPassage(label, r, p, text)
            heading = clean_untrusted(p.heading, 80).replace('"', "'").strip()
            parts.append(prompts.PASSAGE.format(pid=label, heading=f' heading="{heading}"' if heading else "", text=text))
            if budget <= 0:
                break
        blocks.append(prompts.SOURCE.format(i=i, title=clean_untrusted(r.title, 200), url=safe_url(r.url),
                                            passages="\n".join(parts)))
    return "\n\n".join(blocks), shown


def content_matches_quote(content: str, quote: str, threshold: float | None = None) -> bool:
    """True when at least ``threshold`` (default ``settings.reader_min_content_overlap``) of the content's terms appear
    in the quote: a lexical check that the paraphrase says what the verified quote says."""
    need = settings.reader_min_content_overlap if threshold is None else threshold
    toks = set(tokenize(content))
    if need <= 0:
        return True
    if not toks:
        return False
    return len(toks & set(tokenize(quote))) / len(toks) >= need


def _parse_and_build_facts(
    raw: str,
    sub_question: str,
    shown: dict[str, ShownPassage],
    log: Any = None,
    state: Any = None,
) -> ParsedFacts:
    """Parse {"facts": [...]} (a bare array is tolerated); keep a fact only if its quote is in the passage it names."""
    data = parse_json(raw)
    if isinstance(data, dict):
        data = data.get("facts", [])
    if not isinstance(data, list):
        raise ValueError(f"Expected {{'facts': [...]}}, got {type(data).__name__}")

    out = ParsedFacts()
    bad_passage = 0
    for i, item in enumerate(data):
        if not isinstance(item, dict):
            raise ValueError(f"Item {i} is not a JSON object: {item!r}")
        sp = shown.get(str(item.get("passage_id", "")).strip().upper())
        if sp is None:
            bad_passage += 1         # can't anchor the claim to a passage that was shown -> discard
            continue
        out.quotes += 1
        quote = str(item.get("quote") or "")
        if not quote_in_passage(sp.text, quote):
            continue
        out.verified += 1
        content = str(item.get("content") or "").strip()
        if not content_matches_quote(content, quote):
            content = re.sub(r"\s+", " ", quote).strip()       # the verified source words, not an unbacked paraphrase
            out.replaced += 1
        out.facts.append(Fact.model_validate({
            "sub_question": sub_question,
            "content": content,
            "source_url": sp.source.url,
            "source_title": sp.source.title,
            "confidence": item.get("confidence", 0.5),
            "quote": quote.strip(),
            "passage_id": sp.passage.id,
        }))
    if log is not None and state is not None and (bad_passage or out.verified < out.quotes):
        log.warning(
            f"discarded {bad_passage} fact(s) with a missing/unknown passage id and "
            f"{out.quotes - out.verified} whose quote was not found in its passage",
            step="reader_unverified",
            session_id=state["session_id"],
            iteration=state.get("iteration", 0),
        )
    return out
