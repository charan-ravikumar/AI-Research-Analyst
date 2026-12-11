"""Per-sub-question branch: fan-out, and the failure-isolated Searcher -> Reader -> Synthesizer SUBGRAPH.

Each branch is a LangGraph subgraph with three nodes, so each stage is checkpointed on its own: after a crash the
branch resumes at the stage that was in flight instead of redoing its search and reading (tests/manual/kill_test.py
measures the tokens this saves).

    fan_out --Send(branch_input)--> [search] -> [read] -> [synthesize] -> parent's supervisor
                                        |          |
                                        +----------+--> END on failure (gap recorded, other branches unaffected)

Why the Send payload lives in ONE key (``branch_input``): Send() delivers its argument to the target node only.  Inside
the subgraph that argument is part of the branch's own state, so every stage sees it; the stages keep their outputs in
private keys (``search_out``, ``read_out``) and only the last node (or a failed stage) writes the keys the parent merges
with its operator.add reducers (``BranchOutput``).  Nothing of the parent state is handed back, so nothing is counted
twice.  Zero-results retry (once) stays inside the search stage.
"""
from __future__ import annotations

import time
from datetime import datetime
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from research_analyst.grounding.gaps import COVERAGE, make_item
from research_analyst.models import ResearchState
from research_analyst.observability.logger import get_logger
from research_analyst.observability.progress import BRANCH_STEPS, progress
from research_analyst.pipeline.registry import reader, searcher, synthesizer

_branch_log = get_logger("branch")
BRANCH_NODE = "process_sub_question"
STAGES = ("search", "read", "synthesize")


class BranchOutput(TypedDict, total=False):
    """What a branch hands back to the parent graph (merged there by operator.add reducers)."""
    search_results: list
    react_traces: list
    failed_sub_questions: list
    extracted_facts: list
    citations: list
    contradictions: list
    unresolved_gaps: list
    gap_items: list
    draft: list
    cited_passage_ids: list
    quote_stats: list
    routing_history: list


class BranchInput(TypedDict):
    branch_input: dict                # the parent state at fan-out, with current_sub_question set (stripped)


class BranchState(BranchOutput, BranchInput, total=False):
    search_out: dict                  # stage outputs, checkpointed after each stage
    read_out: dict
    started_at: float
    branch_failed: bool


def fan_out(state: ResearchState) -> list:
    """
    Called by add_conditional_edges after plan approval.  Returns one Send per sub-question; LangGraph runs the
    branch subgraphs in parallel.  The sub-question is stripped here once so every downstream equality check (search
    results, facts, failed list) compares identical strings.
    """
    sub_questions = state.get("sub_questions", [])
    if not sub_questions:
        raise ValueError("Planner produced no sub_questions — cannot fan out.")
    return [Send(BRANCH_NODE, {"branch_input": {**state, "current_sub_question": sq.strip()}}) for sq in sub_questions]


# ── stage helpers ─────────────────────────────────────────────────────────────

def _inp(state: BranchState) -> dict:
    inp = state["branch_input"]
    sq = str(inp.get("current_sub_question", "")).strip()
    return inp if inp.get("current_sub_question") == sq else {**inp, "current_sub_question": sq}


def _advance(inp: dict, units: int, label: str | None = None) -> None:
    if units > 0:
        progress.advance(inp.get("session_id", ""), "branches", units, label)


def _failed(inp: dict, stage: str, exc: Exception) -> dict:
    """Failure isolation: a stage that raises ends THIS branch with a recorded gap; the other branches go on and the
    run only aborts if every branch failed (supervisor_node)."""
    sq = inp.get("current_sub_question", "")
    _branch_log.error(f"BRANCH_FAILED [{sq}] in {stage}: {type(exc).__name__}: {exc}",
                      step="branch_failed", session_id=inp.get("session_id", ""))
    progress.finish_branch(inp.get("session_id", ""), BRANCH_STEPS - STAGES.index(stage))   # finished, exactly once
    msg = (f'Research for sub-question "{sq}" failed and was skipped '
           f"({type(exc).__name__}: {str(exc)[:160]})")
    return {
        "branch_failed": True,
        "failed_sub_questions": [sq],
        "unresolved_gaps": [msg],
        "gap_items": [make_item(sq, COVERAGE, msg)],
        "routing_history": [f"branch_failed | [{sq}] {stage} | {type(exc).__name__}: {str(exc)[:160]}"],
    }


# ── stages ────────────────────────────────────────────────────────────────────

async def search_stage(state: BranchState) -> dict:
    inp = _inp(state)
    sq = inp["current_sub_question"]
    _branch_log.info(f"BRANCH_START [{sq}] at {datetime.now().strftime('%H:%M:%S.%f')[:-3]}",
                     step="branch_start", session_id=inp.get("session_id", ""))
    try:
        routing: list[str] = []
        out = await searcher(inp)
        results = list(out.get("search_results", []))
        failed = list(out.get("failed_sub_questions", []))
        traces = list(out.get("react_traces", []))
        if sq in failed:                                        # zero results: retry once
            routing.append(f"process_sub_question | [{sq}] retry_searcher | zero_results=True")
            retry = await searcher(inp)
            retry_results = retry.get("search_results", [])
            results += retry_results
            traces += retry.get("react_traces", [])
            if retry_results:
                failed = [f for f in failed if f != sq]
                routing.append(f"process_sub_question | [{sq}] retry succeeded | results={len(retry_results)}")
            else:
                routing.append(f"process_sub_question | [{sq}] retry failed | still zero results")
    except Exception as exc:  # noqa: BLE001 — isolate the branch; CancelledError is BaseException
        return _failed(inp, "search", exc)
    _advance(inp, 1, f"Searched sources for: {sq[:70]}")
    return {"started_at": time.time(),
            "search_out": {"results": results, "failed": failed, "react_traces": traces, "routing": routing}}


def _reader_input(inp: dict, search_out: dict) -> dict:
    # The Reader filters search_results by current_sub_question, so other sub-questions' results are harmless.
    return {**inp,
            "search_results": inp.get("search_results", []) + search_out["results"],
            "failed_sub_questions": inp.get("failed_sub_questions", []) + search_out["failed"]}


async def read_stage(state: BranchState) -> dict:
    inp = _inp(state)
    try:
        out = await reader(_reader_input(inp, state["search_out"]))
    except Exception as exc:  # noqa: BLE001
        return _failed(inp, "read", exc)
    _advance(inp, 1, f"Read sources for: {inp['current_sub_question'][:70]}")
    return {"read_out": {"facts": out.get("extracted_facts", []), "stats": out.get("reader_stats") or {}}}


async def synthesize_stage(state: BranchState) -> dict:
    inp = _inp(state)
    sq = inp["current_sub_question"]
    search_out, read_out = state["search_out"], state["read_out"]
    reader_input = _reader_input(inp, search_out)
    new_facts = read_out["facts"]
    try:
        synth_out = await synthesizer({**reader_input,
                                       "extracted_facts": reader_input.get("extracted_facts", []) + new_facts})
    except Exception as exc:  # noqa: BLE001
        return _failed(inp, "synthesize", exc)
    progress.finish_branch(inp.get("session_id", ""), 1, f"Wrote section: {sq[:70]}")

    elapsed = time.time() - state.get("started_at", time.time())
    _branch_log.info(f"BRANCH_END [{sq}] at {datetime.now().strftime('%H:%M:%S.%f')[:-3]} | elapsed={elapsed:.1f}s",
                     step="branch_end", session_id=inp.get("session_id", ""), latency_s=round(elapsed, 3))
    rs = read_out["stats"]
    read_note = (f" read={rs['sources_read']}/{rs.get('sources_available', '?')}src in {rs['batches']} call(s)"
                 f" stop={rs['stopped']} quotes={rs.get('quotes_verified', 0)}/{rs.get('quotes', 0)}") if rs else ""
    routing = list(search_out["routing"]) + [
        f"branch | [{sq}] results={len(search_out['results'])} facts={len(new_facts)} "
        f"sections={len(synth_out.get('draft', []))}{read_note}"]
    return {
        "search_results":       search_out["results"],
        "react_traces":         search_out["react_traces"],
        "failed_sub_questions": search_out["failed"],
        "extracted_facts":      new_facts,
        "citations":            synth_out.get("citations", []),
        "contradictions":       synth_out.get("contradictions", []),
        "unresolved_gaps":      synth_out.get("unresolved_gaps", []),
        "gap_items":            synth_out.get("gap_items", []),
        "draft":                synth_out.get("draft", []),
        "cited_passage_ids":    synth_out.get("cited_passage_ids", []),
        "quote_stats":          [{"sub_question": sq, "quotes": rs.get("quotes", 0),
                                  "quotes_verified": rs.get("quotes_verified", 0),
                                  "content_replaced": rs.get("content_replaced", 0)}] if rs else [],
        "routing_history":      routing,
    }


def _next(stage: str) -> Any:
    return lambda state: END if state.get("branch_failed") else stage


def build_branch_graph() -> Any:
    """The branch subgraph.  Compiled without a checkpointer: as a node of the parent graph it uses the parent's, with
    its own checkpoint namespace per branch."""
    g = StateGraph(BranchState, input_schema=BranchInput, output_schema=BranchOutput)
    g.add_node("search", search_stage)
    g.add_node("read", read_stage)
    g.add_node("synthesize", synthesize_stage)
    g.add_edge(START, "search")
    g.add_conditional_edges("search", _next("read"), ["read", END])
    g.add_conditional_edges("read", _next("synthesize"), ["synthesize", END])
    g.add_edge("synthesize", END)
    return g.compile()


branch_graph = build_branch_graph()


async def process_sub_question(state: dict) -> dict:
    """Run ONE branch outside the parent graph (scripts and tests): ``state`` is a research state with
    current_sub_question set.  Returns the branch's incremental outputs."""
    sq = str(state.get("current_sub_question", "")).strip()
    out = await branch_graph.ainvoke({"branch_input": {**state, "current_sub_question": sq}})
    return dict(out)
