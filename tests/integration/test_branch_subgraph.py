"""Each sub-question branch is a subgraph (search -> read -> synthesize): stages are checkpointed separately, so a crash
resumes the in-flight branch at its stage, and a failure in any stage ends only that branch."""
import asyncio
import uuid

import pytest
from langgraph.checkpoint.memory import MemorySaver

from research_analyst.observability.progress import progress
from research_analyst.pipeline.graph import build_graph
from research_analyst.pipeline.nodes import branch as B
from tests.helpers import FakeLLM, initial_state, make_search

N = 4


class Crash(BaseException):
    """Stands in for a killed process: not an Exception, so no stage catches it and nothing is recorded as an error."""


def _graph_and_cfg():
    return build_graph(checkpointer=MemorySaver()), {"configurable": {"thread_id": str(uuid.uuid4())}}


def _searches_by_aspect(calls):
    out: dict[str, int] = {}
    for q in calls:
        for i in range(N):
            if f"aspect {i}" in q:
                out[f"aspect {i}"] = out.get(f"aspect {i}", 0) + 1
    return out


def test_branch_is_a_three_stage_subgraph():
    nodes = set(B.branch_graph.get_graph().nodes) - {"__start__", "__end__"}
    assert nodes == {"search", "read", "synthesize"}
    assert B.BRANCH_NODE in build_graph().get_graph(xray=False).nodes


@pytest.mark.parametrize("crash_role", ["reader", "synth"])
def test_a_crash_resumes_the_branch_at_its_stage_without_redoing_earlier_stages(monkeypatch, crash_role):
    fake = FakeLLM(N)
    armed = {"on": True}

    def llm(prompt, **kw):
        if armed["on"] and fake.role_of(prompt) == crash_role and "aspect 2" in str(prompt[1]["content"]):
            raise Crash()                                        # the worker dies inside this stage of aspect 2
        return fake(prompt, **kw)

    searches: list[str] = []
    monkeypatch.setattr("research_analyst.llm.generate", llm)
    monkeypatch.setattr("research_analyst.agents.searcher.search_web", make_search(2, calls=searches))
    graph, cfg = _graph_and_cfg()
    with pytest.raises(Crash):
        asyncio.run(graph.ainvoke(initial_state(), config=cfg, durability="sync"))
    before = _searches_by_aspect(searches)
    assert before["aspect 2"] == 1                              # aspect 2 had finished its search stage
    readers_before = fake.calls.get("reader", 0)

    armed["on"] = False
    resumed = build_graph(checkpointer=graph.checkpointer)      # a "new worker": same checkpoints, fresh graph
    final = asyncio.run(resumed.ainvoke(None, config=cfg, durability="sync"))
    assert _searches_by_aspect(searches) == before              # no search was repeated, for any branch
    if crash_role == "synth":
        assert fake.calls.get("reader", 0) == readers_before    # aspect 2's reading was not repeated either
    assert len(final["draft"]) == N and final["final_report"]
    assert not final["failed_sub_questions"]


def test_a_failing_stage_isolates_its_branch_and_names_the_stage(monkeypatch):
    sid = str(uuid.uuid4())

    async def search(query, *, sub_question="", max_results=5):
        if "aspect 1" in (sub_question or query):
            raise RuntimeError("search backend down")
        return await make_search(2)(query, sub_question=sub_question, max_results=max_results)

    def synth(prompt, n):
        if "aspect 3" in str(prompt[1]["content"]):
            raise ValueError("synth exploded")
        return FakeLLM(N)._default("synth")

    monkeypatch.setattr("research_analyst.llm.generate", FakeLLM(N, {"synth": synth}))
    monkeypatch.setattr("research_analyst.agents.searcher.search_web", search)
    monkeypatch.setattr("research_analyst.agents.searcher.search_arxiv", search, raising=False)
    st = initial_state()
    st["session_id"] = sid
    progress.start(sid, N, 0)
    graph, cfg = _graph_and_cfg()
    final = asyncio.run(graph.ainvoke(st, config=cfg))
    failed_routes = [r for r in final["routing_history"] if r.startswith("branch_failed")]
    stages = {r.split("|")[1].split("]")[-1].strip() for r in failed_routes}
    assert stages == {"search", "synthesize"}                              # each failure names its stage
    assert final["draft"] and final["final_report"]                        # the other branches still produced sections
    assert progress.snapshot(sid)["branches_done"] == N                     # every branch counted as finished once


def test_branch_output_carries_only_this_branchs_items(monkeypatch):
    """The subgraph returns its own new items only; the parent's lists are never handed back (no double counting)."""
    monkeypatch.setattr("research_analyst.llm.generate", FakeLLM(N))
    monkeypatch.setattr("research_analyst.agents.searcher.search_web", make_search(2))
    st = initial_state()
    st["current_sub_question"] = "What is aspect 0 of the topic?"
    st["routing_history"] = ["an earlier entry"]
    st["search_results"] = []
    out = asyncio.run(B.process_sub_question(st))
    assert set(out) <= set(B.BranchOutput.__annotations__)
    assert "an earlier entry" not in out["routing_history"]
    assert all(r.sub_question == "What is aspect 0 of the topic?" for r in out["search_results"])
    assert len(out["draft"]) == 1


def test_resume_progress_counts_finished_stages_of_an_in_flight_branch(monkeypatch):
    from research_analyst.jobs import execution as E

    class Task:
        def __init__(self, result, values=None):
            self.name, self.result = B.BRANCH_NODE, result
            self.state = type("Snap", (), {"values": values})() if values is not None else None

    class Snapshot:
        interrupts, next = (), (B.BRANCH_NODE,)
        tasks = [Task({"draft": ["x"]}), Task(None, {"search_out": {"results": []}, "read_out": {"facts": []}}),
                 Task(None, {"search_out": {"results": []}}), Task(None, {})]

    sid = str(uuid.uuid4())
    E._restore_progress(sid, Snapshot(), 4, 0)
    snap = progress.snapshot(sid)
    assert snap["branches_done"] == 1
    # 1 finished branch (3 units) + 2 + 1 finished stages of the in-flight ones = 6 of 12 branch units
    assert snap["fraction"] == pytest.approx(6 / (12 + 3), abs=0.01)
