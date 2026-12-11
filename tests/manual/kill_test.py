"""
Crash-recovery cost: kill a worker at a random branch stage, let a new worker resume, count tokens spent redoing work.

    uv run python -m tests.manual.kill_test --trials 9 --seed 7 [--label before]

Each trial starts a real worker process (tests/manual/kill_worker.py: scripted LLM and search, a local Redis), submits
a 4-sub-question run, approves the plan, and makes ONE branch hang at a random stage (search = the query-rewrite call,
read = fact extraction, synthesize = the section call).  When the hang is reached the worker is killed with SIGKILL, a
second worker picks up the redelivered job and finishes the run.

"Redo tokens" = tokens of LLM calls the second worker made that the first worker had already COMPLETED (same role,
same sub-question).  Work that was in flight at the kill (the hung call) is not counted: it was never finished, so
doing it is not a redo.  The same --seed gives the same (stage, sub-question) kill points, so runs before and after a
change are comparable.  Needs redis-server on PATH (or TEST_REDIS_URL).
"""
from __future__ import annotations

import argparse
import os
import random
import signal
import subprocess
import sys
import tempfile
import time
import uuid
from collections import Counter
from pathlib import Path

from research_analyst.jobs import store as S
from research_analyst.jobs.checkpoint import RedisCheckpointSaver
from research_analyst.pipeline.graph import build_graph
from tests import redis_backends

ROOT = Path(__file__).resolve().parents[2]
STAGES = {"search": "rewriter", "read": "reader", "synthesize": "synth"}
N_SUB_QUESTIONS = 4                                     # FakeLLM's planner default


def _wait(predicate, timeout: float, what: str):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        got = predicate()
        if got:
            return got
        time.sleep(0.05)
    raise TimeoutError(f"timed out waiting for {what}")


def _calls(log: Path) -> list[tuple[int, str, str, int, str]]:
    if not log.exists():
        return []
    out = []
    for line in log.read_text().splitlines():
        pid, role, aspect, tokens, status = line.split("|")
        out.append((int(pid), role, aspect, int(tokens), status))
    return out


def trial(backend, stage: str, aspect: str, workdir: Path) -> dict:
    store = S.RunStore(backend.text, prefix=backend.prefix, ttl_seconds=600)
    log = workdir / "calls.log"
    env = {**os.environ, "REDIS_URL": backend.url, "QUEUE_NAMESPACE": backend.prefix, "KILL_CALL_LOG": str(log),
           "PYTHONPATH": os.pathsep.join([str(ROOT / "src"), str(ROOT)]), "JOB_LEASE_SECONDS": "1.5",
           "JOB_HEARTBEAT_SECONDS": "0.1", "WORKER_CONCURRENCY": "1", "LOG_FILE": str(workdir / "trace.jsonl"),
           "RUNS_FILE": str(workdir / "runs.jsonl"), "QUERY_REWRITE": "llm", "DEBATE_MAX_ROUNDS": "0",
           "GROUNDING_JUDGE": "false", "JUDGE_PROVIDER": "gemini", "TOKEN_BUDGET_PER_RUN": "0",
           "ARXIV_ENABLED": "false", "LANGFUSE_PUBLIC_KEY": "", "LANGFUSE_SECRET_KEY": "", "GEMINI_API_KEY": "unused",
           "LLM_QUOTA_FILE": str(workdir / "quota.json"), "EXECUTION_MODE": "queue"}
    procs: list[subprocess.Popen] = []

    def start(**extra: str) -> subprocess.Popen:
        err = (workdir / f"worker{len(procs)}.err").open("w")
        proc = subprocess.Popen([sys.executable, "-m", "tests.manual.kill_worker"], cwd=workdir,
                                env={**env, **extra}, stdout=subprocess.DEVNULL, stderr=err)
        procs.append(proc)
        return proc

    try:
        run_id = str(uuid.uuid4())
        store.submit(run_id, "What is X?")
        first = start(KILL_HANG_ROLE=STAGES[stage], KILL_HANG_ASPECT=aspect)
        _wait(lambda: (store.get(run_id) or {}).get("status") == S.AWAITING_APPROVAL, 60, "the plan")
        graph = build_graph(checkpointer=RedisCheckpointSaver(backend.binary, prefix=backend.prefix))
        sqs = graph.get_state({"configurable": {"thread_id": run_id}}).values["sub_questions"]
        store.approve(run_id, sqs)
        _wait(lambda: any(c[4] == "hang" for c in _calls(log)), 60, f"the hang in {stage} of {aspect}")
        time.sleep(1.0)                                  # let the other branches finish and checkpoint
        first.send_signal(signal.SIGKILL)
        first.wait(timeout=10)
        second = start()
        record = _wait(lambda: (r := store.get(run_id)) and r["status"] in S.TERMINAL and r, 120, "the resumed run")
        second.send_signal(signal.SIGTERM)
        second.wait(timeout=20)
    finally:
        for proc in procs:
            if proc.poll() is None:
                proc.kill()

    calls = _calls(log)
    done_first = Counter((role, asp) for pid, role, asp, _, st in calls if pid == first.pid and st == "ok")
    redo_tokens = redo_calls = second_tokens = 0
    seen: Counter = Counter()
    for pid, role, asp, tokens, st in calls:
        if pid != second.pid or st != "ok":
            continue
        second_tokens += tokens
        seen[(role, asp)] += 1
        if seen[(role, asp)] <= done_first[(role, asp)]:      # the first worker had already finished this call
            redo_tokens += tokens
            redo_calls += 1
    first_tokens = sum(c[3] for c in calls if c[0] == first.pid and c[4] == "ok")
    return {"stage": stage, "aspect": aspect, "status": record["status"], "redo_tokens": redo_tokens,
            "redo_calls": redo_calls, "first_tokens": first_tokens, "second_tokens": second_tokens}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--trials", type=int, default=9)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--label", default="")
    a = ap.parse_args(argv)
    rng = random.Random(a.seed)
    points = [(rng.choice(list(STAGES)), f"aspect {rng.randrange(N_SUB_QUESTIONS)}") for _ in range(a.trials)]
    urls = redis_backends.server_url()
    url = next(urls)
    if not url:
        print("no redis-server available (install it or set TEST_REDIS_URL)")
        return 2
    results = []
    try:
        for stage, aspect in points:
            backend = redis_backends.real_backend(url)
            with tempfile.TemporaryDirectory(prefix="kill-test-") as tmp:
                try:
                    r = trial(backend, stage, aspect, Path(tmp))
                finally:
                    redis_backends.cleanup(backend)
            results.append(r)
            print(f"  kill in {r['stage']:10s} of {r['aspect']}: {r['status']:6s} redo {r['redo_tokens']:5d} tokens "
                  f"({r['redo_calls']} call(s)); resumed worker spent {r['second_tokens']} tokens", flush=True)
    finally:
        urls.close()
    label = f" [{a.label}]" if a.label else ""
    total = sum(r["redo_tokens"] for r in results)
    ok = sum(r["status"] == S.DONE for r in results)
    print(f"\nRESULT{label}: {len(results)} kills, {ok} finished after resume; tokens spent redoing finished work: "
          f"total {total}, mean {total / max(1, len(results)):.0f} per crash")
    by_stage: dict[str, list[int]] = {}
    for r in results:
        by_stage.setdefault(r["stage"], []).append(r["redo_tokens"])
    for stage, vals in by_stage.items():
        print(f"  {stage:10s}: mean redo {sum(vals) / len(vals):.0f} tokens over {len(vals)} kill(s)")
    return 0 if ok == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
