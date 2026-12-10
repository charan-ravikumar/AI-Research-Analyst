"""
A real worker process with a scripted LLM and search, for tests/manual/kill_test.py:  python -m tests.manual.kill_worker

Environment:
  REDIS_URL, QUEUE_NAMESPACE   the queue and checkpoints to use
  KILL_CALL_LOG                one line per LLM call: "<pid>|<role>|<aspect>|<tokens>|<ok or hang>"
  KILL_HANG_ROLE               the LLM role that never returns for KILL_HANG_ASPECT ("rewriter" = search stage,
  KILL_HANG_ASPECT             "reader" = read stage, "synth" = synthesize stage); empty = never hang

Tokens are estimated as (prompt characters + answer characters) / 4, the same for every run, so a call repeated after a
crash costs exactly what it cost the first time.
"""
import json
import os
import re
import time

import research_analyst.agents.searcher as searcher
from research_analyst import llm
from research_analyst.jobs.worker import main
from tests.helpers import FakeLLM, make_search

_LOG = os.environ["KILL_CALL_LOG"]
_HANG_ROLE = os.environ.get("KILL_HANG_ROLE", "")
_HANG_ASPECT = os.environ.get("KILL_HANG_ASPECT", "")


def _log(role: str, aspect: str, tokens: int, status: str) -> None:
    with open(_LOG, "a", encoding="utf-8") as fh:
        fh.write(f"{os.getpid()}|{role}|{aspect}|{tokens}|{status}\n")


class TokenLoggingLLM(FakeLLM):
    def __call__(self, prompt, **kwargs):
        role = self.role_of(prompt)
        found = re.search(r"aspect \d", json.dumps(prompt[1:] if isinstance(prompt, list) else prompt))
        aspect = found.group(0) if found else ""
        if role == _HANG_ROLE and _HANG_ASPECT and aspect == _HANG_ASPECT:
            _log(role, aspect, 0, "hang")
            time.sleep(3600)                                     # the kill lands here
        out = super().__call__(prompt, **kwargs)
        text = out[0] if isinstance(out, tuple) else out
        tokens = (len(json.dumps(prompt)) + len(text)) // 4
        _log(role, aspect, tokens, "ok")
        return out


if __name__ == "__main__":
    llm.generate = TokenLoggingLLM()
    searcher.search_web = make_search()

    async def _nothing(*args, **kwargs):
        return {}

    async def _no_results(*args, **kwargs):
        return []

    searcher.fetch_many, searcher.search_arxiv = _nothing, _no_results
    main()
