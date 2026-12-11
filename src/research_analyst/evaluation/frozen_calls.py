"""
evaluation/frozen_calls.py — one shared answer for the planner and query-rewrite calls of every benchmark side.

The before/after benchmark compares two pipeline versions.  Their planner and query-rewrite code is identical, but
each side used to sample its own plan and its own rewritten queries, so the two sides ran different searches and read
different pages: a change in completeness could not be told apart from a change in evidence.

``FrozenCalls`` wraps ``llm.generate``.  A planner or query-rewrite call (recognised by its system prompt) is keyed by
(kind, the user message, the repeat index) and answered from ``root/<kind>_<hash>.json``: the first side to make the
call records it, every other side replays it.  Same plan + same rewritten queries -> the same search queries -> the
same fixture-store results and pages.  Every other call (Reader, Synthesizer, Writer, ...) passes through unchanged.

Standard library only: the before side imports it by file path while running an older package version.
"""
from __future__ import annotations

import hashlib
import json
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

# The first line of each system prompt (identical in both pipeline versions).
KINDS: dict[str, str] = {
    "planner": "You are a research planning assistant.",
    "rewrite": "You write web search queries.",
}


def _h(*parts: Any) -> str:
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:24]


def _texts(prompt: Any, system: Any) -> tuple[str, str]:
    """(system text, last user message) of a generate() call, for a message list or a plain prompt string."""
    if isinstance(prompt, str):
        return str(system or ""), prompt
    msgs = [m for m in prompt if isinstance(m, dict)]
    sys_text = "\n".join(str(m.get("content", "")) for m in msgs if m.get("role") == "system") or str(system or "")
    users = [str(m.get("content", "")) for m in msgs if m.get("role") == "user"]
    return sys_text, users[-1] if users else ""


class FrozenCalls:
    """Drop-in for ``llm.generate``: planner / query-rewrite answers come from a store shared by all sides."""

    def __init__(self, inner: Callable[..., Any], root: Path) -> None:
        self.inner = inner
        self.root = root
        root.mkdir(parents=True, exist_ok=True)
        self.sample = 0              # the repeat in progress (set by the driver): repeat k of a query has its own plan
        self.recorded = 0
        self.replayed = 0

    def kind(self, prompt: Any, system: Any = None) -> str | None:
        sys_text, _ = _texts(prompt, system)
        return next((k for k, marker in KINDS.items() if sys_text.lstrip().startswith(marker)), None)

    def __call__(self, prompt: Any, **kw: Any) -> Any:
        kind = self.kind(prompt, kw.get("system"))
        if kind is None:
            return self.inner(prompt, **kw)
        _, user = _texts(prompt, kw.get("system"))
        # a parse retry appends turns, so the whole conversation is part of the key, not only the last message
        convo = prompt if not isinstance(prompt, str) else [{"role": "user", "content": prompt}]
        path = self.root / f"{kind}_{_h(kind, convo, self.sample)}.json"
        want_usage = bool(kw.pop("return_usage", False))
        on_text = kw.pop("on_text", None)
        if path.exists():
            data = json.loads(path.read_text("utf-8"))
            text, usage = data["text"], data["usage"]
            self.replayed += 1
        else:
            text, usage = self.inner(prompt, return_usage=True, **kw)
            tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}.tmp")
            tmp.write_text(json.dumps({"kind": kind, "sample": self.sample, "user": user[:2000], "text": text,
                                       "usage": usage}, indent=1, default=str), "utf-8")
            tmp.replace(path)
            self.recorded += 1
        if on_text is not None:
            on_text(text)
        return (text, usage) if want_usage else text
