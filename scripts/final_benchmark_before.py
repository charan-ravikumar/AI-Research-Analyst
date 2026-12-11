"""
The BEFORE side of the final benchmark: run the pipeline on ``main`` and write portable records for
research_analyst.evaluation.final_benchmark (which scores both sides with one judge).

    git worktree add --detach /tmp/main_wt origin/main
    PYTHONPATH=/tmp/main_wt/src python scripts/final_benchmark_before.py --repo . --out <before.jsonl>

It imports main's package (PYTHONPATH puts it first), so it must not import anything that only exists in the current
code.  What it adds around main, without changing main's pipeline code:
  * the same model calls as the after side: main's Gemini client is pointed at Snowflake Cortex AI_COMPLETE (the fast
    agents on gemini-3.5-flash, the writer on gemini-3.8-flash), using SNOWFLAKE_PAT / SNOWFLAKE_ACCOUNT_URL from the
    repo's .env (never printed);
  * the same search / page / arXiv / PDF fixture files as the after side (the current FixtureStore's key scheme);
  * the same settings (the ``cost_baseline`` eval config) and a separate LLM cache slot per run;
  * the same plan and rewritten search queries as the after side: planner / query-rewrite calls go through the shared
    store of evaluation/frozen_calls.py (loaded by file path from the current checkout), so both sides search alike.
The record format is final_benchmark.record_from_state's (duplicated here on purpose: different package versions).
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import re
import sys
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any

FAST_MODEL, STRONG_MODEL = "gemini-3.5-flash", "gemini-3.8-flash"
REPEATS, SAMPLE_OFFSET = 3, 300
_TMP = Path(tempfile.mkdtemp(prefix="final-before-"))
SETTINGS_ENV = {
    "GEMINI_FAST_MODEL": FAST_MODEL, "GEMINI_STRONG_MODEL": STRONG_MODEL, "GEMINI_STRONG_AGENTS": "writer",
    "DEBATE_MAX_ROUNDS": "0", "GROUNDING_JUDGE": "false", "QUERY_REWRITE": "llm", "SEARCH_MODE": "fixed",
    "TOKEN_BUDGET_PER_RUN": "0", "GEMINI_API_KEY": "unused-snowflake-route", "GEMINI_API_KEY_2": "",
    "GEMINI_RATE_LIMITS": "{}", "GEMINI_THINKING_LEVEL": "", "LANGFUSE_PUBLIC_KEY": "", "LANGFUSE_SECRET_KEY": "",
    "LLM_QUOTA_FILE": str(_TMP / "quota.json"), "RUNS_FILE": str(_TMP / "runs.jsonl"),
    "LOG_FILE": str(_TMP / "trace.jsonl"), "LLM_PRICE_PER_1M_TOKENS": "",
}


def _dotenv(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in path.read_text("utf-8").splitlines():
        m = re.match(r"\s*([A-Z0-9_]+)\s*=\s*(.*)\s*$", line)
        if m and not line.lstrip().startswith("#"):
            out[m.group(1)] = m.group(2).strip().strip('"').strip("'")
    return out


# ── Snowflake Cortex shim for main's Gemini client ────────────────────────────

class CortexError(RuntimeError):
    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(f"Snowflake SQL API {status_code}: {message}")
        self.status_code = status_code


_SQL_TEXT = "SELECT AI_COMPLETE(model => ?, prompt => ?, model_parameters => PARSE_JSON(?), show_details => TRUE)"
_SQL_JSON = ("SELECT AI_COMPLETE(model => ?, prompt => ?, model_parameters => PARSE_JSON(?), "
             "response_format => PARSE_JSON(?), show_details => TRUE)")
_JSON_ONLY = "Answer with a single JSON object only, no prose and no code fences."


def _render(messages: list[dict]) -> str:
    system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
    turns = [m for m in messages if m["role"] in ("user", "assistant")]
    if len(turns) == 1 and turns[0]["role"] == "user":
        body = turns[0]["content"]
    else:
        label = {"user": "USER", "assistant": "YOUR PREVIOUS ANSWER"}
        body = "\n\n".join(f"[{label[t['role']]}]\n{t['content']}" for t in turns)
    return f"{system}\n\n{body}" if system else body


def _inline(schema: Any, defs: dict | None = None) -> Any:
    defs = schema.get("$defs", {}) if defs is None and isinstance(schema, dict) else (defs or {})
    if isinstance(schema, dict):
        if "$ref" in schema:
            return _inline(defs[schema["$ref"].rsplit("/", 1)[-1]], defs)
        return {k: _inline(v, defs) for k, v in schema.items() if k not in ("$defs", "title", "default")}
    if isinstance(schema, list):
        return [_inline(x, defs) for x in schema]
    return schema


def make_cortex_generate(pat: str, account_url: str) -> Any:
    import httpx
    base = account_url.strip().rstrip("/")
    base = base if base.startswith("http") else f"https://{base}"
    headers = {"Authorization": f"Bearer {pat}", "X-Snowflake-Authorization-Token-Type": "PROGRAMMATIC_ACCESS_TOKEN",
               "Content-Type": "application/json", "Accept": "application/json", "User-Agent": "research-analyst/0.1"}

    def generate(messages: list[dict], *, model: str, temperature: float = 0.2, max_tokens: int = 2048,
                 json_mode: bool = False, schema: Any = None, on_text: Any = None, api_key: str | None = None) -> tuple:
        prompt = _render(messages)
        if json_mode and schema is None:
            prompt = f"{prompt}\n\n{_JSON_ONLY}"
        params = json.dumps({"max_tokens": max_tokens, "temperature": temperature})
        values = [model, prompt, params]
        if schema is not None:
            raw = schema.model_json_schema() if hasattr(schema, "model_json_schema") else dict(schema)
            values.append(json.dumps({"type": "json", "schema": _inline(raw)}))
        body = {"statement": _SQL_JSON if schema is not None else _SQL_TEXT, "timeout": 120,
                "bindings": {str(i): {"type": "TEXT", "value": v} for i, v in enumerate(values, 1)}}
        t0 = time.perf_counter()
        with httpx.Client(timeout=150) as http:
            resp = http.post(f"{base}/api/v2/statements", headers=headers, json=body)
            deadline = time.monotonic() + 140
            while resp.status_code == 202:
                handle = resp.json().get("statementHandle")
                if not handle or time.monotonic() > deadline:
                    raise CortexError(408, "statement did not finish in time")
                time.sleep(1.0)
                resp = http.get(f"{base}/api/v2/statements/{handle}", headers=headers)
        if resp.status_code != 200:
            try:
                msg = str(resp.json().get("message", ""))[:300]
            except ValueError:
                msg = resp.text[:300]
            raise CortexError(resp.status_code, msg)
        cell = resp.json()["data"][0][0]
        if cell is None:
            raise CortexError(422, f"{model} returned no answer (AI_COMPLETE returned NULL)")
        detail = json.loads(cell) if isinstance(cell, str) else cell
        if schema is not None:
            raw_msg = detail["structured_output"][0]["raw_message"]
            text = raw_msg if isinstance(raw_msg, str) else json.dumps(raw_msg, ensure_ascii=False)
        else:
            text = str(detail["choices"][0]["messages"])
        u = detail.get("usage") or {}
        p, c = int(u.get("prompt_tokens") or 0), int(u.get("completion_tokens") or 0)
        if on_text is not None:
            on_text(text)
        return text, {"provider": "gemini", "endpoint": "snowflake-sql", "model": str(detail.get("model") or model),
                      "prompt_tokens": p, "completion_tokens": c, "thinking_tokens": None,
                      "total_tokens": int(u.get("total_tokens") or p + c),
                      "latency_s": round(time.perf_counter() - t0, 3), "finish_reason": None}

    return generate


# ── the current FixtureStore's key scheme, so both sides share one fixture set ─

def _h(*parts: Any) -> str:
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:24]


def _write(path: Path, data: Any) -> None:
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}.tmp")
    tmp.write_text(json.dumps(data, indent=1), "utf-8")
    tmp.replace(path)


_MISSING = object()


def _load(path: Path) -> Any:
    """The fixture's JSON, or _MISSING when it was never recorded (sync: kept out of the async callers)."""
    return json.loads(path.read_text("utf-8")) if path.exists() else _MISSING


def _done(out: Path) -> set[tuple[str, int]]:
    if not out.exists():
        return set()
    return {(r["query_id"], r["sample"]) for r in map(json.loads, out.read_text("utf-8").splitlines()) if r}


def _append(out: Path, rec: dict) -> None:
    with out.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, default=str) + "\n")


class SharedFixtures:
    def __init__(self, root: Path, live: dict[str, Any], result_cls: Any) -> None:
        self.root, self.live, self.R = root, live, result_cls
        self.recorded = self.replayed = 0

    async def _results(self, p: Path, call: Any) -> list:
        data = _load(p)
        if data is not _MISSING:
            self.replayed += 1
            return [self.R(**r) for r in data]
        results = await call()
        _write(p, [r.model_dump() for r in results])
        self.recorded += 1
        return list(results)

    async def search(self, query: str, *, sub_question: str = "", max_results: int = 5) -> list:
        return await self._results(self.root / f"search_{_h(query)}.json", lambda: self.live["search"](
            query, sub_question=sub_question, max_results=max_results))

    async def arxiv(self, query: str, *, sub_question: str = "", max_results: int = 3, **_: Any) -> list:
        return await self._results(self.root / f"arxiv_{_h(query, sub_question, max_results)}.json",
                                   lambda: self.live["arxiv"](query, sub_question=sub_question, max_results=max_results))

    async def fetch(self, urls: Any, **kw: Any) -> dict[str, str]:
        urls = list(dict.fromkeys(urls))
        out: dict[str, str] = {}
        missing = []
        for u in urls:
            data = _load(self.root / f"page_{_h(u)}.json")
            if data is not _MISSING:
                self.replayed += 1
                text = data.get("text")
                if text:
                    out[u] = text
            else:
                missing.append(u)
        if missing:
            live = await self.live["fetch"](missing, **kw)
            for u in missing:
                text = (live.get(u) or "")[:60_000] or None
                _write(self.root / f"page_{_h(u)}.json", {"url": u, "text": text})
                if text:
                    out[u] = text
            self.recorded += len(missing)
        return out

    async def pdf_text(self, abs_url: str, **_: Any) -> str | None:
        p = self.root / f"pdf_{_h(abs_url)}.json"
        data = _load(p)
        if data is not _MISSING:
            self.replayed += 1
            return data.get("text") or None
        text = await self.live["pdf"](abs_url)
        _write(p, {"url": abs_url, "text": text or None})
        self.recorded += 1
        return text or None


# ── portable record (same format as final_benchmark.record_from_state) ─────────

def _get(obj: Any, key: str, default: Any = "") -> Any:
    return obj.get(key, default) if isinstance(obj, dict) else getattr(obj, key, default)


def _frozen_calls_class(repo: Path) -> Any:
    """FrozenCalls from the CURRENT checkout (standard library only), whatever package version is on the path."""
    import importlib.util
    path = repo / "src" / "research_analyst" / "evaluation" / "frozen_calls.py"
    spec = importlib.util.spec_from_file_location("_frozen_calls_current", path)
    if spec is None or spec.loader is None:
        raise SystemExit(f"cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.FrozenCalls


def record_from_state(state: dict, *, query_id: str, query: str, sample: int, wall_s: float) -> dict:
    sources: dict[str, dict] = {}
    for r in state.get("search_results", []):
        url = str(_get(r, "url"))
        text = str(r.evidence_text()) if hasattr(r, "evidence_text") else str(_get(r, "full_text") or _get(r, "snippet"))
        if len(text) > len(sources.get(url, {}).get("text", "")):
            sources[url] = {"url": url, "title": str(_get(r, "title")), "text": text[:20_000]}
    return {
        "side": "before", "query_id": query_id, "query": query, "sample": sample, "wall_s": round(wall_s, 2),
        "error": None, "final_report": state.get("final_report", ""),
        "references": [{"n": int(x["n"]), "url": x["url"], "title": x.get("title", "")}
                       for x in state.get("references", [])],
        "facts": [{"content": str(_get(f, "content")), "source_url": str(_get(f, "source_url")),
                   "quote": str(_get(f, "quote", "") or ""), "passage_id": str(_get(f, "passage_id", "") or "")}
                  for f in state.get("extracted_facts", [])],
        "sources": list(sources.values()), "citation_stats": state.get("citation_stats", {}),
        "usage": state.get("usage_summary", {}),
        "branch_failures": sum(1 for x in state.get("routing_history", []) if str(x).startswith("branch_failed")),
    }


# ── run ───────────────────────────────────────────────────────────────────────

async def run(repo: Path, out: Path, n_queries: int, samples: range, frozen: bool = True) -> None:
    import research_analyst.agents.react_search as RS
    import research_analyst.agents.searcher as S
    from research_analyst import llm
    from research_analyst.config import settings
    from research_analyst.evaluation import harness as H
    from research_analyst.llm import gemini_client
    from research_analyst.models.search_result import SearchResult
    from research_analyst.pipeline.graph import app
    from research_analyst.retrieval.arxiv import fetch_pdf_text, search_arxiv
    from research_analyst.retrieval.fetch import fetch_many
    from research_analyst.retrieval.web_search import search_web

    evaluation = repo / "src" / "research_analyst" / "evaluation"
    golden = json.loads((evaluation / "golden_queries.json").read_text("utf-8"))
    queries = golden[:n_queries] if n_queries else golden
    store = SharedFixtures(evaluation / "fixtures", {"search": search_web, "fetch": fetch_many, "arxiv": search_arxiv,
                                                     "pdf": fetch_pdf_text}, SearchResult)
    S.search_web, S.fetch_many, S.search_arxiv = store.search, store.fetch, store.arxiv
    S.fetch_pdf_text = store.pdf_text
    RS.search_web, RS.fetch_many, RS.search_arxiv = store.search, store.fetch, store.arxiv
    inner = llm.generate
    done = _done(out)
    frozen_cls = _frozen_calls_class(repo) if frozen else None
    for sample in samples:
        cached = H.CachedLLM(inner, cache_dir=evaluation / ".llm_cache" / f"final_before_s{sample}")
        shared = frozen_cls(cached, evaluation / "fixtures" / "frozen_calls") if frozen_cls else None
        if shared is not None:
            shared.sample = sample
        llm.generate = shared or cached
        for q in queries:
            if (q["id"], sample) in done:
                continue
            st = H._initial_state(q["query"])
            sid = st["session_id"] = str(uuid.uuid4())
            t0 = time.time()
            try:
                state = await asyncio.wait_for(app.ainvoke(st, config={"configurable": {"thread_id": sid}}),
                                               settings.run_timeout_seconds)
                rec = record_from_state(state, query_id=q["id"], query=q["query"], sample=sample,
                                        wall_s=time.time() - t0)
            except Exception as exc:  # noqa: BLE001 — record the failure, keep going
                rec = {"side": "before", "query_id": q["id"], "query": q["query"], "sample": sample,
                       "wall_s": round(time.time() - t0, 2), "error": f"{type(exc).__name__}: {str(exc)[:300]}"}
            _append(out, rec)
            frozen_note = (f" | plan/rewrite {shared.recorded} recorded / {shared.replayed} replayed"
                           if shared is not None else "")
            print(f"[before {q['id']} r{sample}] {rec['wall_s']:.0f}s {rec['error'] or 'ok'} "
                  f"| fixtures {store.recorded} recorded / {store.replayed} replayed{frozen_note}", flush=True)
    _ = gemini_client                                   # patched in main(); kept imported for clarity


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="BEFORE side of the final benchmark (run with main's package).")
    ap.add_argument("--repo", type=Path, required=True, help="the current checkout (its .env, golden queries, fixtures)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--queries", type=int, default=0)
    ap.add_argument("--repeats", type=int, default=REPEATS)
    ap.add_argument("--sample-offset", type=int, default=SAMPLE_OFFSET)
    ap.add_argument("--no-frozen", action="store_true", help="sample the plan and query rewrites freshly")
    a = ap.parse_args(argv)
    env = _dotenv(a.repo / ".env")
    pat, account = env.get("SNOWFLAKE_PAT", ""), env.get("SNOWFLAKE_ACCOUNT_URL", "")
    if not (pat and account):
        print("SNOWFLAKE_PAT / SNOWFLAKE_ACCOUNT_URL missing in .env", file=sys.stderr)
        return 2
    os.environ.update(SETTINGS_ENV)
    if env.get("SNOWFLAKE_WAREHOUSE"):
        os.environ["SNOWFLAKE_WAREHOUSE"] = env["SNOWFLAKE_WAREHOUSE"]
    import research_analyst
    print(f"pipeline package: {Path(research_analyst.__file__).parent}", flush=True)
    from research_analyst.llm import gemini_client
    gemini_client.generate = make_cortex_generate(pat, account) 
    asyncio.run(run(a.repo.resolve(), a.out.resolve(), a.queries,
                    range(a.sample_offset, a.sample_offset + a.repeats), frozen=not a.no_frozen))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
