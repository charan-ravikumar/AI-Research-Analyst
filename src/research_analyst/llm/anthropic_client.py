"""
llm/anthropic_client.py — Claude for the LLM judges ONLY (llm/judge.py); every generation call stays on Gemini.

Endpoints (first match wins):
  * Snowflake, SQL route ("snowflake-sql", the default with SNOWFLAKE_PAT + SNOWFLAKE_ACCOUNT_URL): the Snowflake SQL
        API (POST <account>/api/v2/statements, PAT as bearer token) runs
        ``SELECT AI_COMPLETE(model => ?, prompt => ?, model_parameters => ?, show_details => TRUE)`` with the prompt as a
        BIND VARIABLE (never spliced into SQL).  Works on accounts where the Cortex Messages endpoint is blocked.
        AI_COMPLETE takes one prompt string, so the system prompt and turns are rendered into it; it reports prompt /
        completion / total tokens (no thinking breakdown); effort is not supported there.
  * Snowflake, Messages route ("snowflake", SNOWFLAKE_CLAUDE_ROUTE=messages): Cortex serves the Anthropic Messages API at
        <account>/api/v2/cortex; the anthropic SDK talks to it with the PAT as bearer token.
  * Anthropic API ("anthropic"): ANTHROPIC_API_KEY, anthropic SDK.

One request per call, no SDK retries (``max_retries=0``): retries, backoff and the circuit breaker are client.py's
``_run``, the same policy Gemini calls get.  Request shape for the Claude 5.5 models: no ``temperature`` (non-default
sampling values are rejected), thinking left at its adaptive default, effort optional via ``output_config``, no
assistant prefill.  The judges ask for JSON in their prompts and parse it themselves, so no schema is sent.
"""
from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable
from typing import Any

import anthropic
import httpx

from research_analyst.config import settings

PROVIDER = "anthropic"
_lock = threading.Lock()
_clients: dict[tuple[str, str, str], anthropic.Anthropic] = {}


class ClaudeRefusal(RuntimeError):
    """Claude declined the request (stop_reason "refusal").  Not retried: the same request would be declined again."""


class SnowflakeSQLError(RuntimeError):
    """A failed SQL API call.  ``status_code`` drives client._run's retry decision (429/5xx retried, 4xx not)."""

    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(f"Snowflake SQL API {status_code}: {message}")
        self.status_code = status_code


def endpoint() -> str:
    """"snowflake-sql" | "snowflake" | "anthropic" | "" (no Claude credentials configured)."""
    if settings.snowflake_pat.strip() and settings.snowflake_account_url.strip():
        return "snowflake" if settings.snowflake_claude_route == "messages" else "snowflake-sql"
    if settings.anthropic_api_key.strip():
        return "anthropic"
    return ""


def credentials() -> list[tuple[str, str]]:
    """[(id, secret)] in the shape client._run expects; the id ("snowflake"/"anthropic") is what logs show."""
    ep = endpoint()
    if ep in ("snowflake", "snowflake-sql"):
        return [(ep, settings.snowflake_pat.strip())]
    if ep == "anthropic":
        return [(ep, settings.anthropic_api_key.strip())]
    return []


def account_base_url(account_url: str) -> str:
    """https://<account host> for an account URL given with or without https:// (a bare host is common)."""
    host = account_url.strip().rstrip("/")
    if not host.startswith(("https://", "http://")):
        host = "https://" + host
    return host


def cortex_base_url(account_url: str) -> str:
    """The Cortex Messages API root for an account URL."""
    return account_base_url(account_url) + "/api/v2/cortex"


def _make_client(ep: str, secret: str) -> anthropic.Anthropic:
    common: dict[str, Any] = {"max_retries": 0, "timeout": settings.anthropic_timeout_seconds}
    if ep == "snowflake":
        return anthropic.Anthropic(
            api_key="not-used",                                            # Cortex authenticates the bearer PAT below
            base_url=cortex_base_url(settings.snowflake_account_url),
            default_headers={"Authorization": f"Bearer {secret}"}, **common)
    return anthropic.Anthropic(api_key=secret, **common)


# Tests replace this with a fake that has ``.messages.create(**kwargs)``.
client_factory: Callable[[str, str], Any] = _make_client


def _get_client(ep: str, secret: str) -> Any:
    key = (ep, secret, settings.snowflake_account_url.strip())
    with _lock:
        c = _clients.get(key)
        if c is None:
            c = client_factory(ep, secret)
            _clients[key] = c
        return c


def reset_clients() -> None:
    with _lock:
        _clients.clear()


def _split(messages: list[dict]) -> tuple[str | None, list[dict]]:
    system = "\n\n".join(str(m.get("content", "")) for m in messages if m.get("role") == "system") or None
    turns = [{"role": m["role"], "content": str(m.get("content", ""))} for m in messages if m.get("role") in ("user", "assistant")]
    return system, turns


def _usage(response: Any, model: str, ep: str, latency: float) -> dict:
    u = getattr(response, "usage", None)
    inp = int(getattr(u, "input_tokens", 0) or 0) + int(getattr(u, "cache_read_input_tokens", 0) or 0) \
        + int(getattr(u, "cache_creation_input_tokens", 0) or 0)
    out = int(getattr(u, "output_tokens", 0) or 0)                       # includes thinking
    details = getattr(u, "output_tokens_details", None)
    thinking = int(getattr(details, "thinking_tokens", 0) or 0)
    stop = getattr(response, "stop_reason", None)
    return {
        "provider": PROVIDER, "endpoint": ep, "model": model,
        "prompt_tokens": inp, "completion_tokens": max(out - thinking, 0), "thinking_tokens": thinking,
        "total_tokens": inp + out, "latency_s": round(latency, 3),
        "finish_reason": "length" if stop == "max_tokens" else stop,
    }


def generate(messages: list[dict], *, model: str, max_tokens: int, api_key: str, endpoint_id: str,
             effort: str = "") -> tuple[str, dict]:
    """One Claude call on ``endpoint_id``.  Returns (text, usage) in the project's usage-dict shape.  Raises on a refusal."""
    if endpoint_id == "snowflake-sql":
        return _generate_sql(messages, model=model, max_tokens=max_tokens, pat=api_key)
    system, turns = _split(messages)
    kwargs: dict[str, Any] = {"model": model, "max_tokens": max(max_tokens, settings.claude_min_max_tokens),
                              "messages": turns}
    if system:
        kwargs["system"] = system
    if effort:
        kwargs["output_config"] = {"effort": effort}
    t0 = time.perf_counter()
    response = _get_client(endpoint_id, api_key).messages.create(**kwargs)
    usage = _usage(response, model, endpoint_id, time.perf_counter() - t0)
    if getattr(response, "stop_reason", None) == "refusal":
        details = getattr(response, "stop_details", None)
        raise ClaudeRefusal(f"{model} declined the judge request (category={getattr(details, 'category', None)})")
    text = "".join(getattr(b, "text", "") for b in (getattr(response, "content", None) or []) if getattr(b, "type", "") == "text")
    return text, usage


# ── Snowflake SQL route: AI_COMPLETE through the SQL API ─────────────────────

_AI_COMPLETE_SQL = "SELECT AI_COMPLETE(model => ?, prompt => ?, model_parameters => PARSE_JSON(?), show_details => TRUE)"


def _make_sql_client() -> httpx.Client:
    return httpx.Client(timeout=settings.anthropic_timeout_seconds + 15)


# Tests replace this with an httpx.Client on a MockTransport.
sql_client_factory: Callable[[], httpx.Client] = _make_sql_client


def render_prompt(messages: list[dict]) -> str:
    """AI_COMPLETE takes one prompt string: the system text first, then the turns, labelled.  A single user turn is
    passed as is; a retry conversation (user -> assistant -> user) keeps the model's earlier answer visible."""
    system, turns = _split(messages)
    if len(turns) == 1 and turns[0]["role"] == "user":
        body = turns[0]["content"]
    else:
        label = {"user": "USER", "assistant": "YOUR PREVIOUS ANSWER"}
        body = "\n\n".join(f"[{label[t['role']]}]\n{t['content']}" for t in turns)
    return f"{system}\n\n{body}" if system else body


def _sql_error(resp: httpx.Response) -> SnowflakeSQLError:
    try:
        msg = str(resp.json().get("message", ""))[:300]
    except ValueError:
        msg = resp.text[:300]
    return SnowflakeSQLError(resp.status_code, msg or resp.reason_phrase)


def run_statement(statement: str, values: list[str], *, pat: str) -> Any:
    """Run one SQL statement through the Snowflake SQL API with TEXT bind ``values`` (never spliced into the SQL) and
    return the first cell.  Polls while the statement is still running.  Shared with llm/cortex_client.py."""
    base = account_base_url(settings.snowflake_account_url)
    headers = {"Authorization": f"Bearer {pat}", "X-Snowflake-Authorization-Token-Type": "PROGRAMMATIC_ACCESS_TOKEN",
               "Content-Type": "application/json", "Accept": "application/json", "User-Agent": "research-analyst/0.1"}
    body: dict[str, Any] = {
        "statement": statement,
        "timeout": int(settings.anthropic_timeout_seconds),
        "bindings": {str(i): {"type": "TEXT", "value": v} for i, v in enumerate(values, 1)},
    }
    if settings.snowflake_warehouse.strip():
        body["warehouse"] = settings.snowflake_warehouse.strip()
    if settings.snowflake_role.strip():
        body["role"] = settings.snowflake_role.strip()
    with sql_client_factory() as http:
        resp = http.post(f"{base}/api/v2/statements", headers=headers, json=body)
        deadline = time.monotonic() + settings.anthropic_timeout_seconds
        while resp.status_code == 202:                       # still running: poll the statement handle
            handle = resp.json().get("statementHandle")
            if not handle or time.monotonic() > deadline:
                raise SnowflakeSQLError(408, "statement did not finish in time")
            time.sleep(1.0)
            resp = http.get(f"{base}/api/v2/statements/{handle}", headers=headers)
    if resp.status_code != 200:
        raise _sql_error(resp)
    try:
        return resp.json()["data"][0][0]
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        raise SnowflakeSQLError(502, f"unexpected AI_COMPLETE result ({type(exc).__name__}): {resp.text[:300]!r}") from exc


def _generate_sql(messages: list[dict], *, model: str, max_tokens: int, pat: str) -> tuple[str, dict]:
    params = {"max_tokens": max(max_tokens, settings.claude_min_max_tokens)}
    t0 = time.perf_counter()
    cell = run_statement(_AI_COMPLETE_SQL, [model, render_prompt(messages), json.dumps(params)], pat=pat)
    if cell is None:   # AI_COMPLETE gives SQL NULL, not an error, when Claude declines (e.g. a safety refusal)
        raise ClaudeRefusal(f"{model} declined the judge request (AI_COMPLETE returned NULL)")
    try:
        detail = json.loads(cell) if isinstance(cell, str) else cell
        text = str(detail["choices"][0]["messages"])
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        raise SnowflakeSQLError(502, f"unexpected AI_COMPLETE result ({type(exc).__name__}): {str(cell)[:300]!r}") from exc
    u = detail.get("usage") or {}
    prompt_t, completion_t = int(u.get("prompt_tokens") or 0), int(u.get("completion_tokens") or 0)
    usage = {"provider": PROVIDER, "endpoint": "snowflake-sql", "model": str(detail.get("model") or model),
             "prompt_tokens": prompt_t, "completion_tokens": completion_t, "thinking_tokens": None,
             "total_tokens": int(u.get("total_tokens") or prompt_t + completion_t),
             "latency_s": round(time.perf_counter() - t0, 3), "finish_reason": None}
    return text, usage
