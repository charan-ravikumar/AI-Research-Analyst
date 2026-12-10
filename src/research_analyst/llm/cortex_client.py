"""
llm/cortex_client.py — INTERNAL: a Gemini model served by Snowflake Cortex instead of the Gemini API.

The SAME model (e.g. gemini-3.8-flash) is reached through the Snowflake SQL API running
``AI_COMPLETE(model, prompt, model_parameters[, response_format], show_details => TRUE)``, with the Snowflake PAT used for
the Claude judge.  Which models go this way is SNOWFLAKE_MODELS; llm/client.py routes them here and keeps its retry /
circuit-breaker policy (without the Gemini free-tier RPM/RPD limits, which do not apply to Snowflake).

Differences from the Gemini API, by design visible in the usage dict (``endpoint: "snowflake-sql"``):
  * AI_COMPLETE takes one prompt string: the system text and turns are rendered into it (anthropic_client.render_prompt).
  * structured output: the Pydantic schema is sent as ``response_format`` with its $defs/$refs inlined (AI_COMPLETE
    returns NULL for a schema that uses $ref); the reply arrives as an object and is returned as JSON text.
  * no thinking setting and no thinking-token count; no streaming (``on_text`` gets the whole answer once).
"""
from __future__ import annotations

import json
import time
from typing import Any

from research_analyst.llm.anthropic_client import SnowflakeSQLError, render_prompt, run_statement

PROVIDER = "gemini"
ENDPOINT = "snowflake-sql"
_SQL_TEXT = "SELECT AI_COMPLETE(model => ?, prompt => ?, model_parameters => PARSE_JSON(?), show_details => TRUE)"
_SQL_JSON = ("SELECT AI_COMPLETE(model => ?, prompt => ?, model_parameters => PARSE_JSON(?), "
             "response_format => PARSE_JSON(?), show_details => TRUE)")
_JSON_ONLY = "Answer with a single JSON object only, no prose and no code fences."
_DROP = {"$defs", "title", "default"}


def inline_schema(schema: dict, defs: dict | None = None) -> Any:
    """``schema`` with every {"$ref": "#/$defs/X"} replaced by X, and $defs / title / default dropped."""
    defs = schema.get("$defs", {}) if defs is None and isinstance(schema, dict) else (defs or {})
    if isinstance(schema, dict):
        if "$ref" in schema:
            return inline_schema(defs[schema["$ref"].rsplit("/", 1)[-1]], defs)
        return {k: inline_schema(v, defs) for k, v in schema.items() if k not in _DROP}
    if isinstance(schema, list):
        return [inline_schema(x, defs) for x in schema]
    return schema


def _response_format(schema: Any) -> dict:
    raw = schema.model_json_schema() if hasattr(schema, "model_json_schema") else dict(schema)
    return {"type": "json", "schema": inline_schema(raw)}


def generate(messages: list[dict], *, model: str, temperature: float, max_tokens: int, json_mode: bool = False,
             schema: Any = None, pat: str) -> tuple[str, dict]:
    """(text, usage) from ``model`` on Cortex.  With ``schema`` the text is the JSON object the schema constrains."""
    prompt = render_prompt(messages)
    if json_mode and schema is None:
        prompt = f"{prompt}\n\n{_JSON_ONLY}"
    params = json.dumps({"max_tokens": max_tokens, "temperature": temperature})
    t0 = time.perf_counter()
    if schema is not None:
        cell = run_statement(_SQL_JSON, [model, prompt, params, json.dumps(_response_format(schema))], pat=pat)
    else:
        cell = run_statement(_SQL_TEXT, [model, prompt, params], pat=pat)
    if cell is None:   # SQL NULL: the model declined, or the request could not be served; the same request would repeat it
        raise SnowflakeSQLError(422, f"{model} returned no answer (AI_COMPLETE returned NULL)")
    try:
        detail = json.loads(cell) if isinstance(cell, str) else cell
        if schema is not None:
            raw = detail["structured_output"][0]["raw_message"]
            text = raw if isinstance(raw, str) else json.dumps(raw, ensure_ascii=False)
        else:
            text = str(detail["choices"][0]["messages"])
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        raise SnowflakeSQLError(502, f"unexpected AI_COMPLETE result ({type(exc).__name__}): {str(cell)[:300]!r}") from exc
    u = detail.get("usage") or {}
    prompt_t, completion_t = int(u.get("prompt_tokens") or 0), int(u.get("completion_tokens") or 0)
    usage = {"provider": PROVIDER, "endpoint": ENDPOINT, "model": str(detail.get("model") or model),
             "prompt_tokens": prompt_t, "completion_tokens": completion_t, "thinking_tokens": None,
             "total_tokens": int(u.get("total_tokens") or prompt_t + completion_t),
             "latency_s": round(time.perf_counter() - t0, 3), "finish_reason": None}
    return text, usage
