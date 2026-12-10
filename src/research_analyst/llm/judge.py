"""
llm/judge.py — the one entry point for LLM-judge calls (grounding judge + evaluation judge).

    from research_analyst import llm
    text, usage = llm.judge_generate(messages, return_usage=True, json_mode=True, max_tokens=1200)

JUDGE_PROVIDER picks the backend: "gemini" (the normal Gemini path, ``llm.generate``) or "anthropic" (Claude through
llm/anthropic_client.py, via Snowflake Cortex or the Anthropic API).  Nothing else in the project may call Claude:
generation stays on Gemini.  Both backends go through client.py's retry / backoff / circuit-breaker policy.
"""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

from research_analyst.config import settings
from research_analyst.llm import anthropic_client, client

DEFAULT_CLAUDE_JUDGE = "claude-haiku-5-5"


def _is_claude(model: str) -> bool:
    return model.strip().lower().startswith("claude")


def judge_target(provider: str | None = None, model: str | None = None) -> tuple[str, str]:
    """(provider, model) the judge will use.  Explicit arguments win over JUDGE_PROVIDER / JUDGE_MODEL.

    anthropic: JUDGE_MODEL (default claude-haiku-5-5).
    gemini:    JUDGE_MODEL when it is not a Claude name, else the fast Gemini model."""
    prov = (provider or settings.judge_provider or "gemini").lower()
    if prov not in ("gemini", "anthropic"):
        raise ValueError(f"unknown judge provider {prov!r}; use 'gemini' or 'anthropic'")
    if model:
        return prov, model
    configured = (settings.judge_model or "").strip()
    if prov == "anthropic":
        return prov, configured or DEFAULT_CLAUDE_JUDGE
    return prov, configured if configured and not _is_claude(configured) else settings.gemini_fast_model


def judge_info(provider: str | None = None, model: str | None = None) -> dict[str, str]:
    """What gets recorded next to every judged result: provider, model and (for Claude) the endpoint."""
    prov, name = judge_target(provider, model)
    return {"judge_provider": prov, "judge_model": name,
            "judge_endpoint": (anthropic_client.endpoint() or "unconfigured") if prov == "anthropic" else "gemini"}


def judge_generate(prompt: str | list[dict], *, provider: str | None = None, model: str | None = None,
                   system: str | None = None, max_tokens: int | None = None, return_usage: bool = False,
                   json_mode: bool = False, schema: Any = None, tier: Any = None, temperature: float | None = None,
                   on_text: Callable[[str], None] | None = None) -> Any:
    """Judge call on the configured (or given) provider.  Same calling convention as ``llm.generate``.

    For Claude: ``schema``/``json_mode`` are not sent (the judge prompts demand JSON and the callers parse it),
    ``temperature`` is not sent (Claude 5.5 rejects non-default sampling), ``tier`` is meaningless."""
    prov, name = judge_target(provider, model)
    if prov == "gemini":
        from research_analyst import llm                         # the facade, so test doubles of llm.generate apply
        kw: dict[str, Any] = {"model": name, "system": system, "max_tokens": max_tokens, "json_mode": json_mode,
                              "schema": schema, "temperature": temperature, "return_usage": True}
        if tier is not None:
            kw["tier"] = tier
        if on_text is not None:
            kw["on_text"] = on_text
        text, usage = llm.generate(prompt, **kw)
        return (text, usage) if return_usage else text
    keys = anthropic_client.credentials()
    if not keys:
        raise RuntimeError("JUDGE_PROVIDER=anthropic but no Claude credentials: set SNOWFLAKE_PAT + "
                           "SNOWFLAKE_ACCOUNT_URL (Snowflake Cortex) or ANTHROPIC_API_KEY")
    messages = client._build_messages(prompt, system)
    max_tok = max_tokens if max_tokens is not None else settings.llm_max_tokens
    est = client._estimate_tokens(sum(len(str(m.get("content", ""))) for m in messages), max_tok)
    text, usage = client._run(
        name, est,
        lambda secret: anthropic_client.generate(messages, model=name, max_tokens=max_tok, api_key=secret,
                                                 endpoint_id=keys[0][0], effort=settings.judge_effort.strip()),
        lambda r: r[1].get("total_tokens"), keys=keys)
    if on_text is not None:
        on_text(text)
    return (text, usage) if return_usage else text
