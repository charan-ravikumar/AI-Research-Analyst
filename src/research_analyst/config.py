from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Literal, cast

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """
    Single source of truth for every configurable value in the project.
    Loaded from .env (or real environment variables).
    Nothing else in the codebase should call os.getenv().

    Vector-store / Chroma / embeddings are intentionally absent — this project
    does NOT do retrieval-via-embeddings.  Memory is Redis-only.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ── LLM — Gemini only (no fallback provider) ──────────────────────────────
    # Everything goes through the Gemini API.  A failing call is retried (429/5xx) and then raises; there is no
    # second provider to hide an outage.  Keys default to "" so the package imports without credentials.
    gemini_api_key: str = ""
    # Optional second key from a DIFFERENT Google account/project: it has its own free-tier quota, so the LLM wrapper spreads
    # calls over both keys (llm/client.py).  Nothing outside llm/ knows there are two keys.
    gemini_api_key_2: str = ""
    # Two models: a cheap high-volume one for most agents, a stronger one only where reasoning quality matters.
    gemini_fast_model: str = "gemini-3.5-flash-lite"     # 15 RPM, 250K TPM, 500 RPD on the free tier
    gemini_strong_model: str = "gemini-3.8-flash"        # 5 RPM, 250K TPM, 20 RPD on the free tier
    # Comma-separated agent names that use the STRONG model.  Every other agent uses the fast model.  The strong model
    # has only 20 requests/day, so the default is the Writer alone (1-2 calls per run).
    gemini_strong_agents: str = "writer"
    # ── LLM judges (grounding judge + evaluation judge) — the ONLY calls that may leave Gemini ──────────────────────
    # JUDGE_PROVIDER: "gemini" (default) or "anthropic" (Claude).  All generation stays on Gemini either way.
    judge_provider: Literal["gemini", "anthropic"] = "gemini"
    # JUDGE_MODEL: the Claude model when JUDGE_PROVIDER=anthropic.  With JUDGE_PROVIDER=gemini a Gemini (or other
    # non-Claude) name here is used as the judge; a Claude name (like the default) is ignored and the fast model judges.
    judge_model: str = "claude-haiku-5-5"
    # Claude credentials.  Snowflake Cortex (SNOWFLAKE_PAT + SNOWFLAKE_ACCOUNT_URL) is used when both are set: it serves
    # the Anthropic Messages API, so the same anthropic SDK client talks to it.  Otherwise ANTHROPIC_API_KEY (direct API).
    anthropic_api_key: str = ""
    snowflake_pat: str = ""
    snowflake_account_url: str = ""          # e.g. https://<account-identifier>.snowflakecomputing.com
    # How Claude is reached on Snowflake:
    #   "sql"      (default) the SQL API (/api/v2/statements) running AI_COMPLETE(...) — works on accounts where the
    #              Cortex Messages endpoint is blocked (403 code 003001).  Needs a warehouse (the user's default, or below).
    #   "messages" the Cortex Messages API via the anthropic SDK (Anthropic-compatible; supports JUDGE_EFFORT).
    snowflake_claude_route: Literal["sql", "messages"] = "sql"
    snowflake_warehouse: str = ""            # SQL route: warehouse for the statement; empty = the user's default
    snowflake_role: str = ""                 # SQL route: role for the statement; empty = the user's default
    # Gemini models to serve through Snowflake Cortex AI_COMPLETE (same model, the PAT above) instead of the Gemini API,
    # e.g. "gemini-3.8-flash".  Comma-separated; empty = every Gemini call goes to the Gemini API.
    snowflake_models: str = ""
    # When a Gemini API call fails (retries exhausted, circuit open, daily quota spent), retry the SAME model once through
    # Snowflake Cortex.  A model the Snowflake role may not use (422) is remembered and not tried again.
    snowflake_failover: bool = True
    # Claude judge effort ("low" | "medium" | "high" | "xhigh" | "max"); empty = the model's default.  Thinking is always
    # on for Claude 5.5 models and counts against max_tokens, so the client never asks for fewer than claude_min_max_tokens.
    judge_effort: str = ""
    claude_min_max_tokens: int = 8000
    anthropic_timeout_seconds: float = 120.0
    # Free-tier limits per model, JSON: {"model": {"rpm": n, "tpm": n, "rpd": n}}.  Calls wait for RPM/TPM room and
    # fail fast with a clear error once RPD is spent (instead of burning retries on 429s).  {} disables limiting.
    # Applied PER KEY (each account has its own quota).
    gemini_rate_limits: str = (
        '{"gemini-3.8-flash": {"rpm": 5, "tpm": 250000, "rpd": 20}, '
        '"gemini-3.5-flash-lite": {"rpm": 15, "tpm": 250000, "rpd": 500}}'
    )
    # Where the per-day request counter is kept (resets at midnight Pacific, like Google's quota).
    llm_quota_file: str = "logs/llm_quota.json"
    # Plan to stay UNDER the limits, not at them: per-minute limits are enforced at this fraction (clock skew, bursts that the
    # provider counts differently) and the per-day budget keeps a small reserve.  1.0 = use the full documented limit.
    gemini_limit_headroom: float = 0.9
    gemini_daily_reserve: float = 0.05
    # Gemini 3 models take a thinking LEVEL (thinking_budget=0 is rejected): "", "minimal", "low", "medium", "high".
    # Empty = the model default.  Thinking tokens count against max_tokens, so lower it if answers get truncated.
    gemini_thinking_level: str = ""
    # Per-agent overrides, "agent=value" pairs separated by commas, e.g.
    #   AGENT_MODELS="planner=gemini-3.1-flash-lite,reader=gemini-3.1-flash-lite"
    #   AGENT_THINKING_LEVELS="planner=minimal,reader=minimal,query_rewrite=minimal"
    # Agents: planner, query_rewrite (the searcher's rewrite call), searcher (ReAct search), reader, synthesizer,
    # critic, writer.  A model here replaces the agent's tier model; a thinking level replaces
    # GEMINI_THINKING_LEVEL for that agent's calls only.  The judges are configured by JUDGE_* instead.
    agent_models: str = ""
    agent_thinking_levels: str = ""

    # ── LLM — generation defaults ─────────────────────────────────────────────
    llm_temperature: float = 0.2
    llm_max_tokens: int = 2048

    # ── LLM — retry / backoff ─────────────────────────────────────────────────
    # Attempts per call (the first try included).  8 = Google's backoff schedule below reaching ~2 minutes of total wait,
    # the longest 503 "high demand" spell measured in our runs (evaluation/RESULTS.md, retry-cooldown).
    llm_max_retries: int = 8
    llm_backoff_base: float = 2.0
    # One retry policy lives in llm/client.py (SDK-level retries are disabled so
    # attempts do not multiply).  Delays use jitter and honour Retry-After.
    llm_timeout_seconds: float = 45.0          # per HTTP request, both providers
    llm_retry_after_cap_seconds: float = 20.0  # never sleep longer than this on Retry-After
    # Exponential backoff as the Gemini troubleshooting guide recommends (ai.google.dev/gemini-api/docs/troubleshooting
    # #retry-strategy): ~1 s before the first retry, doubling (2, 4, 8 s ...), each wait capped at 60 s, plus jitter.
    # With 8 attempts the waits are 1+2+4+8+16+32+60 = 123 s.
    llm_backoff_initial_seconds: float = 1.0
    llm_backoff_max_seconds: float = 60.0
    # Circuit breaker: after N consecutive exhausted calls a provider is skipped
    # for the cooldown instead of making every call pay the full retry cost.
    llm_breaker_threshold: int = 3
    llm_breaker_cooldown_seconds: float = 60.0
    # ── Per-run accounting ─────────────────────────────────────────────────────
    # Hard stop for LLM spend per research run (prompt+completion tokens, summed over
    # all calls).  0 disables.  When hit: branches fail (isolated), the debate stops
    # early (disclosed in the report); the Writer is exempt so a report is still produced.
    token_budget_per_run: int = 0
    # Optional price table for cost estimates, JSON: {"model-name": [usd_per_1M_input, usd_per_1M_output]}.
    # Empty = no cost estimate (the free tiers cost $0; tokens are still counted).
    llm_price_per_1m_tokens: str = ""
    # ── Input safety ───────────────────────────────────────────────────────────
    max_query_chars: int = 500
    # Most sub-questions a person may approve for one run (each one is a full search -> read -> synthesize branch, so
    # an unbounded list would let one run use up the whole quota).  Every approved sub-question is also checked with
    # validate_query (length, control characters), in the UI and again in the pipeline before any branch starts.
    max_approved_sub_questions: int = 6
    # Maximum Critic-Synthesizer debate rounds before forced resolution.
    # Capped at 3 to bound LLM cost.  Same hard-boundary pattern as the
    # searcher zero-results retry cap.
    # Default 0 = review loop OFF.  Measured on the golden set (eval/RESULTS.md): the loop adds
    # citation markers but not faithfulness, lowers completeness and costs ~75% more tokens, so it
    # is opt-in (per run via the UI checkbox -> state["review_rounds"], or DEBATE_MAX_ROUNDS=2).
    # Note the last round only critiques (to disclose issues): 2 rounds = 1 revision.
    debate_max_rounds: int = 0
    # Wall-clock deadline for one research run (seconds); enforced by the UI/demo.
    run_timeout_seconds: int = 900

    # ── Redis (only memory layer) ─────────────────────────────────────────────
    redis_url: str = "redis://localhost:6379/0"
    cache_ttl_seconds: int = 3600

    # ── Execution ──────────────────────────────────────────────────────────────
    # "inline": research runs inside the UI process (no Redis needed; state is lost on restart).
    # "queue":  the UI submits jobs to Redis and `python -m research_analyst.jobs.worker` runs them; runs survive
    #           restarts and resume from their checkpoint.  Needs Redis 6.2+ (core commands only).
    execution_mode: Literal["inline", "queue"] = "inline"
    queue_namespace: str = "ra"                  # key prefix, so several environments can share one Redis
    run_ttl_seconds: int = 7 * 24 * 3600         # run records and checkpoints expire after this long untouched
    worker_concurrency: int = 2                  # stages one worker process runs at once
    job_lease_seconds: float = 30.0              # a job silent for this long is taken over by another worker
    job_heartbeat_seconds: float = 0.7           # lease renewal + progress publishing interval
    job_max_deliveries: int = 3                  # then the run is failed and dead-lettered

    # ── Web search / scraping ─────────────────────────────────────────────────
    search_max_results: int = 10
    # ── Reader ────────────────────────────────────────────────────────────
    # Max number of concurrent LLM calls issued by the Reader when extracting
    # facts from multiple search results in parallel. Keeps the RPM limit in check.
    reader_max_concurrent_llm_calls: int = 3
    # Max sources sent to the (batched) Reader per sub-question and the evidence
    # text budget per source, to stay inside free-tier TPM limits.
    reader_max_sources: int = 9          # hard cap on sources read per sub-question
    reader_batch_size: int = 3           # sources per LLM call; reading stops early (see agents/reader.py)
    reader_target_facts: int = 6         # stop once this many distinct facts are collected
    reader_min_new_facts: int = 2        # stop when a later batch adds fewer new facts than this
    evidence_chars_per_source: int = 1200
    # A verified quote proves where a fact came from, not that the Reader's paraphrase ("content") says the same thing.
    # When fewer than this share of the content's terms appear in its quote, the content is replaced by the quote
    # itself (verbatim source text), so a fact never carries a paraphrase its quote does not back.  0 disables.
    reader_min_content_overlap: float = 0.4
    evidence_block_max_chars: int = 6000   # evidence list shown to the Critic/reviser
    # ── Page fetching (evidence beyond search-result snippets) ─────────────────
    fetch_pages: bool = True
    fetch_top_n: int = 4                 # pages fetched per sub-question
    fetch_max_concurrency: int = 4
    fetch_timeout_seconds: float = 8.0
    fetch_max_bytes: int = 1_500_000
    fetch_passages_per_source: int = 3   # BM25 top-k passages kept per page
    # ── Evidence quality ───────────────────────────────────────────────────────
    # "llm": one tiny FAST-model call per sub-question writes a keyword-style second search query;
    # "rules": free keyword extraction; "off": the sub-question is the only query.
    query_rewrite: str = "llm"
    search_queries_per_subq: int = 2         # verbatim sub-question + up to N-1 rewritten queries
    source_quality_weight: float = 0.5       # blend of heuristic domain quality into the ranking
    max_results_per_domain: int = 2          # diversity: cap per registered domain among kept results
    arxiv_enabled: bool = True               # add arXiv abstracts when clearly relevant to the sub-question
    arxiv_max_results: int = 3
    arxiv_min_overlap: int = 3               # shared key terms (sub-question vs title+abstract) required
    arxiv_min_interval_seconds: float = 3.0  # arXiv API etiquette: >= 3s between requests
    # Full text: download the PDF of the top-N relevant arXiv papers, extract text (pypdf) and keep the BM25
    # best passages for the sub-question — instead of the abstract alone.
    arxiv_fulltext: bool = True
    arxiv_fulltext_top_n: int = 2
    arxiv_pdf_max_bytes: int = 8_000_000
    arxiv_pdf_max_pages: int = 15
    # ── Search strategy ────────────────────────────────────────────────────────
    # "fixed": the same recipe for every sub-question (two phrasings + arXiv).
    # "react": a Reason+Act loop (agents/react_search.py) chooses searches / page reads from what it has seen,
    #          then the SAME ranking + fetching stage runs.  Costs ~1 small LLM call per step.
    search_mode: str = "fixed"
    react_max_steps: int = 4
    # ── Citation drift retry (Writer) ─────────────────────────────────────────
    # Citation drift (grounding/drift.py) is always measured on the final report.  It can also make the Writer try
    # again, which the ablation in evaluation/RESULTS.md priced: it fired on 42 of 45 reports, halved drift and cost
    # about 13% more per report while lowering citation coverage.  So it is off by default.  When on, it fires only if
    # the share of cited sentences flagged as drifted is ABOVE ``writer_drift_retry_min_rate`` (0 = any drift).
    writer_drift_retry: bool = False
    writer_drift_retry_min_rate: float = 0.25
    # ── Grounding judge (LLM) ──────────────────────────────────────────────────
    # After the report is written, an LLM checks EVERY cited claim against the passages of the facts it rests on
    # (supported / partial / unsupported); no claim cap.  Replaces the lexical label in the verify panel; the lexical score
    # is kept only to pick WHICH passage to show.  Falls back to lexical, disclosed, if the judge cannot run.
    grounding_judge: bool = True
    grounding_judge_batch_size: int = 6
    # ── Research planner ──────────────────────────────────────────────────────
    # Number of sub-questions the Planner must produce.  Each sub-question costs
    # ~reader results + 1 synthesis call, so on the free tier (15 RPM / 500 RPD for the fast model) raise these
    # with care: every sub-question multiplies the number of LLM calls per run.
    planner_min_sub_questions: int = 4
    planner_max_sub_questions: int = 5

    # ── Observability ─────────────────────────────────────────────────────────
    log_level: str = "INFO"
    log_file: str = "logs/agent_traces.jsonl"
    # One JSON line per finished research run (status, time, tokens, quality) — feeds the Monitor page.
    runs_file: str = "logs/runs.jsonl"
    # "json": one JSON object per line on stderr (for log shippers / Streamlit Cloud logs); "text": readable.
    log_format: str = "text"
    # Langfuse tracing (optional): enabled only when BOTH keys are set.
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_host: str = "https://cloud.langfuse.com"
    # Langfuse's own docs/site use LANGFUSE_BASE_URL (region-specific: cloud / us.cloud / jp.cloud ...).
    # It takes precedence over LANGFUSE_HOST when set.
    langfuse_base_url: str = ""

    @property
    def gemini_keys(self) -> list[tuple[str, str]]:
        """[(key id, secret)] for every configured key.  The id ("k1", "k2") is what appears in logs and counters — never the secret."""
        return [(f"k{i}", k.strip()) for i, k in enumerate((self.gemini_api_key, self.gemini_api_key_2), 1) if k and k.strip()]

    @property
    def strong_agents(self) -> frozenset[str]:
        """Names of the agents that use the STRONG (reasoning) model; everyone else uses the fast model."""
        return frozenset(a.strip() for a in self.gemini_strong_agents.split(",") if a.strip())

    @property
    def snowflake_model_set(self) -> frozenset[str]:
        """Models served through Snowflake Cortex (SNOWFLAKE_MODELS); only when the Snowflake credentials are set."""
        if not (self.snowflake_pat.strip() and self.snowflake_account_url.strip()):
            return frozenset()
        return frozenset(m.strip() for m in self.snowflake_models.split(",") if m.strip())

    @property
    def snowflake_ready(self) -> bool:
        return bool(self.snowflake_pat.strip() and self.snowflake_account_url.strip())

    def agent_model(self, agent: str) -> str | None:
        """The model AGENT_MODELS sets for ``agent``, or None (use the tier's model)."""
        return _pairs(self.agent_models).get(agent)

    def agent_thinking(self, agent: str) -> str | None:
        """The thinking level AGENT_THINKING_LEVELS sets for ``agent``, or None (use GEMINI_THINKING_LEVEL)."""
        return _pairs(self.agent_thinking_levels).get(agent)

    @property
    def langfuse_url(self) -> str:
        return (self.langfuse_base_url or self.langfuse_host).rstrip("/")
    # Send prompts/completions to Langfuse (truncated).  Disable to send metadata + usage only.
    # Prompt management: take SYSTEM prompts from Langfuse (label below) instead of the in-repo text.  Active only when
    # tracing is enabled; any problem falls back to the in-repo prompt.  Push prompts with scripts/sync_prompts.py.
    langfuse_prompts: bool = True
    langfuse_prompt_label: str = "production"      # e.g. "staging" to evaluate a new version without touching production
    langfuse_prompt_cache_seconds: int = 300
    langfuse_capture_io: bool = True
    langfuse_max_io_chars: int = 4000

    # ── General ───────────────────────────────────────────────────────────────
    environment: str = "development"


# ── the process-wide settings, with context-scoped overrides ──────────────────
#
# Every module does ``from research_analyst.config import settings`` and reads attributes at call time.  ``settings`` is a
# thin proxy: reads and writes go to the Settings object active in the CURRENT context — the process-wide one, or a copy
# installed by ``override_settings``.  An override is visible to everything that runs inside it (awaited coroutines, tasks
# it creates and ``asyncio.to_thread`` calls copy the context), and invisible to everything else, so two pipelines with
# different configurations can run side by side without touching the global object.

_base = Settings()
_active: ContextVar[Settings | None] = ContextVar("research_analyst_settings", default=None)


def current_settings() -> Settings:
    """The real Settings object in effect here (the override copy inside ``override_settings``)."""
    return _active.get() or _base


class _SettingsProxy:
    __slots__ = ()

    def __getattr__(self, name: str) -> Any:
        return getattr(current_settings(), name)

    def __setattr__(self, name: str, value: Any) -> None:
        setattr(current_settings(), name, value)

    def __delattr__(self, name: str) -> None:
        delattr(current_settings(), name)

    def __repr__(self) -> str:
        return f"<settings proxy -> {current_settings()!r}>"


settings: Settings = cast(Settings, _SettingsProxy())


def _pairs(raw: str) -> dict[str, str]:
    """"a=x, b=y" -> {"a": "x", "b": "y"}; entries without "=" or with an empty side are ignored."""
    out: dict[str, str] = {}
    for item in raw.split(","):
        key, sep, value = item.partition("=")
        if sep and key.strip() and value.strip():
            out[key.strip().lower()] = value.strip()
    return out


@contextmanager
def override_settings(**overrides: Any) -> Iterator[Settings]:
    """Run a block with some settings replaced, for this context only; the process-wide settings are never mutated.

    Overrides stack (an override inside an override starts from the outer copy).  Unknown names raise, so a typo
    cannot silently leave the default in place.  Values are validated against the field types."""
    unknown = sorted(set(overrides) - set(Settings.model_fields))
    if unknown:
        raise ValueError(f"unknown setting(s): {', '.join(unknown)}")
    parent = current_settings()
    scoped = Settings.model_validate({**parent.model_dump(), **overrides})
    token = _active.set(scoped)
    try:
        yield scoped
    finally:
        _active.reset(token)


