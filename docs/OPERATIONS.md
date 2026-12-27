# Operations: reliability, configuration, durable runs, hosting

## Reliability and safety

Each item below is covered by offline tests; where a live run exposed the problem it is in
[docs/STORY.md](STORY.md).

- A failing sub-question does not abort the run: it becomes a coverage warning and the report is marked partial.
  The run only fails if every branch fails.
- **Gemini models only.** They are served by the Gemini API, or by Snowflake Cortex `AI_COMPLETE` for the models
  listed in `SNOWFLAKE_MODELS`. When Snowflake credentials are set, a Gemini API call that still fails after its
  retries is retried on the same model through Snowflake (`SNOWFLAKE_FAILOVER`). One retry policy: jittered
  exponential backoff (1 s doubling up to 60 s) honouring `Retry-After`, a per-model circuit
  breaker that fails fast, request timeouts, and free-tier limits enforced in code per model (requests/minute and
  tokens/minute are waited for; the requests/day budget is counted, persisted and raises a clear error instead of
  burning retries). A fast model (`gemini-3.5-flash-lite`) serves most agents; the stronger `gemini-3.8-flash` (only 20
  requests/day on the free tier) is used only for the agents in `GEMINI_STRONG_AGENTS` (default: the Writer).
- **Two API keys, split inside the LLM wrapper only.** With `GEMINI_API_KEY_2` (a key from a different Google account, so its own free quota) every call goes to the key with the most headroom; a retry prefers the other key; each key has its own per-minute limiter, daily counter and circuit breaker. Limits are planned *below* the documented free tier (`GEMINI_LIMIT_HEADROOM`=0.9 on per-minute limits, 5% daily reserve) so the provider's limit is not reached. Nothing outside `llm/` knows there are two keys.
- **Native function calling for the ReAct search** (tools declared to the API, mode `ANY`: the model can only answer with
  a call to a declared tool, arguments checked against a JSON schema) and **schema-constrained structured outputs**
  (Pydantic `response_schema`) for the Planner, Reader, Synthesizer, Critic, query rewrite and grounding judge. The API
  guarantees the SHAPE; each agent still validates meaning, retries once with its own error, and a truncated answer
  is an error, never a score. The Writer's Markdown report is plain text by design.
- Untrusted web text is stripped of control characters, forged markers and delimiter tags and wrapped in data
  tags; the final Markdown cannot render images, raw HTML or non-http(s) links. Model-written text that the UI
  shows inside its own HTML (follow-up questions in the gallery and the done view) is HTML-escaped. Page fetching
  is an allow-list: every address a host resolves to, at every redirect hop, must be globally routable
  (`ipaddress.is_global`, which also excludes CGNAT, benchmarking and IPv4 addresses wrapped in IPv6, NAT64 included). arXiv XML
  is parsed with `defusedxml`.
- The approved plan is capped at `MAX_APPROVED_SUB_QUESTIONS` (default 6) and each sub-question is validated like a
  query (length, control characters). This is checked in the UI, in the job queue, and again in the pipeline's
  plan node before any branch starts, so one run cannot spend the quota on an arbitrarily long plan.
- Citation drift is measured on every report. The Writer retry on drift is off by default (`WRITER_DRIFT_RETRY`);
  when on, it fires only above `WRITER_DRIFT_RETRY_MIN_RATE`. A Reader fact whose wording shares fewer than 40% of
  its terms with its verified quote has its text replaced by the quote (`READER_MIN_CONTENT_OVERLAP`).
- A `TOKEN_BUDGET_PER_RUN` hard stop degrades gracefully (the Writer is exempt so a report is still produced).

## Durable runs (`EXECUTION_MODE=queue`)

By default (`inline`) a run lives inside the UI process and dies with it. In `queue` mode the UI only submits and
watches; separate worker processes do the work through Redis:

```bash
redis-server &                                                       # or any Redis 6.2+; set REDIS_URL
EXECUTION_MODE=queue uv run streamlit run app/main.py                # terminal 1
uv run python -m research_analyst.jobs.worker                        # terminal 2
```

| Piece | How |
|---|---|
| Job queue | Redis Stream + consumer group; every state change and its stream operation happen in one Lua script |
| Checkpoints | Own LangGraph saver on core Redis commands (no modules needed); passes LangGraph's conformance suite |
| Crash recovery | Heartbeats; a silent job is taken over with `XAUTOCLAIM` after `JOB_LEASE_SECONDS` and **resumes**: each sub-question is a subgraph (search → read → synthesize), and finished stages are not re-run |
| Fencing | A per-run lease token: a worker that lost it cannot update the run |
| Poison jobs | Failed and dead-lettered after `JOB_MAX_DELIVERIES` |
| Stop / deploys | Cancel flag seen by the heartbeat; `SIGTERM` hands the job back at once |
| Reload | The run id is in the URL (`?run=…`), so a reload or UI restart reattaches |

Checked live once, before branches were checkpointed per stage (2026-11-25, real Gemini and web search): a worker was `kill -9`ed with 2 of 4 sub-questions done;
a second one took over about 11 s later (10 s lease), re-ran only the 2 unfinished ones, and completed the report
(24 LLM calls in total). One run used about 340 KB of Redis memory.

Limits: delivery is **at-least-once** (an interrupted stage of a sub-question is paid for again); the lease does not fence
checkpoint writes; the LLM rate limiter is still per process, so **run one worker process** (a restarted worker does
not know what the dead one just spent and can hit 429s); records expire after `RUN_TTL_SECONDS` (7 days), which can
fill a small (30 MB) Redis after roughly 80 runs, and with `noeviction` new writes then fail, so lower the TTL there.
Monitor-page process counters stay with the worker.

**Streamlit Community Cloud:** main file `app/main.py`, Python 3.12. Add secrets (top-level or under a section):

```toml
GEMINI_API_KEY = "..."
LANGFUSE_PUBLIC_KEY = "..."                              # optional tracing
LANGFUSE_SECRET_KEY = "..."
LANGFUSE_BASE_URL = "https://us.cloud.langfuse.com"      # your Langfuse region
TOKEN_BUDGET_PER_RUN = "60000"
```

There is no Redis on Cloud (memory features do nothing; keep `EXECUTION_MODE=inline`, a worker cannot run there) and the filesystem is ephemeral (use Langfuse for
history). `requirements.txt` is generated from `uv.lock` (`uv export --no-dev --no-hashes --no-emit-project`).

Useful settings (see `src/research_analyst/config.py` and `.env.example`): `TOKEN_BUDGET_PER_RUN`,
`LLM_PRICE_PER_1M_TOKENS`, `GEMINI_FAST_MODEL`, `GEMINI_STRONG_MODEL`, `GEMINI_API_KEY_2`, `GEMINI_STRONG_AGENTS`, `GEMINI_RATE_LIMITS`, `GEMINI_LIMIT_HEADROOM`,
`GEMINI_THINKING_LEVEL`, `JUDGE_MODEL`, `QUERY_REWRITE`, `ARXIV_ENABLED`, `ARXIV_FULLTEXT`, `FETCH_PAGES`,
`READER_BATCH_SIZE`, `READER_TARGET_FACTS`, `DEBATE_MAX_ROUNDS`, `RUN_TIMEOUT_SECONDS`, `LOG_FORMAT`.

## Limitations in detail

- **Evidence is bounded by DuckDuckGo/arXiv and what `trafilatura`/`pypdf` can extract.** No paywalled or
  JS-rendered pages. Source quality is a hand-written domain/recency prior, not a trained model.
- **The grounding judge is an LLM reading the gathered passages, not the live web.** A "supported" verdict means the
  passages back the claim, not that the claim is true; the judge can be wrong and has **not yet been validated
  against human labels** (nor were the ReAct mode's effect on quality or cost measured). Facts are LLM-extracted. Search results vary between runs, so the same question can yield different
  conclusions.
- **Free-tier limits bite.** `gemini-3.8-flash` allows 5 requests/minute and 20/day,
  `gemini-3.5-flash-lite` 15/minute and 500/day (about 25 calls per run, so roughly 20 runs/day; more in ReAct mode). If a
  model stays overloaded (503/504, seen on `gemini-3.8-flash`), the retries run out and the call fails, unless
  Snowflake failover is configured. Set `GEMINI_STRONG_AGENTS=` (empty) to run everything on the fast model. arXiv rate-limits by IP (the client backs off).
- In the default `inline` mode: in-memory LangGraph checkpoints (paused plans are lost on restart) and in-process
  progress; [queue mode](#durable-runs-execution_modequeue) removes both. No authentication or multi-user isolation. "Cross-run memory" is keyword matching over past reports; it is
  shown to the human and does not influence generation.
- Prompt-injection defences are structural mitigations with offline tests; live-model robustness is only checked
  by the manual script `tests/manual/redteam_live.py`.
