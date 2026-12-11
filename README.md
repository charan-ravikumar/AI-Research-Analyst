# AI Research Analyst

Ask a question, get a **sourced report**: the app plans sub-questions (you can edit them), searches the web and
arXiv, reads the best passages, and writes a report in which every claim carries a numbered citation — with a
reference list built by code from the sources actually cited, and a panel that shows the exact passage behind
each claim.

It is a staged pipeline of LLM calls on LangGraph (parallel per sub-question, a human approval step, optional
review loop) — not an autonomous agent swarm. Read [Limitations](#limitations) before trusting any output.

**More:** [architecture and failure modes](docs/ARCHITECTURE.md) ·
[what broke when I ran it on free-tier APIs](docs/STORY.md)

## Try it

- **Sample reports tab** — five real, pre-generated reports with their cost and grounding stats and the
  claim-verification panel. Uses no API quota.
- **Research tab** — type a question or click an example. In the final benchmark ([Results](#results-before--after)), a
  report used about 27k tokens on average, and the P95 time was 66 s. Your settings and models may differ.
- **Locally** — see [Run it](#run-it).

## What it does

| Stage | What happens |
|---|---|
| Plan | An LLM splits the question into 4–5 sub-questions; you review and edit them |
| Search | Optional **ReAct mode** (`SEARCH_MODE=react`): the model chooses searches / page reads step by step (max `REACT_MAX_STEPS`) from what it has seen, then the same ranking runs. Default **fixed mode**, per sub-question, in parallel: two phrasings (verbatim + a rewritten keyword query), DuckDuckGo plus relevant **arXiv** papers, rank fusion, a source-quality prior and a per-domain preference, then page text for the top results (SSRF-guarded fetch, best passages by BM25) and **PDF full text** for the top arXiv papers |
| Read | Facts are extracted in batches of 3 sources and reading **stops early** when enough distinct facts exist or a further batch adds nothing new |
| Write | Sections cite facts inline; the Writer is told to use only the draft's facts. Citations are numbered **in code**, invented markers are removed, and `[n]` brackets are normalised (a real run once lost every citation to `【1】`) |
| Check | An **LLM judge** (a different model family) rates every cited claim supported / partial / unsupported against the passages it cites; **click any claim to see the verdict, the reason and the source passage**. Citation-marker counts are mechanical; word overlap is only the fallback if the judge is unavailable |
| Review (opt-in) | Critic ⇄ Reviser loop, off by default (see [Evaluation](#evaluation)) |

Around the pipeline: progress bar with live activity, **the report streaming onto the page as the writer produces it**, a **Monitor tab** (run history, success rate, p50/p95 time, tokens by agent, claim-verdict trend, today's free-tier quota per model, retry/error counters), **Stop** button, token/cost/time per run, coverage warnings
(problems the system detected) separate from **suggested follow-up research** (one click starts a new run),
Langfuse tracing with quality scores, **versioned prompts (Langfuse Prompt Management; the repo text is the fallback)**, a token budget, and a start-page check that a configured model still exists.

## Design decisions

**A staged pipeline, not an agent swarm.** The graph is fixed: plan → (search → read → synthesize, one branch per
sub-question, in parallel) → write → check. Each LLM call has one narrow job and a schema-checked output, so:

- the number of calls per run is bounded and known in advance (about 25 per run on the default settings), which
  matters on free-tier quotas and keeps cost predictable;
- the plan is a concrete list that a person can review and edit before any search runs, and the approved list is
  capped (`MAX_APPROVED_SUB_QUESTIONS`);
- every stage can be checkpointed and resumed (see [Durable runs](#durable-runs-execution_modequeue)), and replayed
  offline from recorded fixtures in tests and benchmarks;
- a failing branch is isolated and reported, not retried by another agent.

Where more autonomy could pay off it was added as an option and checked: the critic/reviser review loop added
citation markers but not faithfulness and used about 75% more tokens in a small comparison (3 queries, one run each,
so directional only; [RESULTS.md](src/research_analyst/evaluation/RESULTS.md)), so it is off by default. ReAct
search (`SEARCH_MODE=react`) exists, but its effect on quality has not been measured.

**BM25, not a vector database.** The evidence for a question is fetched live: a few dozen pages and papers per run,
of which only the best few passages per page are kept. There is no standing corpus to index, so a vector store
would add an embedding call per passage, an extra service and non-deterministic ranking, in exchange for matching
synonyms. BM25 runs in-process, costs nothing, gives the same ranking every time (so tests and benchmark replays
are exact), and matches the exact terms research questions hinge on: names, numbers, drug and gene identifiers.
The cost is missed paraphrases; each sub-question is searched with two phrasings (verbatim and an LLM-rewritten
keyword query) to reduce that.

**Citations are built in code.** The LLM never numbers sources or writes the reference list. The Reader must
return, with every fact, the passage it came from and a verbatim quote, and the fact is kept only if code finds the
quote in that passage. The draft's citation numbers are assigned in code from fact → source, markers pointing at
sources that were not cited are removed, and the reference list is generated from the sources actually cited.
This was a reaction to real failures: one run lost every citation because the model wrote `【1】`; models invent
markers such as `[7]` and write their own reference lists. The LLM still decides which claim carries which marker,
which is why the output is checked afterwards (citation drift, the grounding judge).

## Results (before / after)

The final benchmark ([RESULTS.md](src/research_analyst/evaluation/RESULTS.md), section "Final benchmark: before vs
after (identical evidence)") compares two versions of the pipeline:
- **before:** the pipeline on `main` before the quote-anchoring work (f113031);
- **after:** the current pipeline with its defaults (54baf10): quote-anchored facts with a fact-wording check,
  citation drift measured but the drift retry off, per-stage checkpointing.

Both sides ran the same 15 golden queries, 3 times each, with the same settings and models (`gemini-3.5-flash` for
the fast agents, `gemini-3.8-flash` for the writer, both through Snowflake Cortex; no review loop). They also used
**identical evidence**: both replayed one shared set of plans and rewritten search queries, so they ran the same
searches and read the same pages from recorded fixtures. One judge (`claude-haiku-5-5`) scored every report, checking
each cited claim against the text of its cited sources. Ranges are 95% bootstrap CIs; Δ is paired by query.

| metric | before [95% CI] | after [95% CI] | Δ (after − before) [95% CI] | |
|---|---|---|---|---|
| Unsupported claim rate ↓ | 2.7% [0.7%, 5.1%] | 2.7% [0.7%, 5.3%] | +0.0 pp [-2.7 pp, +2.9 pp] | no change |
| Quote-verified fact rate ↑ | n/a | 99.0% [97.8%, 100.0%] | n/a | – |
| Mis-attributed citation rate ↓ | 3.2% [2.2%, 4.3%] | 2.8% [1.8%, 3.9%] | -0.4 pp [-1.6 pp, +0.8 pp] | better (within noise) |
| Citation coverage ↑ | 98.4% [96.9%, 99.6%] | 98.5% [97.1%, 99.6%] | +0.1 pp [-1.7 pp, +1.9 pp] | better (within noise) |
| Rubric completeness ↑ | 60.0% [52.2%, 67.0%] | 54.7% [47.3%, 61.7%] | -5.3 pp [-11.2 pp, +0.4 pp] | **worse** (within noise) |
| Cost per report ↓ | $0.0638 [$0.0610, $0.0660] | $0.0725 [$0.0690, $0.0760] | +0.0087 $ [+0.0055 $, +0.0115 $] | **worse** (CI excludes 0) |
| P95 latency ↓ | 60s [35s, 150s] | 66s [38s, 170s] | +7s [-107s, +133s] | **worse** (within noise) |

- **Worse, CI excludes 0:** cost per report, +14%. The Writer runs once, as before; the extra tokens are the
  Reader's passage ids and verbatim quotes (16.1k versus 12.3k Reader tokens per report).
- **Worse, within noise:** rubric completeness (−5.3 pp) and P95 latency.
- **No demonstrated improvement:** unsupported claims, mis-attributed citations and citation coverage moved by
  less than their CIs. The quote-anchored pipeline has not been shown to make reports more faithful on this set.

How the numbers got here (all in RESULTS.md):
- **The earlier completeness drop was real.** On identical evidence, the previous version of the branch was 7.2 pp
  below `main` (CI excludes 0), so the drop was not caused by the two sides searching differently.
- **The Reader fix recovered part of it.** Letting the Reader take several facts from one passage (up to 4 per
  source) raised facts per report from 19.1 to 20.8 (`main`: 24.8); the gap to `main` is now within noise but not
  closed.
- **The drift retry is off by default.** It halved drift, but cost +$0.0090 per report and −3.6 pp citation
  coverage (both CIs exclude 0). A Haiku check of flagged sentences against their sources found that 26% of flags
  were on sentences the source supports (false alarms), against 48% of unflagged sentences; only 12.5% of flags were
  clearly unsupported. Turning the retry off recovered the coverage and most of the cost.

## What is measured and what is not

**Measured** (definitions in [`final_benchmark.py`](src/research_analyst/evaluation/final_benchmark.py)):
- **Unsupported claim rate:** the share of judged cited claims, up to 10 per report, that the judge rates
  unsupported by the stored text of their cited sources (not by the Reader's extracted facts, which would make the
  check circular).
- **Quote-verified fact rate:** the share of Reader facts whose verbatim quote is found in the passage the fact
  names.
- **Mis-attributed citation rate:** the share of (claim, cited source) pairs where the cited source barely matches
  the claim's terms but another cited source matches them strongly. This is a lexical BM25 heuristic, not a judge.
- **Citation coverage:** the share of claim-section sentences that carry a citation marker.
- **Rubric completeness:** the share of each question's 4–6 must-cover points that the judge finds in the report.
- **Cost:** list prices applied to the token counts.
- **P95 latency:** the 95th percentile of wall time per report.

**Not measured:**
- **Truth.** The judge checks claims against the passages the pipeline stored for each cited source (a few hundred
  characters each), not the full pages or the live web. Neither the judge nor the rubric has been calibrated against
  human labels.
- **Quote-verified rate before the change.** The old Reader produced no quotes, so there is no before value.
- **Latency in isolation.** Both sides ran at the same time against Snowflake, so they shared its load.
- **The app's default setup:** `gemini-3.5-flash-lite` on the Gemini API, the grounding judge on, and ReAct mode.
  The benchmark ran none of these.

## Historical: cost and speed on the earlier Groq setup

**Historical, not comparable with the results above.** These are five sample reports, one run each, from the
earlier Groq setup: free-tier `openai/gpt-oss-20b` for reading and `-120b` for everything else, with the default
settings of the time. They predate the move to Gemini.

| Report | Time | Tokens | LLM calls | Sources cited | Claims cited (final report) | Coverage warnings |
|---|---|---|---|---|---|---|
| LLMs in healthcare | 2:35 | 24,312 | 22 | 20 (7 arXiv) | 40/44 (91%) | 0 |
| Solid-state batteries and EVs | 1:28 | 20,769 | 21 | 12 (2 arXiv) | 27/30 (90%) | 0 |
| CRISPR gene therapies | 2:11 | 20,968 | 22 | 12 (0 arXiv) | 23/28 (82%) | 0 |
| Remote work and productivity | 2:22 | 21,547 | 21 | 13 (0 arXiv) | 29/32 (91%) | 0 |
| Quantum error correction | 2:16 | 24,226 | 22 | 17 (8 arXiv) | 36/41 (88%) | 0 |
| **Median / mean** | **2:16** (median) | **21,547** (median) | **22** (median) | | **88%** (mean) | |

On those free tiers the cost was $0. Most of the time went to search and to the free tier's limit of 8,000 tokens
per minute, not to compute. Set `LLM_PRICE_PER_1M_TOKENS` to see a paid-rate estimate in the UI.
"Claims cited" counts sentences in the Executive Summary, Key Findings and Detailed Analysis that carry a citation
marker in the **final report** (the disclosure sections are legitimately uncited). It measures coverage of
citations, **not** that the claims are true.

## Reliability and safety

Each item below is covered by offline tests; where a live run exposed the problem it is in
[docs/STORY.md](docs/STORY.md).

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
  (`ipaddress.is_global`, which also excludes CGNAT, benchmarking and IPv4 addresses wrapped in IPv6). arXiv XML
  is parsed with `defusedxml`.
- The approved plan is capped at `MAX_APPROVED_SUB_QUESTIONS` (default 6) and each sub-question is validated like a
  query (length, control characters). This is checked in the UI, in the job queue, and again in the pipeline's
  plan node before any branch starts, so one run cannot spend the quota on an arbitrarily long plan.
- Citation drift is measured on every report. The Writer retry on drift is off by default (`WRITER_DRIFT_RETRY`);
  when on, it fires only above `WRITER_DRIFT_RETRY_MIN_RATE`. A Reader fact whose wording shares fewer than 40% of
  its terms with its verified quote has its text replaced by the quote (`READER_MIN_CONTENT_OVERLAP`).
- A `TOKEN_BUDGET_PER_RUN` hard stop degrades gracefully (the Writer is exempt so a report is still produced).

## Evaluation

The before/after table above comes from `python -m research_analyst.evaluation.final_benchmark`, with the before
side produced by `scripts/final_benchmark_before.py`; both share planner and query-rewrite answers through
`evaluation/frozen_calls.py`. The drift false-alarm study is `python -m
research_analyst.evaluation.drift_false_alarms`. Other measurements are in
[RESULTS.md](src/research_analyst/evaluation/RESULTS.md): judge stress test, citation drift, cost and latency, and
retry cooldown.

`uv run python -m research_analyst.evaluation.run_eval --queries 3 --configs no_debate,debate` records web search
results, fetched pages, arXiv results and arXiv paper text as fixtures, and caches LLM calls, so both configurations
see identical evidence (`--replay-only` refuses to record anything new). Each config is applied per run, without
touching the global settings. `--repeats 3` runs each config three times per query and reports the mean with a
bootstrap 95% CI. The golden set has 15 public questions; completeness is the fraction of each question's 4–6
must-cover points that the full report covers. Token counts and cost include Gemini thinking tokens. Raw results:
`src/research_analyst/evaluation/results/`. By default the judge is the generator's fast Gemini model, so
self-preference bias is possible. `JUDGE_PROVIDER=anthropic` uses Claude (`JUDGE_MODEL`) instead, which is what
the final benchmark used.

**Historical (Groq era).** The table below was produced on the earlier Groq setup: generator Groq `gpt-oss`, judge
`qwen/qwen3.8-27b`. The judge scored up to 10 cited claims per report against the facts extracted from their cited
sources.

| 3 queries, 1 run each | no review loop | review loop (2 rounds) |
|---|---|---|
| claim sentences that carry a citation (draft) | 79% | 91% |
| judge faithfulness (supported = 1, partial = ½) | 0.75 | 0.78 |
| judge completeness (1–5) | 4.3 | 3.7 |
| tokens per run | 15.4k | 26.9k |
| loop ended at the round cap | – | 3 of 3 |

The review loop mostly adds citation markers; faithfulness is flat, completeness drops, and it costs ~75% more
tokens, so it is **off by default** (a checkbox on the start page, or `DEBATE_MAX_ROUNDS=2`). With n=3 none of this
is statistically meaningful, and the judge only sees extracted facts — it measures "supported by the gathered
evidence", not truth.

**Historical notes.** The review-loop numbers above predate query rewriting, source ranking, arXiv full text,
early-stop reading and the Writer prompt change, so the end-to-end effect of those features on answer quality is
unmeasured. One thing I did observe: the first five sample reports had only **66%** of claim-section sentences
cited in the final text (the draft was ~81%) because the Writer was told to "expand … exhaustive, elaborate" and
padded the analysis with unsourced sentences. After telling it to use only the draft's facts and keep `[n]`
markers, the same five questions came out at **88%** (table above). That before/after is real but uncontrolled —
search results differ between runs, so it is evidence of a direction, not a measured effect size. Queries 4–5 of
the golden set are defined but unrun (provider daily quotas). Scraped page text is not committed (re-fetched on
first run).

## Limitations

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

## Repository layout

```text
src/research_analyst/
  agents/  pipeline/  jobs/  llm/  retrieval/  grounding/  safety/  observability/  memory/  models/  evaluation/  ui/
app/main.py     Streamlit entry point (thin shim)
scripts/        run_demo.py, generate_gallery.py, sync_prompts.py, final_benchmark_before.py
tests/          unit/  integration/  ui/  (offline)  and  manual/  (live)
docs/           ARCHITECTURE.md, STORY.md
```

## Run it

Requirements: Python 3.12, [uv](https://github.com/astral-sh/uv), a Gemini API key.
Redis is optional (required for `EXECUTION_MODE=queue`).

```bash
uv sync
cp .env.example .env            # fill in GEMINI_API_KEY (and optionally LANGFUSE_*)

uv run streamlit run app/main.py            # the app
uv run python scripts/run_demo.py           # one run on the command line
uv run python scripts/generate_gallery.py   # regenerate the sample reports (LIVE: ~21k tokens each)
```

Quality gates (all offline — no keys, no network; job-system tests also use a real Redis if `redis-server` is installed): `uv run pytest` (≥ 80% coverage enforced),
`uv run ruff check .`, `uv run mypy`. CI runs these plus a Docker build.

```bash
docker compose up --build       # app on 127.0.0.1:8501 + worker + Redis; the UI has no authentication
```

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
