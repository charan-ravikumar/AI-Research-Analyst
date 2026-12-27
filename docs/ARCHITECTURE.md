# Architecture

A LangGraph pipeline that turns a question into a cited report. Source lives in `src/research_analyst/`;
`app/main.py` is only the Streamlit entry point.

## Layout

```text
src/research_analyst/
  config.py               one Settings object (env / .env / Streamlit secrets)
  agents/                 planner, searcher, reader, synthesizer, critic, writer  (+ base.py, prompts/)
  pipeline/
    graph.py              assembles the StateGraph
    registry.py           the agent instances
    nodes/                plan (human approval), branch (per-sub-question subgraph), supervisor, debate (opt-in),
                          grounding (claim judge), memory
  llm/                    client.py (tier->model, RPM/TPM/RPD limits, retry, breaker), gemini_client (structured output
                          + function calling), cortex_client (Gemini models via Snowflake AI_COMPLETE, opt-in),
                          anthropic_client + judge (Claude judge, opt-in), tools, schemas, json_parse, preflight
  jobs/                   queue mode: Redis Stream jobs, Redis LangGraph checkpointer, worker, crash recovery
  retrieval/              web_search, fetch (SSRF-guarded), passages (BM25), arxiv (+PDF), sources (quality prior), query
  grounding/              citations (markers, numbering, stats), quotes (verbatim-quote check), drift, gaps, verify
                          (click-to-verify), judge
  safety/                 sanitize (prompt-injection hygiene, report Markdown, query validation)
  observability/          logger (JSONL/JSON), tracing (Langfuse), progress (progress bar), usage (tokens/cost/budget)
  memory/                 Redis report index (cross-run, best-effort)
  models/                 Pydantic models + the LangGraph state
  evaluation/             golden queries, record/replay harness, judge, results
  ui/                     Streamlit views (idle, planning, approval, researching, done, error, cancelled) + gallery
app/main.py               Streamlit entry shim (sys.path, secrets -> env, then ui.app.main)
scripts/                  run_demo.py, generate_gallery.py, sync_prompts.py, final_benchmark_before.py
tests/                    unit/ integration/ ui/ (offline) and manual/ (live)
```

## One run

```mermaid
flowchart TD
    START([question]) --> planner[Planner<br/>4–5 sub-questions]
    planner --> approval{{plan_approval<br/>human edits, interrupt / resume}}
    approval -->|"fan_out: one Send per sub-question"| branch

    subgraph branch ["process_sub_question: one subgraph per sub-question, in parallel, failure-isolated"]
        direction TB
        search[search<br/>query rewrite, DuckDuckGo + arXiv,<br/>rank fusion, page / PDF text]
        read[read<br/>Reader: facts with verbatim quotes,<br/>batches of 3, early stop]
        synth[synthesize<br/>section with fact citations]
        search --> read --> synth
        search -. error .-> failed[branch_failed<br/>coverage gap]
        read -. error .-> failed
        synth -. error .-> failed
    end

    branch --> supervisor[supervisor<br/>fails only if every branch failed]
    supervisor --> debate[debate<br/>Critic ⇄ Reviser, opt-in]
    debate --> writer[Writer<br/>citations numbered in code,<br/>References built from cited sources]
    writer --> judge[grounding_judge<br/>LLM verdict per cited claim, failure-isolated]
    judge --> memory[memory_store<br/>Redis, best effort]
    memory --> END([report])
```

Every node, including each of the three branch stages, is a LangGraph checkpoint: in queue mode a crashed worker's
run resumes at the last finished stage of each branch (`jobs/`, `pipeline/nodes/branch.py`).

```text
START -> planner -> plan_approval (human edits sub-questions; interrupt/resume; the approved list is capped at
                   MAX_APPROVED_SUB_QUESTIONS and each one validated, whoever resumes the graph)
      -> fan_out: one Send per sub-question, in parallel
            process_sub_question (failure-isolated subgraph: search -> read -> synthesize, each stage checkpointed)
              Searcher : rewrite query -> DuckDuckGo x2 (+ arXiv) -> RRF fuse -> quality prior + domain
                         preference -> fetch top pages (BM25 passages) -> arXiv PDFs for top papers
              Reader   : batches of 3 sources, up to 4 facts per source (several may quote one passage), each with a
                         verbatim quote checked against the passage it names; a fact whose wording does not match
                         its quote (word overlap < READER_MIN_CONTENT_OVERLAP) is replaced by the quote;
                         stops early (enough facts / saturated / no more sources)
              Synthesizer : section with inline fact citations [F2] -> stable source markers [S:key]
      -> supervisor (fails clearly only if EVERY branch failed)
      -> debate (opt-in Critic <-> Reviser loop; off by default)
      -> writer: numbers citations in code, drops invented markers, builds References from cited sources;
                 measures citation drift (retry on drift only with WRITER_DRIFT_RETRY, above a rate threshold)
      -> grounding_judge: LLM rates each cited claim against its cited passages (failure-isolated; off with GROUNDING_JUDGE=false)
      -> memory_store (Redis, best effort)
```

## Failure modes and what the user sees

| Failure | Behaviour |
|---|---|
| One sub-question fails (provider error, parse failure after retry) | Recorded as a coverage warning; the report is marked partial; other branches are kept |
| Every branch fails | Run fails with a clear message (no empty report) |
| Gemini model retired / not available | Preflight blocks the start page with the available models; scripts refuse to start |
| Gemini 429 / 5xx / timeout | Jittered retries honouring `Retry-After`; then the call fails (NO fallback provider) and the circuit breaker fails fast for a minute |
| Daily request budget of a model spent | `DailyQuotaExceeded` immediately (counter persisted, resets midnight Pacific); the branch fails in isolation |
| Provider returns truncated / invalid JSON | One corrective retry showing the model its error; `finish_reason=length` is logged |
| Critic output unparseable | UI says "review skipped", never "accepted" |
| Token budget exhausted | Branches fail in isolation, review ends early (disclosed); the Writer is exempt so a report is still produced |
| User clicks Stop | Awaiting coroutines are cancelled; in-flight model calls finish in the background and still count |
| arXiv 429 | Two-minute cooldown, arXiv skipped; web evidence continues |
| Redis down | Memory features silently skip; nothing else depends on it |
| Run exceeds `RUN_TIMEOUT_SECONDS` | Cancelled with a time-limit message |

## Design decisions (and the evidence behind them)

- **Key pool inside `llm/client.py`**: `_choose_key` ranks keys by (seconds the call would wait for that key's per-minute budget,
  was this the key that just failed, requests left today, rotating tie-break); keys whose daily budget is spent or whose
  breaker is open are skipped; all spent -> `DailyQuotaExceeded`. Quota, limiter and breaker state are per (key, model); usage
  dicts carry only the key id (`k1`/`k2`), never the secret. Measured on a real run: 26 calls split 13/13, no retries.

- **Monitoring is built from two sources and a file**: one JSON line per finished run (`observability/runs.py`, written from
  the UI's research thread, including failed and stopped runs) and process-wide counters in the LLM client
  (`observability/metrics.py`: retries, errors by status, rate-limit waiting, breaker opens, structured re-asks). The
  Monitor tab (`ui/monitor.py`) only reads them. Limits: history is a local file (ephemeral on Streamlit Cloud),
  counters reset on restart, stage latency is model time summed per agent, not wall-clock per stage.
- **Streaming**: only the Writer streams (`generate_content_stream`; cumulative text via `on_text` into the progress tracker,
  shown by a self-refreshing `st.fragment`). The streamed text is raw: citation numbers are verified and the references built
  after it finishes, so the final report can differ slightly (the page says so).

- **Gemini models, two of them**: `gemini-3.5-flash-lite` for most agents, `gemini-3.8-flash` for the Writer
  (the free tier gives it 20 requests/day). Limits live in `GEMINI_RATE_LIMITS` and are enforced client-side. Models
  listed in `SNOWFLAKE_MODELS` are served through Snowflake Cortex `AI_COMPLETE` instead of the Gemini API (opt-in;
  with `SNOWFLAKE_FAILOVER`, on by default when Snowflake credentials are set, a Gemini API call that still fails after
  its retries — 429/5xx, timeout, daily quota — is retried on the same model through Snowflake).
- **Native function calling + structured outputs**: ReAct declares tools to the API (mode `ANY`, automatic execution
  disabled, thought signatures preserved by passing the model's own turn back); other agents pass a Pydantic
  `response_schema` (`llm/schemas.py`). Validation of meaning stays in code.

- **Prompts are versioned in Langfuse, with the repo as fallback**: every SYSTEM prompt is registered under a name
  (`observability/prompt_store.py`) and resolved at call time by label (`LANGFUSE_PROMPT_LABEL`, default `production`).
  Generations are linked to the exact prompt version in the trace. `scripts/sync_prompts.py` pushes the repo text as a
  new version (idempotent). A remote prompt whose `str.format` placeholders differ from the code's is rejected;
  a missing/slow Langfuse falls back to the repo text. Evaluation results record which prompt versions ran.
  USER templates stay in code (they are bound to the data the code passes in).

- **ReAct search is opt-in** (`SEARCH_MODE=react`): a Thought -> Action -> Observation loop over a closed tool set
  (`search_web`, `search_arxiv`, `read_page`, `finish`), capped at `REACT_MAX_STEPS`. It only collects candidates;
  ranking and page enrichment are shared with the fixed mode so an A/B isolates the search strategy
  (`run_eval --configs no_debate,react`). `read_page` accepts only URLs the model was shown; web text in
  observations is sanitised. If the loop finds nothing, the fixed recipe runs. **Not yet measured** (needs paid quota).
- **Grounding is judged by an LLM, not word overlap**: a post-writer node batches claims (6 per call) to the
  independent `JUDGE_MODEL`; BM25 only picks which passage is shown. A judge failure leaves claims without a verdict
  and the UI says it fell back to word overlap. The judge reads gathered passages only; it is a triage signal.

- **Batched Reader** (one call per ≤3 sources, not per snippet): cut Reader calls from ~25 to ~5 per run.
- **References built by code**: the Writer never writes the reference list; invented `[n]` markers are removed.
- **Review loop is opt-in**: measured on 3 queries it added citations but not faithfulness, cost ~75% more
  tokens and lowered completeness (see the README evaluation).
- **No vector store**: evidence per sub-question is a handful of passages; BM25 over them is cheap,
  deterministic and testable. The cross-run "memory" is keyword matching and does not influence generation.
- **Two execution modes**: `inline` (default) keeps LangGraph checkpoints in memory (paused plans are lost on restart)
  and progress in-process; `queue` runs jobs on workers through Redis with a durable checkpointer (see the README).

## Stage by stage

| Stage | What happens |
|---|---|
| Plan | An LLM splits the question into 4–5 sub-questions; you review and edit them |
| Search | Optional **ReAct mode** (`SEARCH_MODE=react`): the model chooses searches / page reads step by step (max `REACT_MAX_STEPS`) from what it has seen, then the same ranking runs. Default **fixed mode**, per sub-question, in parallel: two phrasings (verbatim + a rewritten keyword query), DuckDuckGo plus relevant **arXiv** papers, rank fusion, a source-quality prior and a per-domain preference, then page text for the top results (SSRF-guarded fetch, best passages by BM25) and **PDF full text** for the top arXiv papers |
| Read | Facts are extracted in batches of 3 sources and reading **stops early** when enough distinct facts exist or a further batch adds nothing new |
| Write | Sections cite facts inline; the Writer is told to use only the draft's facts. Citations are numbered **in code**, invented markers are removed, and `[n]` brackets are normalised (a real run once lost every citation to `【1】`) |
| Check | An **LLM judge** (a different model family) rates every cited claim supported / partial / unsupported against the passages it cites; **click any claim to see the verdict, the reason and the source passage**. Citation-marker counts are mechanical; word overlap is only the fallback if the judge is unavailable |
| Review (opt-in) | Critic ⇄ Reviser loop, off by default (see [Evaluation](EVALUATION.md)) |

Around the pipeline: progress bar with live activity, **the report streaming onto the page as the writer produces it**, a **Monitor tab** (run history, success rate, p50/p95 time, tokens by agent, claim-verdict trend, today's free-tier quota per model, retry/error counters), **Stop** button, token/cost/time per run, coverage warnings
(problems the system detected) separate from **suggested follow-up research** (one click starts a new run),
Langfuse tracing with quality scores, **versioned prompts (Langfuse Prompt Management; the repo text is the fallback)**, a token budget, and a start-page check that a configured model still exists.

## Why it is built this way

**A staged pipeline, not an agent swarm.** The graph is fixed: plan → (search → read → synthesize, one branch per
sub-question, in parallel) → write → check. Each LLM call has one narrow job and a schema-checked output, so:

- the number of calls per run is bounded and known in advance (about 25 per run on the default settings), which
  matters on free-tier quotas and keeps cost predictable;
- the plan is a concrete list that a person can review and edit before any search runs, and the approved list is
  capped (`MAX_APPROVED_SUB_QUESTIONS`);
- every stage can be checkpointed and resumed (see [Durable runs](OPERATIONS.md#durable-runs-execution_modequeue)), and replayed
  offline from recorded fixtures in tests and benchmarks;
- a failing branch is isolated and reported, not retried by another agent.

Where more autonomy could pay off it was added as an option and checked: the critic/reviser review loop added
citation markers but not faithfulness and used about 75% more tokens in a small comparison (3 queries, one run each,
so directional only; [RESULTS.md](../src/research_analyst/evaluation/RESULTS.md)), so it is off by default. ReAct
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
