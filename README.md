# AI Research Analyst: cited reports with evidence you can check

[![CI](https://github.com/charan-ravikumar/AI-Research-Analyst/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/charan-ravikumar/AI-Research-Analyst/actions/workflows/ci.yml)

**[Live demo](https://multi-agent-ai-research-analyst-rryumfrhva9kyvwc3csaws.streamlit.app/)** (free hosting: if it is asleep, press the wake-up button and wait about a minute). The Sample reports tab uses no quota.

Ask a research question. The app plans sub-questions for you to edit, searches the web and arXiv in parallel, and writes a report in which every citation is numbered by code and every claim can be opened next to the passage behind it.

It is a fixed LangGraph pipeline of narrow LLM calls, not an agent swarm. The number of calls is known in advance, each stage can be checkpointed and resumed, and a failing sub-question costs one section and not the run.

**What to look at first**

- **Quote-anchored facts.** The model must return a word-for-word quote with every fact, and code drops the fact if the quote is not in the source: [reader.py](src/research_analyst/agents/reader.py), [quotes.py](src/research_analyst/grounding/quotes.py).
- **Crash-safe runs.** A Redis job queue with leases and heartbeats, and a LangGraph checkpointer written for it: [jobs/](src/research_analyst/jobs).
- **An evaluation that reports what got worse.** The before/after benchmark on frozen evidence is [below](#results).

**Stack:** Python 3.12, LangGraph, Gemini, Claude (evaluation judge), Redis, Streamlit, Pydantic, Langfuse, pytest, Docker, GitHub Actions.

## How it works

```mermaid
flowchart TD
    Q([Question]) --> P[Planner: 4 to 5 sub-questions]
    P --> H{{Human edits and approves the plan}}
    H -->|one branch per sub-question, in parallel| S
    subgraph B["Branch: failure-isolated, every stage checkpointed"]
        S[Search<br/>web + arXiv, rank fusion,<br/>page and PDF text] --> R[Read<br/>facts with verbatim quotes,<br/>checked in code]
        R --> Y[Synthesize<br/>one section, cited facts]
    end
    Y --> W[Writer<br/>report; code numbers the citations<br/>and builds the references]
    W --> J[Grounding judge<br/>verdict for each cited claim]
    J --> O([Report, evidence panel, coverage warnings])
```

Details and the full failure table: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Results

Two versions of the pipeline on the same 15 questions, 3 runs each, so 45 reports per side. Both replayed the same recorded searches and pages. One judge, Claude Haiku, scored every report. Ranges are 95% bootstrap intervals.

| Metric | Before quote anchoring | After |
|---|---|---|
| Facts whose quote is found in the source ↑ | not available | **99.0% [97.8%, 100.0%]** |
| Unsupported claims ↓ | 2.7% [0.7%, 5.1%] | 2.7% [0.7%, 5.3%] |
| Mis-attributed citations ↓ | 3.2% [2.2%, 4.3%] | 2.8% [1.8%, 3.9%] |
| Citation coverage ↑ | 98.4% [96.9%, 99.6%] | 98.5% [97.1%, 99.6%] |
| Rubric completeness ↑ | 60.0% [52.2%, 67.0%] | 54.7% [47.3%, 61.7%] |
| Cost per report ↓ | $0.0638 [$0.0610, $0.0660] | $0.0725 [$0.0690, $0.0760] |
| P95 latency ↓ | 60s [35s, 150s] | 66s [38s, 170s] |

**The honest reading:** quote anchoring makes each fact checkable, and it costs 14% more per report. It has **not** been shown to make reports more faithful: unsupported claims did not move, and completeness fell by an amount within the noise. I kept it because a reader can verify a quote, and I report it because the benchmark was built to be able to say so.

**Can the judge be trusted?** I took 57 claims that two stronger models both rated as supported, made 183 damaged copies of them (changed numbers, swapped sources, added negations and absolutes) and had each judge rate all 240:

| Judge | Damaged claims caught | Correct claims wrongly flagged |
|---|---|---|
| claude-haiku-5-5 | 97% (178/183) [94%, 99%] | 7% (4/57) |
| gemini-3.5-flash-lite | 91% (166/183) [86%, 94%] | 4% (2/57) |

Recompute these tables from the saved reports and verdicts, with no API key:

```bash
uv run python -m research_analyst.evaluation.verify_results
```

Definitions, every other measurement and the earlier results: [docs/EVALUATION.md](docs/EVALUATION.md).

## Engineering decisions

| Decision | Why | Cost |
|---|---|---|
| Fixed graph, not autonomous agents | Bounded calls (about 23 per report), a plan a person can edit, stages that can be resumed | Cannot change its approach halfway through |
| Critic and reviser loop is off by default | In a small test (3 questions) it added citations but not faithfulness, lowered completeness and used 75% more tokens | No second look at weak sections unless you switch it on |
| BM25, not a vector database | Evidence is fetched live, a few dozen pages per run: nothing to index, and ranking stays exact for replays | Misses paraphrases; each sub-question is searched in two wordings |
| Citations numbered in code | Real runs lost every citation to `【1】` and invented markers such as `[7]` | The model still decides which claim carries which source, so the output is judged afterwards |
| Redis Streams and Lua, not a task framework | A run and its job change state in one atomic step | About 900 lines to own; delivery is at least once |

## When things fail

| Failure | What happens |
|---|---|
| One sub-question fails | It becomes a coverage warning; the rest of the report is written |
| Worker process dies | Another worker takes the job when the lease ends and continues from the last finished stage. Only the interrupted stage is paid for again |
| Provider overloaded or rate-limited | Backoff with jitter, a circuit breaker per model, then the same model through Snowflake if configured |
| Judge unavailable | The report is kept; the evidence panel falls back to word overlap and says so |
| A web page tries to reach an internal address or inject instructions | Fetching allows only public addresses at every redirect; page text is cleaned and marked as data |

More: [docs/OPERATIONS.md](docs/OPERATIONS.md), and [what broke on free-tier APIs](docs/STORY.md).

## Run it

Requires Python 3.12, [uv](https://github.com/astral-sh/uv) and a Gemini API key (the free tier works).

```bash
uv sync
cp .env.example .env                        # fill in GEMINI_API_KEY
uv run streamlit run app/main.py            # the app
uv run python scripts/run_demo.py           # or one run on the command line
```

The **Sample reports** tab shows five real reports with their evidence and uses no quota. To run with the job queue: `docker compose up --build` starts the app, a worker and Redis. The UI has no login, so it is published on 127.0.0.1 only.

## Tests

```bash
uv run pytest            # offline: no keys, no network; at least 80% coverage enforced
uv run ruff check . && uv run mypy
```

The job system is also tested against a real Redis, and the checkpointer runs LangGraph's conformance suite.

## Limitations

- "Supported" means that the gathered passages back the claim, not that the claim is true. The judge has not been checked against human labels.
- The benchmark covers 15 questions. Differences of a few points are within its noise.
- Evidence is limited to DuckDuckGo, arXiv and what can be extracted without JavaScript or a paywall.
- Rate limits are counted per process, so run one worker.
- In the default mode a paused plan is lost when the app restarts. Queue mode keeps it.
- ReAct search (`SEARCH_MODE=react`) exists, but its effect on quality has not been measured.

## Repository map

| Path | What it holds |
|---|---|
| `src/research_analyst/pipeline/`, `agents/` | the graph and its nodes; the LLM agents and prompts |
| `src/research_analyst/grounding/`, `retrieval/`, `safety/` | quotes, citations and judge; search, fetching and ranking; input and output cleaning |
| `src/research_analyst/llm/`, `jobs/` | model client with limits and retries; queue, worker and checkpointer |
| `src/research_analyst/evaluation/` | benchmark, stress test, recorded evidence and saved results |
| `app/`, `scripts/`, `tests/` | Streamlit entry point; command-line tools; unit, integration and UI tests |

## License

MIT, see [LICENSE](LICENSE).
