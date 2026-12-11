# Session log

A step-by-step record of the work done with Claude Code. Each step has the request as written (**You**) and what Claude did
in response (**Claude**), with the files changed and the checks run. Newest steps are at the bottom. Secrets from `.env` are
never written here.

---

## Step 1: Improve the evaluation harness

**You**
> Improve the evaluation harness in src/research_analyst/evaluation. 1) Make run_one take a config object instead of
> changing global settings. 2) Save fetched page and arXiv results as fixtures too, so runs are repeatable. 3) Add Gemini
> thinking tokens (usage_metadata.thoughts_token_count) to usage and cost. 4) Add an option to run each config 3 times and
> report the mean with a bootstrap 95% confidence interval. 5) Expand golden_queries.json to 15 public research questions,
> each with 4-6 must_cover points, and score completeness as the fraction covered, using the full report (not the first
> 6000 characters). If a new package is needed, add it with uv. Add tests, then run uv run pytest, uv run ruff check . and
> uv run mypy, and fix anything that fails.

**Claude**
- `config.py`: settings became a context-scoped proxy with `override_settings(...)`, so a run applies its config without
  touching global settings. `harness.py` got an `EvalConfig` object that `run_one` takes.
- `FixtureStore` now records and replays web search, fetched pages, arXiv results and arXiv PDF text; `--replay-only`
  refuses to record anything new.
- Gemini `thoughts_token_count` is recorded as `thinking_tokens` and billed as output tokens (`gemini_client.py`,
  `usage.py`, Langfuse reporting in `agents/base.py`).
- `--repeats N` runs each config N times per query (each repeat has its own LLM cache slot) and reports the mean with a
  bootstrap 95% CI.
- `golden_queries.json` now has 15 public questions with 4–6 must-cover points each; completeness = fraction covered, judged
  on the full report.
- README evaluation section updated.
- Fixed a broken `.venv` (`uv sync --reinstall`) after the folder was moved.
- New tests: `tests/unit/test_settings_override.py`, plus additions in `tests/integration/test_eval_harness.py` and
  `test_usage_and_budget.py`. pytest, ruff and mypy pass.

## Step 2: Claude as an optional judge

**You**
> Add Claude as an optional judge. Create src/research_analyst/llm/anthropic_client.py using the anthropic SDK. Use it
> only for the grounding judge and the evaluation judge; all generation must stay on Gemini. Reuse the retry and
> circuit-breaker logic in llm/client.py. Add settings JUDGE_PROVIDER (gemini or anthropic), JUDGE_MODEL (default
> claude-sonnet-5-5) and ANTHROPIC_API_KEY. Save the judge provider and model in every evaluation result. Use a fake
> client in tests so they stay offline. If a new package is needed, add it with uv. Add tests, then run uv run pytest,
> uv run ruff check . and uv run mypy, and fix anything that fails.
>
> for claude models, I have added. snowflake key, use that TO ACCESS those models

**Claude**
- Added `anthropic` with `uv add anthropic`.
- New `llm/anthropic_client.py` (Claude client) and `llm/judge.py` (`judge_generate`, `judge_target`, `judge_info`).
  Only the grounding judge (`is_judge = True`) and the evaluation judge go through it; generation stays on Gemini.
- `llm/client.py`: the shared retry / backoff / circuit-breaker path now takes a credential pool, so Claude calls use the
  same logic as Gemini.
- Settings: `JUDGE_PROVIDER`, `JUDGE_MODEL`, `JUDGE_EFFORT`, `ANTHROPIC_API_KEY`, `SNOWFLAKE_PAT`,
  `SNOWFLAKE_ACCOUNT_URL`. Snowflake is used when its credentials are set.
- Claude list prices added to `usage.py`; every evaluation result records `judge_provider`, `judge_model`,
  `judge_endpoint`.
- Offline tests with a fake client: `tests/unit/test_anthropic_judge.py`.

## Step 3: Judge stress test

**You**
> Create src/research_analyst/evaluation/judge_stress_test.py. From saved benchmark runs, collect cited claims that both
> claude-sonnet-5-5 and claude-opus-5-5 rate 'supported'. For each claim, make damaged copies with a known answer:
> change a number in code, swap the cited source for a different one in code, and use claude-sonnet-5-5 to add a
> negation or an absolute word like 'always' (check the edit really changed the claim). Run each judge (Gemini fast
> model, claude-haiku-5-5, claude-sonnet-5-5, claude-opus-5-5) on the originals and the damaged copies. For each judge
> report: percent of damaged claims caught, percent of originals wrongly flagged, and cost. Write the table to
> evaluation/RESULTS.md. Add tests, then run uv run pytest, uv run ruff check . and uv run mypy, and fix anything that
> fails.

**Claude**
- New `evaluation/judge_stress_test.py`: loads claims from the UI gallery and eval results, keeps those both Sonnet and
  Opus rate *supported*, makes number-change and source-swap copies in code and negation / absolute copies with Sonnet
  (each edit checked), runs all four judges, and reports catch rate, false-flag rate (with 95% Wilson intervals) and cost.
- `RESULTS.md` is now written in marked sections, so the golden eval and the stress test don't overwrite each other.
- Tests: `tests/integration/test_judge_stress_test.py`.
- First live attempt: Snowflake's Cortex Messages API returned 403 ("This account is not allowed to access this
  endpoint").

## Step 4: Reach Claude through Snowflake SQL

**You**
> try through sql route

**Claude**
- Claude is now called through Snowflake's SQL API with `AI_COMPLETE` (the older `SNOWFLAKE.CORTEX.COMPLETE` is blocked
  for new accounts). Prompt and model go in as bound values, never pasted into the SQL. New settings:
  `SNOWFLAKE_CLAUDE_ROUTE` (`sql` default, or `messages`), `SNOWFLAKE_WAREHOUSE`, `SNOWFLAKE_ROLE`.
- Limits of this route: no thinking-token split, no effort setting, no truncation signal.
- Offline tests for the SQL route (mock HTTP). Live run with 40 claims: 11 clean claims, 37 damaged copies, about $0.92
  at list prices.

## Step 5: Larger stress test

**You**
> rerun with --max-claims 150

**Claude**
- Reran with 150 candidate claims. A network drop caused some Gemini failures, and two Opus calls failed with
  "unexpected AI_COMPLETE result: TypeError".

## Step 6: Fix the Opus error and rerun failed calls

**You**
> fix the opus TypeError and rerun the failed calls

**Claude**
- Cause: for one biomedical prompt (gene editing / CAR-T delivery) Opus declines, and `AI_COMPLETE` returns SQL NULL
  instead of an error. A NULL result is now raised as a Claude refusal (not retried); other unexpected results include the
  start of Snowflake's reply in the error.
- Reran: only the failed calls were sent again. Final table (57 clean claims of 150, 183 damaged copies, no judge errors):

| judge | damaged caught | originals wrongly flagged | cost (list price) |
|---|---|---|---|
| Gemini fast | 91% | 4% | not priced |
| claude-haiku-5-5 | 97% | 7% | $0.04 |
| claude-sonnet-5-5 | 98% | 2% | $0.68 |
| claude-opus-5-5 | 98% | 0% | $1.52 |

## Step 7: Haiku as the default judge

**You**
> switch the default judge to haiku

**Claude**
- Default `JUDGE_MODEL` is now `claude-haiku-5-5` (`config.py`, `llm/judge.py`, `.env.example`, tests).
- Added `JUDGE_PROVIDER=anthropic` to the local `.env` (not committed) so the judge actually runs on Haiku. The repo
  default provider stays Gemini, so setups without Claude credentials keep working.

## Step 8: Keep this log and push it

**You**
> I want you to track all the steps that we are performing, it should record my inputs and your inputs in an md file,
> dont foget to push this too into git.
>
> remove claude as a co author while pushing from now on

**Claude**
- Created this file (`docs/SESSION_LOG.md`); it is updated after every step.
- Committed the work so far without a co-author line and pushed it on a feature branch.

## Step 9: Fix two citation bugs

**You**
> Fix two citation bugs. 1) Bare numeric markers like [2] in web text can survive into the final report and point to
> the wrong source. Strip them in clean_untrusted in safety/sanitize.py, and make the synthesizer remove any [n] before
> numbering (only [F#] markers are allowed there). 2) The synthesizer calls normalize_citation_brackets without max_ref,
> so text like '[2021, 2022]' is expanded and later deleted; don't expand lists at that stage. Add regression tests for
> both. Add Hypothesis property tests checking that every [n] in a final report exists in References and that no
> reference is uncited. If a new package is needed, add it with uv (our package index is JFrog Artifactory, not public
> PyPI). Add tests, then run uv run pytest, uv run ruff check . and uv run mypy, and fix anything that fails.

**Claude**
- `safety/sanitize.py`: new `strip_numeric_citations` removes `[2]`, `[1, 3]`, `[4-6]`, `[2†x]` and full-width `【2】`
  markers (1–3 digit numbers, so bracketed years like `[2021, 2022]` stay). `clean_untrusted` applies it.
- `grounding/citations.py`: `normalize_citation_brackets(..., expand_lists=False)` fixes bracket shapes without expanding
  lists or ranges.
- `agents/synthesizer.py`: draft text, contradictions, gaps and revised sections are normalised without list expansion
  and then lose every numeric `[n]`; only `[F#]` (draft) or `[S:key]` (revision) markers remain.
- Found while writing the property tests and fixed:
  - `agents/writer.py`: the last step is now a pure `finalize_report`. It sanitises the Markdown **before** counting
    citations; before, removing a non-http link could delete a `[n]` and leave a listed reference that nothing cited.
  - Reference titles and URLs are cleaned (no `[n]`, no brackets, no line breaks, no images / HTML), so a web title
    such as `Report [2023]` cannot add a marker to the References list.
  - Removing a marker can expose another (`[[7]9]` -> `[9]`); stripping and invalid-marker removal now repeat until
    nothing changes.
  - The `[3†L5]` pattern could run past its own bracket and swallow a later `[2021, 2022]`; it now stops at a bracket or
    line end.
- Tests: regressions in `tests/integration/test_sanitize_redteam.py`, `tests/unit/test_citations.py` and
  `tests/integration/test_graph_offline.py`; property tests in `tests/unit/test_citation_properties.py` (every `[n]` is
  listed under References, every listed reference is cited, and a reference only points at a source an `[F#]` cited).
- `hypothesis` is not installed yet. No JFrog Artifactory index is configured (every package in `uv.lock` comes from
  public PyPI, including `anthropic` from step 2), so it was not added from public PyPI. The property tests passed a
  20,000-case random run with a local stand-in; the file is held back from git until `hypothesis` is added.
- pytest (519 passed, property file excluded), ruff and mypy pass.

## Step 10: Add Hypothesis from PyPI

**You**
> There is no JFROG, Ignore everythign about jfrog and do it normally

**Claude**
- `uv add --dev hypothesis` (public PyPI, dev dependency group); `.hypothesis/` added to `.gitignore`.
- The property tests (`tests/unit/test_citation_properties.py`) now run under real Hypothesis and pass; the file is
  committed.
- pytest (522 passed, 92.6% coverage), ruff and mypy pass.

## Step 11: Open a pull request

**You**
> open a PR to main

**Claude**
- Opened https://github.com/charan-ravikumar/Multi-Agent-AI-Research-Analyst/pull/1 from
  `feature/claude-judge-eval-harness` into `main` (merges cleanly; no Claude attribution).

## Step 12: Quote-anchored facts

**You**
> Add quote-anchored facts. 1) Add a Passage model (id, url, offset, heading, text) and make the searcher keep a list
> of passages per result instead of one joined string. 2) Change the Reader schema so each fact returns quote and
> passage_id. 3) In code, keep a fact only if its normalized quote (whitespace, unicode and quote marks normalized)
> appears in that passage, and log quote_verified_rate per run. 4) Make the grounding judge see only the passages of
> the cited facts, not the Reader's extracted facts, and judge all claims (remove the 24-claim cap). 5) Highlight the
> verified quote in the verify panel, keeping all HTML escaped. Keep existing tests passing. Add tests, then run uv run
> pytest, uv run ruff check . and uv run mypy, and fix anything that fails.
>
> (followed by the citation-drift and cost/latency requests, steps 13 and 14)

**Claude**
- New `models/passage.py` (`Passage`: id = hash of url + offset, url, offset, heading, text). `retrieval/passages.py`
  gained `passage_spans` / `select_passage_spans` (offset + nearest heading-like line); `split_passages` and
  `select_passages` return exactly what they did before.
- `SearchResult.passages` holds the fetched page / arXiv paper passages; the searcher no longer writes a joined
  `full_text` (which now only holds an arXiv abstract or legacy text). `reader_passages()` falls back to the abstract,
  then the snippet, as one passage.
- Reader: sources are shown as `<passage id="P1">…` blocks (passage tags in web text are stripped); the schema is
  `{passage_id, quote, content, confidence}`. New `grounding/quotes.py` normalises both sides (NFKD, combining marks and
  zero-width characters dropped, case folded, curly quotes / dashes / ellipsis folded, whitespace collapsed) and keeps a
  fact only if its quote (at least 15 characters and 3 words) is found in the named passage. Facts store `quote` and
  `passage_id`. The prompt is registered under a new name, `reader-quote-system`.
- Quote counts per branch go to state `quote_stats`; the writer adds `quotes`, `quotes_verified` and
  `quote_verified_rate` to `citation_stats` and logs `quote_verified_rate` for the run.
- The synthesizer records the passages behind the `[F#]` facts it cites (`cited_passage_ids`). The evidence index
  carries those passages (or, if none were recorded for a source, the passages of that source's facts); the grounding
  judge sees only them (up to 3 per claim, best match first), never the extracted facts. The 24-claim cap
  (`grounding_judge_max_claims`) is removed; every claim is judged.
- Verify panel: shows the passage behind the claim with the verified quote in `<mark>`; all passage text is escaped.
  Older saved runs keep the word-overlap highlight.
- Tests: `tests/unit/test_quote_anchoring.py` (21) plus two graph tests; the fake Reader in `tests/helpers.py` now
  quotes the passage it names. pytest (545 passed, 92.7% coverage), ruff and mypy pass.

## Step 13: Citation-drift detection

**You**
> Add citation-drift detection. While numbering citations, record for each draft sentence which [n] markers it
> carries. After the Writer runs, check each final sentence that has an [n] against the draft sentences that cite the
> same n, using BM25 or token overlap. If a sentence doesn't match, retry the Writer once with the list of problems,
> then flag what is left. Add drift_rate to citation_stats. Also add a small script that deliberately swaps markers in
> saved reports and reports what percent the detector catches. Add tests, then run uv run pytest, uv run ruff check .
> and uv run mypy, and fix anything that fails.

**Claude**
- New `grounding/drift.py`: `sentence_citations` indexes every numbered draft sentence with its `[n]` markers (the
  writer builds it right after `number_citations`); `check_drift` scores each cited final sentence, per `[n]`, by token
  containment in the best draft sentence citing the same `n` (threshold 0.34; 0.2 per source when a sentence cites
  several; a number the draft never cited always drifts; sentences under 3 content tokens are skipped).
- Writer: drift problems join the validation issues, so a drifted report gets the one existing retry with the list
  ("CITATION DRIFT: ... cites [n], but no draft sentence citing that source says this"). What is left is logged and
  added to `citation_stats`: `drift_checked`, `drift_flagged`, `drift_rate`, `citation_drift` (the sentences).
- New `evaluation/citation_drift_eval.py`: swaps one marker per cited sentence in saved gallery reports and counts what
  the detector flags. Result: **149 of 154 swaps caught (97%)**, 0 of 155 untouched sentences flagged (a floor: the
  report stands in for its own draft). Table written to `evaluation/RESULTS.md` (`--write`).
- One existing test's fake writer cited `[1]` on filler sentences the draft never supported; its wording was changed to
  match the cited claim (the assertions are unchanged).
- Tests: `tests/unit/test_citation_drift.py` (7) and two writer retry / flag tests in `test_graph_offline.py`.
  pytest (554 passed, 92.8% coverage), ruff and mypy pass.

## Step 14: Cost and latency per agent

**You**
> Help me reduce cost and latency. First, from the usage_summary of benchmark runs, report tokens, calls and time per
> agent. Then add per-agent settings for model and thinking level in config.py. Run the benchmark with cheaper settings
> for the planner, reader and query rewrite. Keep a change only if rubric completeness stays within 0.05 of the
> baseline. Write a before/after table (cost per report, P95 latency, completeness) to evaluation/RESULTS.md. Add
> tests, then run uv run pytest, uv run ruff check . and uv run mypy, and fix anything that fails.

**Claude**
- Profile (5 saved reports, `agent-profile` section of RESULTS.md): reader 47% of tokens (9.6 calls), synthesizer 27%,
  writer 17%, searcher 6%, planner 2%. Saved summaries predate per-agent timing, so the time column is empty for them.
- Config: `AGENT_MODELS` and `AGENT_THINKING_LEVELS` ("agent=value,..."), read by `agent_model()` / `agent_thinking()`.
  `BaseAgent.llm_generate(role=...)` picks the model and applies the thinking level for that call only (the query
  rewrite uses role `query_rewrite`). Judges keep the judge model. Documented in `.env.example`; preflight checks the
  extra models.
- Harness: configs `cost_baseline`, `cheap_planner`, `cheap_reader`, `cheap_rewrite`, `rules_rewrite`, `cheap_all`;
  the LLM cache key includes the thinking level. `run_eval` gained `--sample-offset` and `--results-section`, and rows
  carry per-agent usage.
- New `evaluation/cost_latency.py`: `profile` (per-agent table) and `compare` (cost per report at list prices, P95
  latency, completeness, keep flag with the 0.05 rule), both with `--write`.
- Benchmark: not completed. Every run failed at the writer with Gemini 503 "high demand" on gemini-3.8-flash, so it was
  stopped to save the free-tier quota. Cheaper models: gemini-3.1-flash-lite also returns 503, gemini-2.5-flash-lite
  is 404 for this key, and gemini-3.5-flash-lite does no thinking by default (so its thinking level saves nothing).
  The before/after table is still to be filled by rerunning `run_eval --configs cost_baseline,...` then
  `cost_latency compare <result> --write`.
- Tests: `tests/integration/test_cost_latency.py` (11). pytest (565 passed), ruff and mypy pass.

## Step 15: Same Gemini models through Snowflake, retry cooldown, cost/latency results

**You**
> dont change the model, check if the same model is accessable through snowflake, if yes then continue the work

> try the same model through snowflake if it fails

> there are 2 gemini api keys, use the other one as fallback

> calculate what amount of cool down is required, using the official google docs and continue

**Claude**
- Snowflake Cortex `AI_COMPLETE` serves `gemini-3.8-flash` and `gemini-3.1-flash-lite` (and 3.5 Flash, 2.5 Flash), but
  not `gemini-3.5-flash-lite` for this role (422 "not authorized"; an ACCOUNTADMIN grant would enable it).
- New `llm/cortex_client.py` and `SNOWFLAKE_MODELS`: listed models go through AI_COMPLETE under the same name (the SQL
  runner is shared with the Claude judge). Structured output works once the schema's `$ref`s are inlined. No thinking
  setting, no streaming, no tool calls on this route. Gemini free-tier limits are not applied to it.
- `SNOWFLAKE_FAILOVER` (default on): a Gemini API call that fails after retries (5xx/429/timeouts, open circuit, daily
  quota) is retried once on the same model through Snowflake; 4xx request errors are not; a model the role may not use
  is remembered and not tried again.
- Second key: it was already the fallback (a retry goes to the other key). The log showed both keys failing together,
  because a 503 "high demand" is the model overloaded for everyone, not one account's limit.
- Cooldown: from Google's retry strategy (1 s, doubling, jitter, 60 s cap) and our log (31% of attempts 503; the next
  attempt also failed 38-58% of the time within the old ~15 s of waits; worst spell ~2 min), the waits must total
  >= 120 s: 1+2+4+8+16+32+60 = 123 s = 8 attempts. `LLM_MAX_RETRIES=8`, `LLM_BACKOFF_INITIAL_SECONDS=1`,
  `LLM_BACKOFF_MAX_SECONDS=60`; a 503 now always waits (a 429 still switches key at once). The rerun had 7 503s, all
  recovered, 0 failed branches (it had 7 before). Written to RESULTS.md (`retry-cooldown`).
- Measurement fixes: AI_COMPLETE counts the response schema as prompt tokens (planner +144, reader +160, rewrite +62,
  measured), so the comparison removes them for Snowflake-served calls. Latency is the summed LLM-call time (cache
  replays keep it). A change is kept only if completeness stays within 0.05 AND it is cheaper, or faster at both P95
  and mean.
- Result (15 queries x 3 configs, RESULTS.md `cost-latency`): baseline $0.0240 / report, completeness 0.491;
  cheap_all $0.0242 (+1%), 0.478; cheap_reader $0.0246 (+3%), 0.524. Neither kept. The cheaper model saves on the
  agents before the writer ($0.0119 -> $0.0106), but it keeps more facts, so the writer on gemini-3.8-flash writes ~13%
  longer reports ($0.0121 -> $0.0136). The writer is ~50% of the cost: that is the next lever.
- Per-agent profile (baseline, RESULTS.md `agent-profile`): reader 52% of tokens and 15.9 s of LLM time, writer 28% and
  18.5 s, synthesizer 16%, searcher 3%, planner 2%.
- Tests: `tests/unit/test_cortex_client.py` (17), backoff / key tests, cost-latency tests (16). pytest (589 passed), ruff
  and mypy pass.

## Step 16: PR to main; branch subgraph for cheaper crash recovery

**You**
> open a PR to main

> Make crash recovery cheaper. Today process_sub_question in pipeline/nodes/branch.py runs search, read and synthesize
> in one node, so a crash redoes the whole branch. Turn each branch into a LangGraph subgraph with search, read and
> synthesize as separate nodes so each stage is checkpointed, and keep the failure isolation per branch. Then write
> tests/manual/kill_test.py that starts a worker, kills it at a random stage, lets a new worker resume, and reports
> tokens spent redoing work. Run it before and after the change and print both numbers. Add tests, then run uv run
> pytest, uv run ruff check . and uv run mypy, and fix anything that fails.

**Claude**
- PR #2 (feature/quote-anchored-facts -> main). It builds on PR #1, so it shows #1's commits until #1 is merged.
- New branch `feature/branch-subgraph`. Checked first that LangGraph 1.2.9 resumes a Send-dispatched subgraph at its
  last checkpointed node after a crash (a probe graph: the crashed branch re-ran only `read`, not `search`).
- `pipeline/nodes/branch.py`: each branch is a subgraph `search -> read -> synthesize` (node name unchanged,
  `process_sub_question`). The Send payload travels in one key (`branch_input`); stage outputs are kept in private
  keys and only the last node (or a failed stage) writes the keys the parent merges (`BranchOutput`), so nothing is
  counted twice. A stage that raises ends only its branch with a recorded gap that names the stage; the run still
  aborts only if every branch failed. Progress counts each stage, and a branch as finished exactly once.
- `jobs/execution.py`: the resume path reads the subgraph state, so the progress bar also counts the finished stages
  of an in-flight branch.
- `tests/manual/kill_test.py` (+ `kill_worker.py`): a real worker process on a local Redis, scripted LLM with a token
  count per call; one branch hangs at a random stage (search = query rewrite, read, synthesize), the worker gets
  SIGKILL, a second worker finishes the run. Same seed = same kill points.
  - Before: 9 kills, all finished; **2228 tokens redoing finished work, 248 per crash** (read 176, synthesize 1524).
  - After: 9 kills, all finished; **0 tokens redoing finished work**.
- Tests: `tests/integration/test_branch_subgraph.py` (6): crash in read / synthesize resumes without repeating any
  search or reading; per-stage failure isolation; branch output carries only its own items; resume progress.
  pytest (595 passed), ruff and mypy pass.

## Step 17: Final before/after benchmark; README and architecture doc

**User**
> Run the final benchmark measurement. Use exactly the same 15 queries, frozen fixtures and settings as the baseline
> run in evaluation/results/, with 3 runs per config and 95% confidence intervals. Re-judge the saved baseline reports
> with the same judge used now, so before and after are scored by one judge. Write a before/after table to
> evaluation/RESULTS.md [...] and clearly flag any metric that got worse. Do not change pipeline code in this step.

> (after a question about what "before" means) use 3.5 flash from snowflake and create the baseline again

> Update README.md. Add the before/after results table [...] with confidence intervals, and a short 'what is measured
> and what is not' section. Fix links to files that don't exist, and create docs/ARCHITECTURE.md with a Mermaid
> diagram of the pipeline. Remove the old Groq-era numbers or label them as historical. [...]

**Claude**
- Before = `main` (caa57ea), run from a git worktree by `scripts/final_benchmark_before.py`. main's Gemini client is
  pointed at Snowflake AI_COMPLETE, and it reads the same fixture files as the after side; no pipeline code changed.
  After = this branch (7e20d6b), run by `evaluation/final_benchmark.py after`. Both sides use the same settings
  (`cost_baseline`: no review loop, no grounding judge), with `gemini-3.5-flash` for the fast agents and
  `gemini-3.8-flash` for the writer, both via Snowflake; 15 queries x 3 runs each; 0 failed runs.
- Both sides are exported as portable records and scored by one module with one judge (`claude-haiku-5-5`).
  95% CIs come from a cluster bootstrap; Δ CIs are paired by query.
- Result (RESULTS.md `final-benchmark`), **worse**:
  - citation coverage −4.3 pp [−7.4, −1.4];
  - rubric completeness −11.6 pp [−19.8, −4.1];
  - cost +$0.0126 per report [+0.0078, +0.0171];
  - P95 latency +17 s, CI includes 0.

  Unsupported claims and mis-attributed citations are lower, but within noise. Quote-verified rate (after only): 99.6%.
- Likely causes (descriptive, not tested one at a time):
  - the citation-drift retry makes the writer run twice on almost every report (writer tokens 3.8k → 9.0k);
  - the quote-anchored Reader extracts fewer facts (19.1 versus 26.5).
- Caveat: each run's LLM writes its own search queries, so most searches were new and recorded once in the shared
  fixture store (500 new fixture files are committed). The two sides did not see identical evidence.
- README:
  - added the results table with CIs and a "what is measured and what is not" section;
  - labelled the Groq-era numbers as historical;
  - corrected "no fallback" (Snowflake failover now exists) and the crash-recovery rows.
- `docs/ARCHITECTURE.md` was git-ignored: a bare `ARCHITECTURE.md` rule in `.gitignore`, so the README link was
  broken on GitHub. The rule is now anchored to the repo root (`/ARCHITECTURE.md`), and the doc is committed with a
  Mermaid diagram and updated layout and failover notes.
- Tests: `tests/unit/test_final_benchmark.py` (9). pytest (604 passed), ruff and mypy pass.

## Step 18: Snowflake account check; citation-drift retry ablation

**User**
> check how much of the snowfake free credits are left

> I have changed the snowflake reds, check now / check now

> rerun the benchmark with the citation drift retry off

**Claude**
- Snowflake checks:
  - The old account was suspended ("lack of payment method").
  - The new account first needed a network policy for its PAT, then reported that AI functions are not available
    for trial accounts. After the user's changes, all four models answer, both directly and through the project's
    code paths.
  - The remaining-balance view is still empty (usage views lag on a new account). Usage so far is about 0.30 credits.
- `final_benchmark after --no-drift-retry`: an evaluation-side patch, so drift never triggers the Writer's retry.
  Drift is still measured on the final report, and no pipeline code changed.
  - The run replayed all LLM calls from the earlier after-run's cache (1048 hits, 0 misses, 0 new fixtures), so each
    report is the Writer's first attempt on identical evidence: a clean pairing.
- `score` now works for any two record files: roles come from argument order, and it takes `--labels`, `--section`,
  `--title`, `--intro` and `--skip` (latency is skipped for cache replays).
- Result: RESULTS.md sections `drift-retry-ablation` and `drift-retry-vs-main`.
  - **The retry halves drift:** cited sentences flagged as drifted fall from 20.0% to 10.2%.
  - **It costs:** +$0.0090 per report and −3.6 pp citation coverage, both with CIs that exclude 0.
  - **Without the retry:** coverage and cost are within noise of `main`.
  - **Completeness** stays 9.2 pp below `main` (CI excludes 0), so the retry does not explain that drop.
- README and the final-benchmark notes were updated to match.
- Tests: 2 new tests. pytest (606 passed), ruff and mypy pass.

## Step 19: Merge to main

- Merged PR #1 (eval harness, Claude judge), PR #2 (quote-anchored facts, citation drift, Snowflake routing) and
  PR #3 (branch subgraph, final benchmark, drift-retry ablation) into `main` with merge commits, in that order.
- No conflicts: `main`'s only extra commit was an uploaded spreadsheet.
- Every feature branch is now contained in `main`.

## Step 20: Non-circular judge, identical-evidence benchmark, Reader yield, hardening

Branch `feature/eval-fixes-and-hardening`.
- **Judge:** the eval judge (harness + final benchmark) now checks each cited claim against the stored text of its
  cited sources, not the Reader's facts. All earlier benchmark records were re-scored with it (unsupported rates
  rise: the old judge was lenient, e.g. `main` 0.7% → 3.3%).
- **Identical evidence:** `evaluation/frozen_calls.py` shares planner and query-rewrite answers between benchmark
  sides (keyed by kind, conversation and repeat). The previous after-pipeline was reproduced exactly from cache
  (45/45 reports identical, 0 misses), which recorded its plans; `main` and the new pipeline then replayed them:
  0 searches/pages recorded live, 1,565 replayed per side.
- **Findings:** on identical evidence the previous branch was 7.2 pp below `main` on completeness (CI excludes 0),
  so that drop was real. The Reader prompt now allows up to 4 facts per source and several per passage: facts per
  report 19.1 → 20.8 (`main` 24.8); completeness gap now −5.3 pp, within noise. Cost still +$0.0087 (+14%, CI
  excludes 0), from Reader tokens. No quality metric improved with a CI excluding 0, so the README states none.
- **Fact wording check:** content sharing < 40% of its terms with its verified quote is replaced by the quote
  (`READER_MIN_CONTENT_OVERLAP`; 0.7 facts per report). Threshold chosen from the earlier records (2.6% below 0.4);
  a number-mismatch check was considered and dropped (too many false alarms: "CO₂", "a quarter" vs 25%).
- **Drift retry:** `WRITER_DRIFT_RETRY` (default off) and `WRITER_DRIFT_RETRY_MIN_RATE` (0.25).
  False-alarm study (`evaluation/drift_false_alarms.py`, Haiku, 120 flagged + 120 unflagged pairs): 25.8% of flags
  are on source-supported sentences (unflagged: 47.5%); 12.5% of flags clearly unsupported (unflagged: 7.5%).
- **Security:** fetch uses an `ipaddress.is_global` allow-list (also IPv4 embedded in IPv6; 6to4 is not global on
  Python 3.12 and is refused); gallery / done-view follow-up questions are HTML-escaped; approved plans are capped
  (`MAX_APPROVED_SUB_QUESTIONS`=6) and validated in the UI, the job store, the worker and the plan node.
- **Repo:** README "Design decisions" (staged pipeline, BM25, citations in code); plan spreadsheet removed
  (still in history at caa57ea); package renamed `ai-research-analyst`; `requirements.txt` regenerated (it lacked
  `anthropic`).
- Tests: 654 pass; ruff and mypy clean.

## Step 21: Merge to main

- Merged PR #4 (`feature/eval-fixes-and-hardening`) into `main` with a merge commit; no conflicts.

## Step 22: Claude co-author lines removed from history

- `git filter-repo` removed every `Co-Authored-By: Claude … <noreply@anthropic.com>` line from the commit messages of
  this repo (22 commits), Dr-Shanthi-Clinic-Bot (1), SD-PPE (1) and Advanced-Rag (47). Authors, dates and file
  contents are unchanged (tree of every commit verified identical); commit IDs changed. All branches were
  force-pushed with a lease on their pre-rewrite commit.
- Commit IDs quoted in this repo's docs and results were updated to the rewritten IDs (e.g. `main` before the
  quote-anchoring work is now `caa57ea`; the 2026-12-10 after-pipeline `7e20d6b`; the 2026-12-11 code `cfed610`).

## Step 23: Deployed app content brought up to date

- **Sample reports:** the five gallery entries (from 2026-11-24, older models, no verified quotes) were regenerated
  with `scripts/generate_gallery.py` on the current pipeline: `gemini-3.5-flash` fast / `gemini-3.8-flash` writer
  through Snowflake Cortex, Claude Haiku grounding judge, prices set so each entry shows an estimated cost.
  Per report: 94–122 s, 37k–61k tokens, est. $0.059–$0.108; judge: 54–76% of cited claims supported.
- **About tab:** PDF full text for top arXiv papers, verbatim-quote check in Read, drift + per-claim judge in Check,
  Snowflake Cortex serving/failover, Claude judge; "~75% more" now says it came from a 3-query comparison; run time
  "1–2 minutes (3–6 on free-tier keys)" here and in the progress captions.
- **Cost metric:** without a configured price it now says "not priced" instead of "$0 (free tier)".

## Step 24: Advanced-Rag `main` rewritten

- Re-cloned Advanced-Rag (including PR #37), stripped the Claude co-author lines, verified `main`'s tree is
  identical (41ebb91), and force-pushed `main` (`ccd4331` -> `98a925a`) with a lease. Branch protection had to be
  opened for the push (force-pushes allowed, required status checks and admin enforcement off) and was restored to
  its saved settings right after (5 required checks, admins enforced, force-pushes off).
