# evaluation/ — reproducible evaluation of the research pipeline.
#
#   harness.py   EvalConfig, record/replay of every external read (search, pages, arXiv, arXiv PDFs), on-disk LLM
#                cache, metrics, judge, aggregation with bootstrap CIs
#   run_eval.py  CLI:  uv run python -m research_analyst.evaluation.run_eval --configs no_debate,debate --repeats 3
#   golden_queries.json   the query set (15 public questions, each with 4-6 must-cover points)
#   fixtures/    recorded search/arXiv results + page/paper text (committed: same evidence every run)
#   results/     run outputs (JSON) ; RESULTS.md is the human-readable summary
