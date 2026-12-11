The effect of this round's pipeline changes, on identical evidence: **previous settings** = the previous
after-pipeline (drift retry on, the Reader's old prompt, no fact-wording check), reproduced from cache;
**new defaults** = the current pipeline (retry off by default, the Reader may extract up to 4 facts per source and
several per passage, a fact whose wording shares < 40% of its terms with its quote is replaced by the quote). Both
replay the same plans and fixtures. Latency is not comparable (the first side is a cache replay) and is not reported.
Same judge; 95% CIs from a bootstrap over queries and runs, Δ CI paired by query.
