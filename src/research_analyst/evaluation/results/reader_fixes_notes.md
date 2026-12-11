- **Better, CI excludes 0:** citation coverage (+3.9 pp) and cost (−$0.0064 per report), both from the Writer no
  longer retrying on drift.
- **Within noise:** completeness +1.9 pp, from 19.1 to 20.8 facts per report. The Reader prompt change raised facts
  per call from 1.7 to 2.0, which is not enough to close the gap to `main` (2.4).
- **Fact-wording check:** 0.7 facts per report (about 3%) had their wording replaced by their quote.
- **Drift without the retry:** 21.2% of cited sentences are flagged (10.1% with the retry). The drift false-alarm study
  shows what those flags are worth.
