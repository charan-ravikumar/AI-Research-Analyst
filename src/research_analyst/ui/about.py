"""Static content for the in-app About tab and the example questions."""

SAMPLE_QUESTIONS = [
    "What are the main applications and risks of large language models in healthcare?",
    "How close are solid-state batteries to commercial electric vehicles, and what challenges remain?",
    "What is the current state of CRISPR-based gene therapies in clinical use?",
    "What does the evidence say about the effect of remote work on productivity?",
    "What progress has been made in quantum error correction and what limits scaling?",
]

ABOUT_MD = """
### What is this?
**An AI research assistant that turns a question into a cited report.** You type a topic; it breaks it into
sub-questions (you can edit them), searches the web and arXiv, reads the sources, writes each section from the
evidence it found, and assembles a report where every claim points to a numbered source.

### What can I use it for?
- A fast, **sourced first draft** on a topic you're new to (technology, health, science, policy, business)
- **Mapping a question** into sub-questions and spotting what is *not* well covered
- Collecting a **starting reading list** with links, including arXiv papers for technical topics

It is a research *aid*, not an authority. Always open the cited sources before relying on a claim.

### How it works
1. **Plan** — an LLM splits your question into 4–5 sub-questions; you review and edit them.
2. **Search** — each sub-question is searched in parallel (two phrasings; arXiv for technical topics).
   Results are ranked by relevance and a source-quality prior, and the best pages are fetched (full PDF text
   for the top arXiv papers).
3. **Read** — facts are extracted from the best passages. Each fact must carry a verbatim quote from its passage;
   code checks the quote really appears there and drops the fact if not.
4. **Write** — each section cites its facts inline; the final report's reference list is built by code
   from the sources actually cited, and any citation the model invented is removed.
5. **Check** — automated checks count uncited and weakly-supported sentences and measure citation drift
   (a sentence citing a source that does not back it). An LLM judge then checks each cited claim against the
   text of its sources. An optional critic/reviser loop can be switched on (off by default: in a 3-query
   comparison it added citations but cost ~75% more and did not improve faithfulness).

### Built with
Python · LangGraph (parallel fan-out per sub-question, human approval step) · Gemini models only (a fast model for
most steps, a stronger one for the final report; native function calling and schema-constrained outputs), served by
the Gemini API or Snowflake Cortex, with failover to Cortex when the Gemini API fails · Claude as the grounding judge ·
DuckDuckGo + arXiv · trafilatura + pypdf + BM25 for page text · Streamlit ·
Langfuse tracing · pytest/mypy/ruff in CI. Source: github.com/charan-ravikumar/Multi-Agent-AI-Research-Analyst

### Good to know
- A run usually takes **1–2 minutes**; on free-tier model keys, rate limits can stretch it to 3–6 minutes.
- Answers are only as good as what the search finds. No paywalled or login-only pages; PDFs are read only for
  the top arXiv papers.
- The citation counts are mechanical (markers present); the per-claim verdicts come from an LLM judge that reads only the gathered passages. Both are triage signals, not proof of truth.
"""
