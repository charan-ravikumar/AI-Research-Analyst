from __future__ import annotations

from pydantic import BaseModel, Field, field_validator

from research_analyst.models.passage import Passage


class SearchResult(BaseModel):
    """
    A single result returned by the Searcher agent.
    ``passages`` are the fetched page's (or paper's) best passages for the sub-question, each with its offset and
    heading; empty when the page was unreachable or fetching was skipped.  ``full_text`` is only the arXiv abstract
    (or text from older saved runs); it is no longer a joined copy of the passages.
    """

    sub_question: str           # which sub-question this result addresses
    url: str
    title: str
    snippet: str                # search-engine summary blurb
    full_text: str = ""         # arXiv abstract; legacy runs: joined page passages
    passages: list[Passage] = Field(default_factory=list)   # fetched page / paper passages, page order
    source_type: str = "web"    # "web" | "arxiv" | "semantic_scholar"
    quality: float = 0.0        # heuristic source quality 0..1 (tools/sources.py); 0 = not scored

    def reader_passages(self) -> list[Passage]:
        """What the Reader quotes from: the fetched passages, else the abstract / legacy text, else the snippet."""
        if self.passages:
            return list(self.passages)
        if self.full_text.strip():
            return [Passage.make(self.url, 0, self.full_text.strip(), "abstract" if self.source_type == "arxiv" else "")]
        if self.snippet.strip():
            return [Passage.make(self.url, 0, self.snippet.strip(), "search snippet")]
        return []

    def evidence_text(self) -> str:
        """All of this source's evidence as one display string (passages joined in page order)."""
        return "\n…\n".join(p.text for p in self.reader_passages())

    @field_validator("source_type")
    @classmethod
    def valid_source_type(cls, v: str) -> str:
        allowed = {"web", "arxiv", "semantic_scholar"}
        if v not in allowed:
            raise ValueError(f"source_type must be one of {allowed}")
        return v
