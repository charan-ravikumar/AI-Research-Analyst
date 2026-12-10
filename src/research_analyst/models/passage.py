from __future__ import annotations

import hashlib

from pydantic import BaseModel


class Passage(BaseModel):
    """One contiguous piece of a source's text that the Reader is shown and must quote from.

    ``offset`` is the character position of the passage's first paragraph in the extracted page (or paper / abstract /
    snippet) text, ``heading`` the nearest heading-like line above it ("" when none).  ``id`` is stable for a given
    url + offset, so the same passage gets the same id across runs."""

    id: str
    url: str
    offset: int = 0
    heading: str = ""
    text: str

    @classmethod
    def make(cls, url: str, offset: int, text: str, heading: str = "") -> Passage:
        return cls(id=passage_id(url, offset), url=url, offset=offset, heading=heading, text=text)


def passage_id(url: str, offset: int) -> str:
    return f"{hashlib.sha1(url.strip().encode('utf-8'), usedforsecurity=False).hexdigest()[:6]}:{offset}"
