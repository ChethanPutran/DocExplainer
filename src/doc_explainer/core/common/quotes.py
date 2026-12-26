"""Is a quote a model gave really in the document? It may misquote or invent one, so each is looked for, comparing letters and digits only
(as the viewers do, ``passage.py``)."""
from __future__ import annotations

import bisect
import unicodedata
from typing import Any, Optional, Protocol, Sequence

MIN_QUOTE = 12              # letters and digits: anything shorter would be found by chance
_ENDS = 30                  # a long quote is also found by its beginning and end (a page break or an equation inside it)


class HasPageAndText(Protocol):
    page: int
    text: str


def normalize(text: str) -> str:
    """NFKC: PDFs have one sign for "fi" and others for letters in formulas; a model writes plain letters."""
    return "".join(ch for ch in unicodedata.normalize("NFKC", text).lower() if ch.isalnum())


class Finder:
    """Finds a quote in the paper, comparing letters and digits only."""

    def __init__(self, passages: Sequence[HasPageAndText]):
        parts, self._starts, self._passages, at = [], [], [], 0
        for p in passages:
            text = normalize(p.text)
            if not text:
                continue
            parts.append(text)
            self._starts.append(at)
            self._passages.append(p)
            at += len(text)
        self._text = "".join(parts)

    def _at(self, offset: int) -> Any:
        return self._passages[bisect.bisect_right(self._starts, offset) - 1]

    def find(self, quote: str) -> Optional[int]:
        """The page the quote is on, or None."""
        passage = self.locate(quote)
        return None if passage is None else passage.page

    def locate(self, quote: str) -> Optional[Any]:
        """The passage in which the quote begins, or None."""
        q = normalize(quote)
        if len(q) < MIN_QUOTE or not self._text:
            return None
        at = self._text.find(q)
        if at >= 0:
            return self._at(at)
        if len(q) >= 2 * _ENDS:
            head, tail = q[:_ENDS], q[-_ENDS:]
            at = self._text.find(head)
            while at >= 0:
                end = self._text.find(tail, at + _ENDS)
                if end < 0:
                    break
                if end - at <= 2 * len(q):
                    return self._at(at)
                at = self._text.find(head, at + 1)
        return None
