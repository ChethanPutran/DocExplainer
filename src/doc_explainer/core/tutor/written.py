"""An answer as the model writes it: the text without its markers and without the questions at its end."""
from __future__ import annotations

from typing import Iterator, List, Optional, Tuple

from ..common.ports import TextLLM
from . import prompts
from .citations import MarkerFilter
from .splitter import FollowUpSplitter

SHORT_QUESTION = 8              # words; "tell me more" says nothing about what to search for


class Written:
    """``events()`` first; the rest is there when it has ended."""

    def __init__(self, llm: TextLLM, system: str, user: str, image: Optional[str] = None):
        self._llm, self._system, self._user, self._image = llm, system, user, image
        self.text = ""
        self.follow_ups: List[str] = []
        self.found: List[Tuple[int, int]] = []          # (position in ``text``, number of the passage)

    def events(self) -> Iterator[Tuple[str, object]]:
        splitter, markers, body = FollowUpSplitter(prompts.FOLLOW_UP_MARK), MarkerFilter(), ""

        def written() -> Iterator[str]:
            for piece in self._llm.stream_text(self._system, self._user, **({"image": self._image} if self._image else {})):
                yield from map(markers.feed, splitter.feed(piece))
            yield from map(markers.feed, splitter.finish_text())
            yield markers.finish()

        for out in filter(None, written()):
            if not body:
                yield ("status", "writing")
            body += out
            yield ("delta", out)
        if not body.strip():
            raise ValueError("The model's reply had no text.")
        before = len(body) - len(body.lstrip())                 # the text of the answer starts after it
        self.text, self.follow_ups = body.strip(), splitter.result()[1]
        self.found = [(max(0, at - before), n) for at, n in markers.found]
