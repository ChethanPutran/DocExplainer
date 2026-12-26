"""What a card and a comparison are made of."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

STATED = "stated"                   # its quote is in the paper
UNCONFIRMED = "unconfirmed"         # a value whose quote was not found
NOT_STATED = "not_stated"           # the paper does not say: an answer
BY_READER = "by_reader"             # the reader wrote it; never overwritten by a reading
UNREAD = "unread"                   # nobody has looked yet


class SynthesisError(Exception):
    """``code`` is one of the API's error codes."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


@dataclass
class Entry:
    value: str
    state: str
    quote: str = ""
    page: int = 0                   # 0 = no place
    section: str = ""
    passage: str = ""               # the paragraph with the quote


@dataclass
class Cell:
    """One column of a card."""
    state: str = UNREAD             # of an answer with entries: ``unconfirmed`` if one of them is, else ``stated``
    entries: List[Entry] = field(default_factory=list)
    version: int = 0                # of the prompt; 0 = written by the reader
    model: str = ""
    at: float = 0.0


@dataclass
class Row:
    """A paper of a comparison. ``title`` is kept, so that the row can still be named when the document is gone."""
    doc_id: str = ""                # empty: never opened
    paper_id: str = ""              # empty: a document that is not among the reader's papers
    title: str = ""


@dataclass
class Comparison:
    id: str
    name: str
    collection_id: str = ""
    rows: List[Row] = field(default_factory=list)
    columns: List[str] = field(default_factory=list)
    created_at: float = 0.0
    updated_at: float = 0.0
