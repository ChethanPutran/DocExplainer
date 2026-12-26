"""Cards and comparisons (docs/design/d15-compare-papers.md)."""
from __future__ import annotations

import time
import uuid
from typing import Callable, Dict, List, Mapping, Optional, Sequence

from ..common.ports import JsonLLM, LLMFormatError
from .cards import COLUMNS, PROMPT_VERSION, SYSTEM, PaperText, clean_column, prompt, read
from .models import BY_READER, Cell, Comparison, Entry, Row, SynthesisError
from .store import SqliteSynthesisStore


class CardService:
    def __init__(self, store: SqliteSynthesisStore, llm: JsonLLM, paper: PaperText, *, max_paper_chars: int, clock: Callable[[], float] = time.time):
        self.store, self._llm, self._paper, self._limit, self._clock = store, llm, paper, max_paper_chars, clock

    # ------------------------------------------------------------------ cards
    def card(self, user_id: str, doc_id: str) -> Dict[str, Cell]:
        return self.store.card(user_id, doc_id)

    def missing(self, user_id: str, doc_id: str, columns: Sequence[str]) -> List[str]:
        known = self.store.card(user_id, doc_id)
        return [c for c in columns if c not in known]

    def read(self, user_id: str, doc_id: str, columns: Optional[Sequence[str]] = None, again: bool = False) -> Dict[str, Cell]:
        """The card, after reading the paper for the columns that are missing (``again``: for all of them but those the reader wrote): one
        request, or none."""
        wanted = self._columns(columns if columns else COLUMNS)
        known = self.store.card(user_id, doc_id)
        ask = [c for c in wanted if c not in known or (again and known[c].state != BY_READER)]
        if ask:
            passages = self._paper.passages(doc_id)
            if not passages:
                raise SynthesisError("processing_failed", "This document has no text to read.")
            cells = read(self._llm.ask_json(SYSTEM, prompt(passages, ask, self._limit)), ask, passages)
            if not cells:
                raise LLMFormatError("The model answered with nothing that can be put into the table. Try again, or choose another model.")
            for cell in cells.values():
                cell.at = self._clock()
            self.store.put(user_id, doc_id, cells, unless=BY_READER)
        return self.store.card(user_id, doc_id)

    def change(self, user_id: str, doc_id: str, changes: Mapping[str, Optional[str]]) -> Dict[str, Cell]:
        """What the reader writes; empty or None takes it away, and the paper can be read for that column again."""
        for name, text in changes.items():
            [column] = self._columns([name])
            text = (text or "").strip()
            if text:
                self.store.put(user_id, doc_id, {column: Cell(BY_READER, [Entry(text, BY_READER)], 0, "", self._clock())})
            else:
                self.store.remove(user_id, doc_id, column)
        return self.store.card(user_id, doc_id)

    @staticmethod
    def _columns(names: Sequence[str]) -> List[str]:
        columns = list(dict.fromkeys(clean_column(n) for n in names))
        if not columns or not all(columns):
            raise SynthesisError("invalid_params", "A column needs a name or a question.")
        return columns

    @staticmethod
    def outdated(cell: Cell) -> bool:
        return 0 < cell.version < PROMPT_VERSION

    # ------------------------------------------------------------------ comparisons
    def comparisons(self, user_id: str) -> List[Comparison]:
        return self.store.comparisons(user_id)

    def comparison(self, user_id: str, comparison_id: str) -> Comparison:
        found = self.store.comparison(user_id, comparison_id)
        if found is None:
            raise SynthesisError("comparison_not_found", "This comparison does not exist (any more).")
        return found

    def save(self, user_id: str, name: Optional[str] = None, rows: Optional[Sequence[Row]] = None, columns: Optional[Sequence[str]] = None,
             collection_id: Optional[str] = None, comparison_id: str = "") -> Comparison:
        """A new one, or (``comparison_id``) the changes of an old one; None = as it was."""
        now = self._clock()
        c = self.comparison(user_id, comparison_id) if comparison_id else Comparison(uuid.uuid4().hex, "", columns=list(COLUMNS), created_at=now)
        if name is not None:
            c.name = " ".join(name.split())
        if rows is not None:
            seen: Dict[str, Row] = {}
            for r in rows:
                seen.setdefault(r.doc_id or f"paper:{r.paper_id}", r)
            c.rows = list(seen.values())
        if columns is not None:
            c.columns = self._columns(columns)
        if collection_id is not None:
            c.collection_id = collection_id
        if not c.name:
            raise SynthesisError("invalid_params", "Give the comparison a name.")
        if not c.rows:
            raise SynthesisError("invalid_params", "Choose at least one paper.")
        c.updated_at = now
        self.store.save(user_id, c)
        return c

    def delete(self, user_id: str, comparison_id: str) -> None:
        """The cards stay."""
        self.comparison(user_id, comparison_id)
        self.store.delete(user_id, comparison_id)

    def forget_document(self, doc_id: str) -> None:
        self.store.delete_document(doc_id)
