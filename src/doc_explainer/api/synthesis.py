"""Cards of papers and comparisons (docs/design/d15-compare-papers.md): who owns what, who pays, and what the documents are now."""
from __future__ import annotations

import re
from dataclasses import asdict
from typing import Any, Callable, Dict, List, Optional, Sequence

from doc_explainer.core.synthesis import COLUMNS, Cell, Comparison, Row, as_csv, as_markdown
from doc_explainer.core.usage import charged_to

from .errors import ServiceError
from .schemas import (CardBody, CardOut, CellOut, ComparisonBody, ComparisonChanges, ComparisonFile, ComparisonInfo, ComparisonList, ComparisonOut,
                      ComparisonRow, MissingCells, PaperRef)

READY, NOT_OPENED, DELETED = "ready", "not_opened", "deleted"
_NOTES = {NOT_OPENED: "Not opened yet", DELETED: "Document deleted"}


class SynthesisApi:
    def __init__(self, system: Any, owned: Callable[[str, str], dict], documents: Callable[[str], List[dict]], guard: Callable):
        self._sys, self._owned, self._documents, self._guard = system, owned, documents, guard

    @property
    def _cards(self):
        return self._sys.cards

    def _cell(self, cell: Cell) -> CellOut:
        return CellOut(**asdict(cell), outdated=self._cards.outdated(cell))

    def _card(self, doc_id: str, cells: Dict[str, Cell]) -> CardOut:
        return CardOut(doc_id=doc_id, cells={name: self._cell(c) for name, c in cells.items()})

    # ------------------------------------------------------------------ cards
    def card(self, user_id: str, doc_id: str) -> CardOut:
        self._owned(user_id, doc_id)
        return self._card(doc_id, self._cards.card(user_id, doc_id))

    def read_card(self, user_id: str, doc_id: str, body: CardBody) -> CardOut:
        self._owned(user_id, doc_id)
        with charged_to(user_id, "synthesis", doc_id):
            return self._card(doc_id, self._guard(lambda: self._cards.read(user_id, doc_id, body.columns, body.again)))

    def change_card(self, user_id: str, doc_id: str, changes: Dict[str, Optional[str]]) -> CardOut:
        self._owned(user_id, doc_id)
        return self._card(doc_id, self._guard(lambda: self._cards.change(user_id, doc_id, changes)))

    # ------------------------------------------------------------------ comparisons
    def _rows(self, user_id: str, papers: Sequence[PaperRef]) -> List[Row]:
        known = {p["id"]: p for p in self._guard(lambda: self._sys.research.papers(user_id))}
        rows = []
        for ref in papers:
            if ref.paper_id:
                paper = known.get(ref.paper_id)
                if paper is None:
                    raise ServiceError("paper_not_found", "One of the papers does not exist (any more).")
                rows.append(Row(paper["doc_id"], paper["id"], paper["title"]))
            elif ref.doc_id:
                rec = self._owned(user_id, ref.doc_id)
                rows.append(Row(ref.doc_id, "", rec.get("title") or rec.get("filename", "")))
            else:
                raise ServiceError("invalid_params", "Name each paper by paper_id or doc_id.")
        return rows

    def _collection(self, user_id: str, collection_id: Optional[str]) -> Optional[str]:
        if collection_id and collection_id not in {c["id"] for c in self._guard(lambda: self._sys.research.collections(user_id))}:
            raise ServiceError("collection_not_found", "This collection does not exist (any more).")
        return collection_id

    @staticmethod
    def _info(c: Comparison) -> dict:
        return dict(id=c.id, name=c.name, collection_id=c.collection_id, papers=len(c.rows), created_at=c.created_at, updated_at=c.updated_at)

    def comparisons(self, user_id: str) -> ComparisonList:
        return ComparisonList(comparisons=[ComparisonInfo(**self._info(c)) for c in self._cards.comparisons(user_id)])

    def create(self, user_id: str, body: ComparisonBody) -> ComparisonOut:
        rows, collection = self._rows(user_id, body.papers), self._collection(user_id, body.collection_id) or ""
        return self._view(user_id, self._guard(lambda: self._cards.save(user_id, body.name, rows, body.columns or list(COLUMNS), collection)))

    def comparison(self, user_id: str, comparison_id: str) -> ComparisonOut:
        return self._view(user_id, self._guard(lambda: self._cards.comparison(user_id, comparison_id)))

    def update(self, user_id: str, comparison_id: str, body: ComparisonChanges) -> ComparisonOut:
        self._guard(lambda: self._cards.comparison(user_id, comparison_id))
        rows = None if body.papers is None else self._changed_rows(user_id, comparison_id, body.papers)
        return self._view(user_id, self._guard(lambda: self._cards.save(user_id, body.name, rows, body.columns, comparison_id=comparison_id)))

    def _changed_rows(self, user_id: str, comparison_id: str, papers: Sequence[PaperRef]) -> List[Row]:
        """Rows that were in it may stay, also when their document is gone."""
        before = {(r.paper_id, r.doc_id): r for r in self._cards.comparison(user_id, comparison_id).rows}
        by_paper = {r.paper_id: r for r in before.values() if r.paper_id}
        rows = []
        for ref in papers:
            old = before.get(("", ref.doc_id)) if not ref.paper_id else by_paper.get(ref.paper_id)
            try:
                rows += self._rows(user_id, [ref])
            except ServiceError:
                if old is None:
                    raise
                rows.append(old)
        return rows

    def delete(self, user_id: str, comparison_id: str) -> None:
        self._guard(lambda: self._cards.delete(user_id, comparison_id))

    def _current(self, user_id: str, c: Comparison) -> List[tuple]:
        """(row, state, cells) as things are now: a paper may have been opened since, a document deleted."""
        documents = {d["doc_id"]: d for d in self._documents(user_id)}
        papers = {p["id"]: p for p in self._guard(lambda: self._sys.research.papers(user_id))}
        out = []
        for r in c.rows:
            doc_id = r.doc_id if r.doc_id in documents else papers.get(r.paper_id, {}).get("doc_id", "")
            title = papers.get(r.paper_id, {}).get("title") or documents.get(doc_id, {}).get("title") or r.title
            if doc_id in documents:
                out.append((Row(doc_id, r.paper_id, title), READY, self._cards.card(user_id, doc_id)))
            else:
                out.append((Row("", r.paper_id, title), DELETED if r.doc_id else NOT_OPENED, {}))
        return out

    def _view(self, user_id: str, c: Comparison) -> ComparisonOut:
        rows, missing = [], []
        for row, state, cells in self._current(user_id, c):
            rows.append(ComparisonRow(doc_id=row.doc_id, paper_id=row.paper_id, title=row.title, state=state,
                                      cells={name: self._cell(cells.get(name, Cell())) for name in c.columns} if state == READY else {}))
            absent = [name for name in c.columns if name not in cells] if state == READY else []
            if absent:
                missing.append(MissingCells(doc_id=row.doc_id, columns=absent))
        return ComparisonOut(**{**self._info(c), "papers": len(rows)}, columns=c.columns, rows=rows, missing=missing,
                             request_cost=self._sys.usage.usual_cost(user_id, "synthesis") if missing else None)

    def export(self, user_id: str, comparison_id: str, kind: str) -> ComparisonFile:
        c = self._guard(lambda: self._cards.comparison(user_id, comparison_id))
        rows = [(row.title, _NOTES.get(state, ""), cells) for row, state, cells in self._current(user_id, c)]
        name = re.sub(r"[^\w\- ]+", "", c.name).strip()[:80] or "comparison"
        return ComparisonFile(filename=f"{name}.{kind}", text=as_csv(c.columns, rows) if kind == "csv" else as_markdown(c.name, c.columns, rows))
