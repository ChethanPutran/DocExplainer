"""Search everything (docs/design/d17-search-everything.md): titles, texts, notes and conversations of one reader. No model."""
from __future__ import annotations

from typing import Any, Callable, Dict, List

from doc_explainer.core.search import Hit

from .errors import ServiceError
from .schemas import SearchBody, SearchGroup, SearchHit, SearchOut

TITLES, TEXT, NOTES, CONVERSATIONS = "titles", "text", "notes", "conversations"
KINDS = {TEXT: ("text",), NOTES: ("note",), CONVERSATIONS: ("question", "answer")}


class SearchApi:
    def __init__(self, system: Any, owned: Callable[[str, str], dict], documents: Callable[[str], List[dict]], guard: Callable,
                 scopes: Callable[[str], Dict[str, str]]):
        self._sys, self._owned, self._documents, self._guard, self._scopes = system, owned, documents, guard, scopes

    def search(self, user_id: str, body: SearchBody) -> SearchOut:
        query = body.q
        if not query.strip():
            raise ServiceError("invalid_params", "Type a word to search for.")
        wanted = [k for k in (body.kinds or "").split(",") if k] or [TITLES, *KINDS]
        if unknown := [k for k in wanted if k != TITLES and k not in KINDS]:
            raise ServiceError("invalid_params", f"There is no kind {unknown[0]!r}. There are: {', '.join([TITLES, *KINDS])}.")
        papers = self._guard(lambda: self._sys.research.papers(user_id, body.collection_id or None))
        records = {r["doc_id"]: r for r in self._documents(user_id)}
        if body.doc_id:
            self._owned(user_id, body.doc_id)
            records = {body.doc_id: records[body.doc_id]}
        if body.collection_id:
            inside = {p["doc_id"] for p in papers}
            records = {d: r for d, r in records.items() if d in inside}
        titles = {d: r.get("title") or r.get("filename", "") for d, r in records.items()}
        scopes: Dict[str, str] = {}
        if not body.doc_id:                                         # conversations about a collection or the library
            scopes = {s: name for s, name in self._guard(lambda: self._scopes(user_id)).items()
                      if not body.collection_id or s.endswith(":" + body.collection_id)}
        locked = {d: records[d].get("indexed_pages", 0) for d in (body.interactive or "").split(",") if d in records}
        groups = []
        for kind in wanted:
            if kind == TITLES:
                groups.append(self._titles(query, titles, [p for p in papers if not body.doc_id or p["doc_id"] == body.doc_id], body.limit))
            else:
                hits, more = self._sys.search.search(user_id, [*titles, *(scopes if kind != TEXT else ())], query, KINDS[kind], body.limit)
                groups.append(SearchGroup(kind=kind, more=more, hits=[self._hit(h, {**titles, **scopes}, locked) for h in hits]))
        return SearchOut(groups=groups, complete=not self._sys.search.busy)

    def _titles(self, query: str, titles: Dict[str, str], papers: List[dict], limit: int) -> SearchGroup:
        """Looked up as they are now: they are few, and they change."""
        of: Dict[str, dict] = {p["doc_id"]: p for p in papers if p["doc_id"]}
        rows = [(d, of.get(d, {}).get("id", ""), t, of.get(d, {}).get("authors", "")) for d, t in titles.items()]
        rows += [("", p["id"], p["title"], p["authors"]) for p in papers if p["doc_id"] not in titles]
        texts = [f"{title} - {authors}" if authors else title for _, _, title, authors in rows]
        found = self._sys.search.index.among(query, texts)
        return SearchGroup(kind=TITLES, more=len(found) > limit, hits=[
            SearchHit(kind="title", doc_id=rows[i][0], paper_id=rows[i][1], title=rows[i][2], snippet=texts[i], marks=marks) for i, marks in found[:limit]])

    @staticmethod
    def _hit(h: Hit, titles: Dict[str, str], locked: Dict[str, int]) -> SearchHit:
        e = h.entry
        out = dict(kind=e.kind, doc_id=e.doc_id, title=titles[e.doc_id], page=e.page, at=e.at or None)
        if e.kind == "text" and e.doc_id in locked and (e.page or 1) > locked[e.doc_id]:
            return SearchHit(**out, locked=True)                    # neither its text nor its heading: the reader is not there yet
        return SearchHit(**out, section=e.section, snippet=h.snippet, marks=h.marks, ref=e.ref if e.parent else "", session_id=e.parent,
                         passage=e.text if e.kind == "text" else "")
