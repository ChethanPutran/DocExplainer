"""References in and out of the reader's list of papers (docs/design/d16-literature-review.md, section 5)."""
from __future__ import annotations

import uuid
from typing import Any, Dict, List, Optional, Sequence

from . import bibtex
from .models import Paper, ResearchError
from .service import ResearchService, clean_doi, title_key

MOST_ENTRIES = 5000
_FILLS = ("authors", "year", "arxiv_id", "doi", "url")


class _OnlyLooking(Exception):
    """Rolls back what a dry run wrote."""


class References:
    def __init__(self, research: ResearchService):
        self._research, self.store = research, research.store

    # ------------------------------------------------------------------ in
    def load(self, user_id: str, text: str, collection_id: str = "", dry_run: bool = True) -> Dict[str, Any]:
        """The papers of a BibTeX file: new ones are added, of known ones only empty fields are filled. ``dry_run`` says what would happen."""
        entries, problems = bibtex.read(text)
        if len(entries) > MOST_ENTRIES:
            raise ResearchError("invalid_params", f"This file has {len(entries)} references. The most in one file is {MOST_ENTRIES}.")
        shown: List[Dict[str, Any]] = [{"line": p.line, "key": "", "title": "", "state": "unreadable", "problem": p.why} for p in problems]
        try:
            with self.store.transaction():
                ids = self._put(user_id, entries, shown)
                if collection_id:
                    there = self._research.collection_papers(user_id, collection_id)
                    self.store.set_members(user_id, collection_id, list(dict.fromkeys([*there, *ids])))
                if dry_run:
                    raise _OnlyLooking()
        except _OnlyLooking:
            for item in shown:
                if item["state"] == "new":
                    item["paper_id"] = ""                    # nobody will find it
        shown.sort(key=lambda i: i["line"])
        return {"entries": shown, "saved": not dry_run}

    def _put(self, user_id: str, entries: Sequence[bibtex.Entry], shown: List[Dict[str, Any]]) -> List[str]:
        by: Dict[str, Dict[str, List[Paper]]] = {"arxiv_id": {}, "doi": {}, "title": {}}

        def index(p: Paper) -> None:
            for name, value in (("arxiv_id", p.arxiv_id), ("doi", p.doi), ("title", title_key(p.title))):
                if value and p not in by[name].setdefault(value, []):
                    by[name][value].append(p)
        for p in self.store.papers(user_id):
            index(p)
        kept, ids = self.store.bibliography(user_id), []
        taken = {row.key: paper_id for paper_id, row in kept.items()}
        for e in entries:
            found = bibtex.paper_of(e)
            found["doi"] = clean_doi(found["doi"])[:200]
            item = {"line": e.line, "key": e.key, "title": found["title"], "authors": found["authors"], "year": found["year"], "state": "new", "problem": ""}
            shown.append(item)
            if not found["title"]:
                item.update(state="unreadable", problem="it has no title")
                continue
            near = [p for name in by for p in by[name].get(title_key(found["title"]) if name == "title" else found[name], ())]
            paper = self._research.same_paper(near, found["arxiv_id"], found["doi"], found["title"])
            new = paper is None
            if new:
                paper = Paper(id=uuid.uuid4().hex, title=found["title"], created_at=self._research.clock())
                self.store.add_paper(user_id, paper)
            filled = []
            for name in _FILLS:
                value = found[name]
                if value and not getattr(paper, name) and not (name in by and by[name].get(value)):        # (another paper may have this id)
                    setattr(paper, name, value)
                    filled.append(name)
            if not paper.url and paper.arxiv_id:
                paper.url = f"https://arxiv.org/abs/{paper.arxiv_id}"
            self.store.save_paper(user_id, paper)
            index(paper)
            row = kept.get(paper.id)
            if row is None or not row.fields:
                # a key that was given out already is in the reader's own text: it stays
                key = row.key if row else bibtex.free_key(e.key, taken) if e.key else bibtex.make_key(vars(paper), taken)
                row = bibtex.Entry(key, e.type, dict(e.fields))
            else:
                row = bibtex.Entry(row.key, row.type, {**e.fields, **row.fields})
            kept[paper.id], taken[row.key] = row, paper.id
            self.store.put_bibliography(user_id, paper.id, row)
            item.update(state="new" if new else "known", paper_id=paper.id, filled=[] if new else filled)
            ids.append(paper.id)
        return ids

    # ------------------------------------------------------------------ out
    def entries(self, user_id: str, paper_ids: Sequence[str]) -> Dict[str, bibtex.Entry]:
        """The reference of each paper. A key is made when it is first needed, and then kept for good."""
        out: Dict[str, bibtex.Entry] = {}
        with self.store.transaction():
            papers = {p.id: p for p in self.store.papers(user_id)}
            kept = self.store.bibliography(user_id)
            taken = {row.key for row in kept.values()}
            for i in paper_ids:
                if i not in papers:
                    raise ResearchError("paper_not_found", f"Paper {i!r} not found.")
                row, known = kept.get(i), vars(papers[i])
                if row is None:
                    row = bibtex.Entry(bibtex.make_key(known, taken), "", {})
                    taken.add(row.key)
                    self.store.put_bibliography(user_id, i, row)
                kind, fields = bibtex.fields_of(known)
                if row.fields:                                          # as it came; only what it lacks is added
                    says = bibtex.paper_of(row)
                    fields = {**row.fields, **{n: v for n, v in fields.items() if n not in row.fields and not (
                        (n == "year" and says["year"]) or (n in ("eprint", "archiveprefix") and (says["arxiv_id"] or "eprint" in row.fields)))}}
                out[i] = bibtex.Entry(row.key, row.type or kind, fields)
        return out

    def export(self, user_id: str, collection_id: str = "", paper_ids: Optional[Sequence[str]] = None) -> Dict[str, Any]:
        """A collection, the given papers, or all. ``incomplete``: what a reference of this type usually has and these do not; nothing is made up."""
        name = "references"
        if paper_ids is None and collection_id:
            paper_ids = self._research.collection_papers(user_id, collection_id)
            name = next(c.name for c in self.store.collections(user_id) if c.id == collection_id)
        elif paper_ids is None:
            paper_ids = [p.id for p in self.store.papers(user_id)]
        entries = self.entries(user_id, paper_ids)
        lacking = [{"paper_id": i, "key": e.key, "missing": gaps} for i, e in entries.items() if (gaps := bibtex.missing(e.type, e.fields))]
        safe = "".join(c for c in name if c.isalnum() or c in " -_").strip()[:80] or "references"
        return {"filename": f"{safe}.bib", "text": bibtex.write(list(entries.values())), "count": len(entries), "incomplete": lacking}
