"""Drafts of literature reviews (docs/design/d16-literature-review.md): what the papers are now, whose they are, and who pays."""
from __future__ import annotations

import re
from dataclasses import asdict
from typing import Any, Callable, Dict, List, Sequence

from doc_explainer.core.synthesis import COLUMNS, Paper, Review, Section, Source, check, label, review_markdown, review_tex
from doc_explainer.core.usage import charged_to

from .errors import ServiceError
from .schemas import (LiteratureReviewBody, LiteratureReviewChanges, LiteratureReviewFile, LiteratureReviewInfo, LiteratureReviewList, LiteratureReviewOut,
                      OutlineBody, ReviewMark, ReviewPaper, ReviewSection, ReviewSource, SectionText, WriteBody)


class ReviewsApi:
    def __init__(self, system: Any, documents: Callable[[str], List[dict]], guard: Callable):
        self._sys, self._documents, self._guard = system, documents, guard

    @property
    def _reviews(self):
        return self._sys.drafts

    # ------------------------------------------------------------------ the papers as they are now
    def _known(self, user_id: str) -> Dict[str, dict]:
        return {p["id"]: p for p in self._guard(lambda: self._sys.research.papers(user_id))}

    def _papers(self, user_id: str, review: Review) -> Dict[str, Paper]:
        known, documents = self._known(user_id), {d["doc_id"] for d in self._documents(user_id)}
        out = {}
        for ref in review.papers:
            p = known.get(ref["id"])
            if p is None:
                out[ref["id"]] = Paper(ref["id"], ref["title"], label("", 0, ref["title"]))
                continue
            doc_id = p["doc_id"] if p["doc_id"] in documents else ""
            cells = self._sys.cards.card(user_id, doc_id) if doc_id else {}
            order = [*COLUMNS, *(c for c in cells if c not in COLUMNS)]
            out[p["id"]] = Paper(p["id"], p["title"], label(p["authors"], p["year"], p["title"]), p["authors"], p["year"], doc_id,
                                 {c: cells[c] for c in order if c in cells})
        return out

    def _notes(self, user_id: str, doc_id: str) -> List[str]:
        """What the reader wrote in the conversations about a document. (The tutor's summaries are not the reader's.)"""
        chat = self._sys.chat
        return [n.text for s in chat.list_sessions(user_id, doc_id) for n in chat.store.notes(s.id) if n.kind == "note"] if doc_id else []

    # ------------------------------------------------------------------ what is shown
    def _section(self, s: Section, papers: Dict[str, Paper]) -> ReviewSection:
        def shown(sources: Sequence[Source]) -> List[ReviewSource]:
            return [ReviewSource(paper_id=x.paper_id, doc_id=papers[x.paper_id].doc_id if x.paper_id in papers else "",
                                 label=papers[x.paper_id].label if x.paper_id in papers else "a deleted paper",
                                 kind=x.kind, quote=x.quote, page=x.page, section=x.section, passage=x.passage) for x in sources]
        marks = [ReviewMark(**asdict(m), seen=m.id in s.seen) for m in check(s.text, s.sources, papers)]
        return ReviewSection(id=s.id, title=s.title, point=s.point, papers=s.papers, text=s.text, sources=shown(s.sources), marks=marks, edited=s.edited,
                             new_text=s.new_text, new_sources=shown(s.new_sources))

    def _view(self, user_id: str, review: Review) -> LiteratureReviewOut:
        papers, known = self._papers(user_id, review), self._known(user_id)

        def state(p: Paper) -> str:
            return "deleted" if p.paper_id not in known else "not_opened" if not p.doc_id else "read" if any(c in COLUMNS for c in p.cells) else "unread"
        return LiteratureReviewOut(
            **self._info(review), question=review.question, language=review.language, words=review.words, not_used=review.not_used,
            papers=[ReviewPaper(paper_id=p.paper_id, title=p.title, label=p.label, doc_id=p.doc_id, state=state(p), notes=len(self._notes(user_id, p.doc_id)))
                    for p in papers.values()],
            sections=[self._section(s, papers) for s in review.sections], request_cost=self._sys.usage.usual_cost(user_id, "synthesis"))

    @staticmethod
    def _info(r: Review) -> dict:
        return dict(id=r.id, name=r.name, collection_id=r.collection_id, created_at=r.created_at, updated_at=r.updated_at)

    # ------------------------------------------------------------------ reviews
    def reviews(self, user_id: str) -> LiteratureReviewList:
        return LiteratureReviewList(reviews=[LiteratureReviewInfo(**self._info(r)) for r in self._reviews.store.reviews(user_id)])

    def _refs(self, user_id: str, paper_ids: Sequence[str], before: Sequence[dict] = ()) -> List[dict]:
        known, there = self._known(user_id), {p["id"]: p for p in before}
        refs = [{"id": i, "title": known[i]["title"]} if i in known else there.get(i) for i in dict.fromkeys(paper_ids)]
        if None in refs:
            raise ServiceError("paper_not_found", "One of the papers does not exist (any more).")
        return refs

    def create(self, user_id: str, body: LiteratureReviewBody) -> LiteratureReviewOut:
        if body.collection_id:
            self._guard(lambda: self._sys.research.collection_papers(user_id, body.collection_id))
        papers = self._refs(user_id, body.paper_ids)
        return self._view(user_id, self._guard(lambda: self._reviews.save(
            user_id, papers=papers, name=body.name, collection_id=body.collection_id, question=body.question, language=body.language, words=body.words)))

    def review(self, user_id: str, review_id: str) -> LiteratureReviewOut:
        return self._view(user_id, self._guard(lambda: self._reviews.review(user_id, review_id)))

    def update(self, user_id: str, review_id: str, body: LiteratureReviewChanges) -> LiteratureReviewOut:
        before = self._guard(lambda: self._reviews.review(user_id, review_id))
        papers = None if body.paper_ids is None else self._refs(user_id, body.paper_ids, before.papers)
        sections = None if body.sections is None else [s.model_dump() for s in body.sections]
        return self._view(user_id, self._guard(lambda: self._reviews.save(
            user_id, review_id, papers, sections, name=body.name, question=body.question, language=body.language, words=body.words)))

    def delete(self, user_id: str, review_id: str) -> None:
        self._guard(lambda: self._reviews.delete(user_id, review_id))

    # ------------------------------------------------------------------ the model
    def outline(self, user_id: str, review_id: str, body: OutlineBody) -> LiteratureReviewOut:
        papers = self._papers(user_id, self._guard(lambda: self._reviews.review(user_id, review_id)))
        with charged_to(user_id, "synthesis"):
            return self._view(user_id, self._guard(lambda: self._reviews.outline(user_id, review_id, list(papers.values()), body.replace)))

    def write(self, user_id: str, review_id: str, section_id: str, body: WriteBody) -> LiteratureReviewOut:
        review = self._guard(lambda: self._reviews.review(user_id, review_id))
        wanted = set(self._guard(lambda: self._reviews.section(review, section_id)).papers)
        papers = {i: p for i, p in self._papers(user_id, review).items()}
        own = [o.model_dump() for o in body.own]
        if body.use_notes:
            own += [{"doc_id": p.doc_id, "note": text} for i, p in papers.items() if i in wanted for text in self._notes(user_id, p.doc_id)]
        with charged_to(user_id, "synthesis"):
            return self._view(user_id, self._guard(lambda: self._reviews.write(user_id, review_id, section_id, papers, own)))

    def change_section(self, user_id: str, review_id: str, section_id: str, body: SectionText) -> LiteratureReviewOut:
        return self._view(user_id, self._guard(lambda: self._reviews.change(user_id, review_id, section_id, body.text, body.take_new, body.seen)))

    # ------------------------------------------------------------------ out
    def export(self, user_id: str, review_id: str, kind: str, name: str = "") -> LiteratureReviewFile:
        review = self._guard(lambda: self._reviews.review(user_id, review_id))
        papers, known = self._papers(user_id, review), self._known(user_id)
        used = list(dict.fromkeys(s.paper_id for x in review.sections for s in x.sources if s.paper_id in known))
        bib = self._guard(lambda: self._sys.references.export(user_id, paper_ids=used))
        keys = {i: e.key for i, e in self._guard(lambda: self._sys.references.entries(user_id, used)).items()}
        marks = {s.id: check(s.text, s.sources, papers) for s in review.sections}
        base = re.sub(r"[^A-Za-z0-9_\-]+", "-", name or review.name).strip("-") or "review"         # LaTeX has to find the file by this name
        text = (review_tex if kind == "tex" else review_markdown)(review, marks, keys, f"{base}.bib")
        return LiteratureReviewFile(filename=f"{base}.{kind}", text=text, bib_filename=f"{base}.bib", bib=bib["text"], incomplete=bib["incomplete"],
                                    open_marks=sum(m.id not in s.seen for s in review.sections for m in marks[s.id]))
