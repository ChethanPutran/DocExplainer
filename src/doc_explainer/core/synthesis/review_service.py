"""The steps of a review: outline, sections, and what the reader does with them. Which papers there are now is given by the caller."""
from __future__ import annotations

import threading
import time
import uuid
from typing import Any, Callable, Mapping, Optional, Protocol, Sequence

from ..common.ports import JsonLLM, LLMFormatError, TextLLM
from . import review as r
from .models import SynthesisError
from .review_store import SqliteReviewStore


class Model(JsonLLM, TextLLM, Protocol):
    pass


class ReviewService:
    def __init__(self, store: SqliteReviewStore, llm: Model, clock: Callable[[], float] = time.time):
        self.store, self._llm, self._clock, self._lock = store, llm, clock, threading.RLock()

    def review(self, user_id: str, review_id: str) -> r.Review:
        found = self.store.review(user_id, review_id)
        if found is None:
            raise SynthesisError("review_not_found", "This review does not exist (any more).")
        return found

    @staticmethod
    def section(review: r.Review, section_id: str) -> r.Section:
        found = next((s for s in review.sections if s.id == section_id), None)
        if found is None:
            raise SynthesisError("review_not_found", "This section does not exist (any more).")
        return found

    # ------------------------------------------------------------------ the frame
    def save(self, user_id: str, review_id: str = "", papers: Optional[Sequence[Mapping[str, str]]] = None, sections: Optional[Sequence[Mapping[str, Any]]] = None,
             **fields: Any) -> r.Review:
        """A new review, or changes to one. ``sections`` ({id, title, point, papers}) replaces the outline: a known id keeps its text."""
        with self._lock:
            now = self._clock()
            review = self.review(user_id, review_id) if review_id else r.Review(uuid.uuid4().hex, "", created_at=now)
            for name, value in fields.items():
                if value is not None:
                    setattr(review, name, " ".join(value.split()) if isinstance(value, str) else value)
            if papers is not None:
                review.papers = [dict(p) for p in papers]
            chosen = [p["id"] for p in review.papers]
            if not review.name or not chosen:
                raise SynthesisError("invalid_params", "Give the review a name." if not review.name else "Choose at least one paper.")
            if sections is not None:
                there = {s.id: s for s in review.sections}
                review.sections = [self._framed(there.get(s.get("id") or ""), s) for s in sections]
            for s in review.sections:
                s.papers = [i for i in dict.fromkeys(s.papers) if i in chosen]
            if sections is not None or papers is not None:
                used, why = {i for s in review.sections for i in s.papers}, {n["paper_id"]: n["reason"] for n in review.not_used}
                review.not_used = [{"paper_id": i, "reason": why.get(i, "In no section.")} for i in chosen if i not in used] if review.sections else []
            review.updated_at = now
            self.store.save(user_id, review)
            return self.review(user_id, review.id)

    @staticmethod
    def _framed(before: Optional[r.Section], given: Mapping[str, Any]) -> r.Section:
        title = " ".join(given.get("title", "").split())
        if not title:
            raise SynthesisError("invalid_params", "Give every section a title.")
        s = before or r.Section(uuid.uuid4().hex, title)
        s.title, s.point, s.papers = title, " ".join(given.get("point", "").split()), list(given.get("papers", ()))
        return s

    def delete(self, user_id: str, review_id: str) -> None:
        self.review(user_id, review_id)
        self.store.delete(user_id, review_id)

    # ------------------------------------------------------------------ the model
    def outline(self, user_id: str, review_id: str, papers: Sequence[r.Paper], replace: bool = False) -> r.Review:
        """``papers``: all of the review. Those without a card are named as not used; nothing is said about a paper without its text."""
        review = self.review(user_id, review_id)
        if not replace and any(s.text or s.new_text for s in review.sections):
            raise SynthesisError("review_has_text", "A new outline takes the texts of this review away. Confirm that first.")
        known = [p for p in papers if p.cells]
        if not known:
            raise SynthesisError("invalid_params", "None of these papers has been read yet. Read the papers first.")
        sections, unused = r.read_outline(self._llm.ask_json(r.OUTLINE_SYSTEM, r.outline_prompt(review, known)), known)
        if not sections:
            raise LLMFormatError("The model gave no outline. Try again, or choose another model.")
        with self._lock:
            now = self.review(user_id, review_id)
            if not replace and any(s.text or s.new_text for s in now.sections):            # written while the model was thinking
                raise SynthesisError("review_has_text", "This review got a text meanwhile, so the new outline was not taken.")
            now.sections = [r.Section(uuid.uuid4().hex, s["title"], s["point"], s["papers"]) for s in sections]
            chosen = {p["id"] for p in now.papers}
            for s in now.sections:
                s.papers = [i for i in s.papers if i in chosen]
            now.not_used = [u for u in unused + [{"paper_id": p.paper_id, "reason": "Not read yet." if p.doc_id else "Not opened: there is no text of it."}
                                                 for p in papers if not p.cells] if u["paper_id"] in chosen]
            now.updated_at = self._clock()
            self.store.save(user_id, now)
            return self.review(user_id, review_id)

    def write(self, user_id: str, review_id: str, section_id: str, papers: Mapping[str, r.Paper], own: Sequence[Mapping[str, Any]] = ()) -> r.Review:
        """One request. A text that is there already stays: the new one waits beside it."""
        review = self.review(user_id, review_id)
        section = self.section(review, section_id)
        sources, lines = r.gather([papers[i] for i in section.papers if i in papers and papers[i].cells], own)
        if not sources:
            raise SynthesisError("invalid_params", "This section has no paper that has been read. Give it papers, or read them first.")
        text, used = r.read_section("".join(self._llm.stream_text(r.WRITE_SYSTEM, r.section_prompt(review, section, lines))), sources)
        if not text:
            raise LLMFormatError("The model wrote nothing. Try again, or choose another model.")
        with self._lock:
            section = self.section(self.review(user_id, review_id), section_id)
            if section.text:
                section.new_text, section.new_sources = text, used
            else:
                section.text, section.sources, section.edited, section.seen = text, used, False, []
            self.store.save_text(user_id, review_id, section, self._clock())
            return self.review(user_id, review_id)

    # ------------------------------------------------------------------ the reader
    def change(self, user_id: str, review_id: str, section_id: str, text: Optional[str] = None, take_new: Optional[bool] = None,
               seen: Sequence[str] = ()) -> r.Review:
        """``text``: the reader's version. ``take_new``: which of two texts stays. ``seen``: marks that need no more attention."""
        with self._lock:
            s = self.section(self.review(user_id, review_id), section_id)
            if text is not None:
                text = r.clean(text, len(s.sources))[:r.MAX_TEXT]
                s.edited = (s.edited or text != s.text) and bool(text)
                s.text = text
            if take_new is not None and s.new_text:
                if take_new:
                    s.text, s.sources, s.edited, s.seen = s.new_text, s.new_sources, False, []
                s.new_text, s.new_sources = "", []
            s.seen = list(dict.fromkeys([*s.seen, *seen]))[-500:]
            self.store.save_text(user_id, review_id, s, self._clock())
            return self.review(user_id, review_id)
