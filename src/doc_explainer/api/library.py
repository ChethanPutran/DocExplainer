"""Questions to a collection or to the whole library (docs/design/d11-ask-across-documents.md).

A conversation belongs to its scope: ``library``, or ``collection:<id>``. Which documents were ticked is kept with each question."""
from __future__ import annotations

from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

from doc_explainer.core.chat import Session
from doc_explainer.core.tutor import InScope
from doc_explainer.core.usage import Charge, charged_to, within

from .conversation import STAGE_TEXT, detail_out, export, in_one_piece, note_out, session_out
from .errors import ServiceError
from .schemas import (ChatResult, CitationOut, CoverageOut, ExplanationOut, ExportOut, LibraryChatBody, NoteOut, SessionDetail, SessionList,
                      SessionOut)

LIBRARY, COLLECTION = "library", "collection:"


class LibraryApi:
    def __init__(self, system: Any, owned: Callable[[str, str], dict], documents: Callable[[str], List[dict]], guard: Callable, translate: Callable):
        self._sys, self._owned, self._documents, self._guard, self._translate = system, owned, documents, guard, translate

    # ------------------------------------------------------------------ what a question is put to
    def _scope(self, user_id: str, collection_id: Optional[str]) -> str:
        if not collection_id:
            return LIBRARY
        self._guard(lambda: self._sys.research.papers(user_id, collection_id))         # raises for a collection that is not theirs
        return COLLECTION + collection_id

    def _cover(self, user_id: str, body: LibraryChatBody) -> Tuple[List[InScope], List[CoverageOut]]:
        """(the documents to search, what is said about each one that belongs to the question)."""
        papers = self._guard(lambda: self._sys.research.papers(user_id, body.collection_id or None))
        records = {r["doc_id"]: r for r in self._documents(user_id)}
        of = {p["doc_id"]: p for p in papers if p["doc_id"]}
        if body.doc_ids:
            for d in body.doc_ids:
                self._owned(user_id, d)
            if body.collection_id and (outside := [d for d in body.doc_ids if d not in of]):
                raise ServiceError("invalid_params", f"Document {outside[0]!r} is not in this collection.")
            wanted, papers = list(dict.fromkeys(body.doc_ids)), []
        else:
            wanted = [d for d in of if d in records] if body.collection_id else list(records)
        search, coverage = [], []
        for d in wanted:
            rec, paper = records[d], of.get(d, {})
            title = rec.get("title") or rec.get("filename", "")
            upto = self._sys.tracker.position(user_id, d) if body.only_read else None
            unread = body.only_read and upto is None
            if not unread:
                byline = ", ".join(x for x in (paper.get("authors", ""), str(paper.get("year") or "")) if x)
                search.append(InScope(d, title, byline, upto, self._part(rec, body.only_read)))
            coverage.append(CoverageOut(doc_id=d, paper_id=paper.get("id", ""), title=title, state="not_read" if unread else "searched",
                                        pages=rec.get("pages", 0), searched_pages=rec.get("indexed_pages", 0) or rec.get("pages", 0)))
        for p in papers:
            if p["doc_id"] not in records:
                coverage.append(CoverageOut(doc_id=p["doc_id"], paper_id=p["id"], title=p["title"], state="not_ready" if p["doc_id"] else "not_opened"))
        return search, coverage

    @staticmethod
    def _part(rec: dict, only_read: bool) -> str:
        if only_read:
            return "as far as the reader has read"
        done, pages = rec.get("indexed_pages", 0), rec.get("pages", 0)
        return ("page 1" if done == 1 else f"pages 1 to {done}") + f" of {pages}" if 0 < done < pages else ""

    @staticmethod
    def _why_not(coverage: List[CoverageOut], only_read: bool) -> str:
        if any(c.state == "not_read" for c in coverage):
            return "You have not read in any of these documents yet. Switch off \"Only what I have read\" to search all of them."
        if not coverage:
            return "There are no documents here yet. Open one, or add papers to the collection."
        return "None of these papers can be searched yet. Open one of them first: " + "; ".join(c.title for c in coverage[:3]) + "."

    # ------------------------------------------------------------------ the conversation
    def chat_stream(self, user_id: str, body: LibraryChatBody) -> Tuple[SessionOut, Iterator[dict]]:
        """The events of the document chat; "done" also has ``coverage``. Problems known before the question is kept are normal errors."""
        chat, scope = self._sys.chat, self._scope(user_id, body.collection_id)
        documents, coverage = self._cover(user_id, body)
        if not documents:
            raise ServiceError("nothing_to_search", self._why_not(coverage, body.only_read))
        session = self._guard(lambda: chat.open_session(user_id, scope, body.session_id))
        history = self._guard(lambda: chat.recent(session))
        self._guard(lambda: chat.record_question(session, body.text, "ask", {"doc_ids": body.doc_ids, "only_read": body.only_read}))
        missing = [c.title for c in coverage if c.state != "searched"]

        def events() -> Iterator[dict]:
            try:
                for kind, payload in self._sys.library_tutor.stream(user_id, body.text, documents, body.level.value if body.level else None,
                                                                    body.background, body.visualize, history, missing, body.language):
                    if kind == "status":
                        yield {"event": "status", "data": {"stage": payload, "text": "Looking through your documents" if payload == "searching"
                                                           else STAGE_TEXT.get(str(payload), str(payload))}}
                    elif kind == "delta":
                        yield {"event": "delta", "data": {"text": payload}}
                    else:
                        yield {"event": "done", "data": self._keep(session, payload, coverage).model_dump(mode="json")}
            except Exception as e:  # noqa: BLE001 - told to the client in-band: the HTTP status is already sent
                err = self._translate(e)
                yield {"event": "error", "data": {"code": err.code, "message": err.message}}
        return session_out(session), within(Charge(user_id, "library", "", session.id), events())

    def _keep(self, session: Session, answer, coverage: List[CoverageOut]) -> ChatResult:
        for c in coverage:
            if c.doc_id in answer.used:
                c.state = "used"
        out = ExplanationOut.model_validate(answer.explanation.model_dump(mode="json"))
        citations = [CitationOut(**vars(c)) for c in answer.citations]
        message = self._sys.chat.record_answer(session, answer.text, "ask", {
            "follow_ups": out.follow_up_questions, "level": answer.plan.level, "citations": [c.model_dump(mode="json") for c in citations],
            "coverage": [c.model_dump(mode="json") for c in coverage]})
        return ChatResult(text=answer.text, explanation=out, processing_time_ms=out.metadata.processing_time_ms, session_id=session.id,
                          message_id=message.id, citations=citations, coverage=coverage)

    def chat_once(self, user_id: str, body: LibraryChatBody) -> ChatResult:
        return in_one_piece(self.chat_stream(user_id, body)[1])

    # ------------------------------------------------------------------ sessions, notes, summaries
    def _session(self, user_id: str, session_id: str) -> Session:
        s = self._guard(lambda: self._sys.chat.find_session(user_id, session_id))
        if s.doc_id != LIBRARY and not s.doc_id.startswith(COLLECTION):                # a conversation about one document
            raise ServiceError("session_not_found", f"Session {session_id!r} not found.")
        return s

    def list_sessions(self, user_id: str, collection_id: Optional[str] = None) -> SessionList:
        scope = self._scope(user_id, collection_id)
        return SessionList(sessions=[session_out(s) for s in self._sys.chat.list_sessions(user_id, scope)])

    def create_session(self, user_id: str, title: str = "", collection_id: Optional[str] = None) -> SessionOut:
        scope = self._scope(user_id, collection_id)
        return session_out(self._guard(lambda: self._sys.chat.create_session(user_id, scope, title)))

    def get_session(self, user_id: str, session_id: str) -> SessionDetail:
        s = self._session(user_id, session_id)
        return detail_out(*self._guard(lambda: self._sys.chat.history(user_id, s.doc_id, session_id)))

    def rename_session(self, user_id: str, session_id: str, title: str) -> SessionOut:
        s = self._session(user_id, session_id)
        return session_out(self._guard(lambda: self._sys.chat.rename(user_id, s.doc_id, session_id, title)))

    def delete_session(self, user_id: str, session_id: str) -> None:
        s = self._session(user_id, session_id)
        self._guard(lambda: self._sys.chat.delete(user_id, s.doc_id, session_id))

    def add_note(self, user_id: str, session_id: str, text: str, kind: str = "note") -> NoteOut:
        s = self._session(user_id, session_id)
        return note_out(self._guard(lambda: self._sys.chat.add_note(user_id, s.doc_id, session_id, text, kind)))

    def edit_note(self, user_id: str, session_id: str, note_id: str, text: str) -> None:
        s = self._session(user_id, session_id)
        self._guard(lambda: self._sys.chat.edit_note(user_id, s.doc_id, session_id, note_id, text))

    def delete_note(self, user_id: str, session_id: str, note_id: str) -> None:
        s = self._session(user_id, session_id)
        self._guard(lambda: self._sys.chat.delete_note(user_id, s.doc_id, session_id, note_id))

    def summarize_session(self, user_id: str, session_id: str, language: str = "") -> NoteOut:
        s = self._session(user_id, session_id)
        with charged_to(user_id, "summary", "", session_id):
            return note_out(self._guard(lambda: self._sys.chat.summarize(user_id, s.doc_id, session_id, language)))

    def export_session(self, user_id: str, session_id: str, time_zone: Optional[str] = None) -> ExportOut:
        detail = self.get_session(user_id, session_id)
        name = self.scope_names(user_id).get(detail.session.doc_id, "")
        return export(detail, f"Collection: {name}" if detail.session.doc_id != LIBRARY else "Asked about: my library", time_zone)

    # ------------------------------------------------------------------ for others
    def scope_names(self, user_id: str) -> Dict[str, str]:
        """The scopes a conversation can have besides the documents, with what they are called."""
        return {LIBRARY: "My library", **{COLLECTION + c["id"]: c["name"] for c in self._sys.research.collections(user_id)}}

    def delete_collection(self, user_id: str, collection_id: str) -> None:
        """The collection and the conversations about it. The conversations first: afterwards nobody could find them."""
        scope = self._scope(user_id, collection_id)
        self._guard(lambda: self._sys.chat.forget_document(scope))
        self._guard(lambda: self._sys.research.delete_collection(user_id, collection_id))
        self._sys.cards.store.forget_collection(user_id, collection_id)
        self._sys.drafts.store.forget_collection(user_id, collection_id)
