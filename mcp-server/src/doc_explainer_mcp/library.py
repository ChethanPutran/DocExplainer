"""What the tools do, through the SDK's async client. The design and its reasons: docs/design/d10-mcp-server.md."""
from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timezone
from typing import List, Optional, TypeVar

import httpx
from doc_explainer_sdk import AsyncDocExplainerClient, Document, DocExplainerError, Job, Section, Structure
from mcp.server.mcpserver.exceptions import ToolError

from . import results as r
from .answers import Answers, Entry
from .problems import job_failure, plain_errors
from .settings import Settings

logger = logging.getLogger(__name__)

READ_TIMEOUT = 10.0             # lookups: well within the 30 s the client waits
MODEL_TIMEOUT = 600.0           # nobody waits this long: the answer is collected later
WAIT_SECONDS = 20.0             # after this the caller gets an answer_id
MAX_SUMMARY_CHARS = 20_000      # what the backend takes
REVIEW_ITEMS = 20
SESSION_TITLE = "Assistant's question (temporary)"

M = TypeVar("M", bound=r._ModelResult)


def _item(d: Document) -> dict:
    # indexed_pages is 0 for documents without pages, which are always processed whole
    partial = 0 < d.indexed_pages < d.pages
    return dict(doc_id=d.doc_id, title=d.title, pages=d.pages, ready=not partial, pages_processed=d.indexed_pages if partial else d.pages)


def _partial_note(d: Document) -> Optional[str]:
    if not 0 < d.indexed_pages < d.pages:
        return None
    return f"Only the first {d.indexed_pages} of {d.pages} pages are processed; nothing after them was searched."


def _job(j: Job) -> r.JobItem:
    return r.JobItem(job_id=j.job_id, state=j.state, filename=j.filename, progress_percent=round(j.progress * 100), stage=j.stage,
                     created_at=j.created_at, finished_at=j.finished_at, queue_position=j.queue_position,
                     doc_id=j.document.doc_id if j.document else None, error=job_failure(j.error.code) if j.error else None)


def _section(structure: Structure, section_id: int) -> Section:
    """The service would quietly take the section around an id that is not one."""
    found = next((s for s in structure.sections if s.ordinal == section_id), None)
    if found is None:
        raise ToolError("This document has no section with this section_id; get the ids from get_outline.")
    return found


def _last(structure: Structure) -> Section:
    if not structure.sections:
        raise ToolError("This document has no readable text.")
    return max(structure.sections, key=lambda s: s.ordinal)


class Library:
    def __init__(self, settings: Settings, http_client: Optional[httpx.AsyncClient] = None, wait_seconds: float = WAIT_SECONDS):
        self._http = http_client or httpx.AsyncClient()
        self._wait = wait_seconds

        def client(timeout: float) -> AsyncDocExplainerClient:
            return AsyncDocExplainerClient(settings.backend_url, api_key=settings.api_key, user_id=settings.user_id or None,
                                           timeout=timeout, http_client=self._http)
        self._read, self._model = client(READ_TIMEOUT), client(MODEL_TIMEOUT)
        self.answers: Answers[r._ModelResult] = Answers()

    async def close(self) -> None:
        await self.answers.close()          # first: a stopped question still deletes its temporary session
        await self._http.aclose()

    # ------------------------------------------------------------------ reading
    async def documents(self, query: Optional[str]) -> r.DocumentList:
        with plain_errors():
            found = await self._read.list_documents()
        wanted = (query or "").strip().casefold()
        items = [r.DocumentItem(**_item(d)) for d in found if wanted in d.title.casefold()]
        return r.fit(r.DocumentList(documents=items, count=len(items)), "documents")

    async def document(self, doc_id: str) -> r.DocumentDetail:
        with plain_errors():
            d = await self._read.get_document(doc_id)
        return r.DocumentDetail(**_item(d), filename=d.filename, size_bytes=d.size_bytes, uploaded_at=d.uploaded_at,
                                sections=d.sections, concepts=d.concepts, knowledge_graph=d.knowledge)

    async def outline(self, doc_id: str) -> r.Outline:
        with plain_errors():
            s = await self._read.get_structure(doc_id)
        sections = [r.OutlineSection(section_id=x.ordinal, title=r.cut(x.title, 300)[0], page=x.page_start, page_end=x.page_end, depth=x.depth)
                    for x in s.sections]
        return r.fit(r.Outline(doc_id=doc_id, title=s.title, pages=s.pages, sections=sections, count=len(sections)), "sections")

    async def jobs(self) -> r.JobList:
        with plain_errors():
            found = await self._read.list_jobs()
        items = [_job(j) for j in sorted(found, key=lambda j: j.created_at, reverse=True)]
        return r.fit(r.JobList(jobs=items, count=len(items)), "jobs")

    async def job(self, job_id: str) -> r.JobItem:
        with plain_errors():
            return _job(await self._read.get_job(job_id))

    async def learning(self, doc_id: str) -> r.LearningStatus:
        with plain_errors():
            doc, structure, learner, review = await asyncio.gather(
                self._read.get_document(doc_id), self._read.get_structure(doc_id),
                self._read.get_learner(doc_id), self._read.get_review(doc_id, REVIEW_ITEMS))
        read = [s for s in structure.sections if learner.position is not None and s.ordinal <= learner.position]
        here = max(read, key=lambda s: s.ordinal) if read else None
        concepts = sorted(learner.concepts, key=lambda b: (b.evidence == 0, -b.p_known))
        note = None if doc.concepts else "This document has no knowledge graph, so nothing is tracked; it can be built in the Doc Explainer app."
        return r.fit(r.LearningStatus(
            doc_id=doc_id, title=doc.title, level=learner.level, note=note, count=len(concepts),
            reading_position=r.ReadingPosition(section_id=here.ordinal, title=here.title, page=here.page_start) if here else None,
            concepts=[r.ConceptKnown(name=b.name, known=b.p_known, evidence=b.evidence) for b in concepts],
            review=[r.ReviewConcept(name=i.name, remembered=i.retention, due=i.due,
                                    last_seen=datetime.fromtimestamp(i.last_seen, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))
                    for i in review]), "concepts", "review")

    # ------------------------------------------------------------------ with the language model
    async def ask(self, doc_id: str, question: str, section_id: Optional[int]) -> r.AskResult:
        entry = self.answers.start("ask_document", (doc_id, question, section_id), lambda: self._ask(doc_id, question, section_id))
        return await self._now_or_later(entry, r.AskResult)

    async def summarize(self, doc_id: str, section_id: int) -> r.SummaryResult:
        entry = self.answers.start("summarize_section", (doc_id, section_id), lambda: self._summarize(doc_id, section_id))
        return await self._now_or_later(entry, r.SummaryResult)

    async def quiz(self, doc_id: str, section_id: Optional[int], count: int) -> r.QuizResult:
        entry = self.answers.start("make_quiz", (doc_id, section_id, count), lambda: self._quiz(doc_id, section_id, count))
        return await self._now_or_later(entry, r.QuizResult)

    async def stored(self, answer_id: str) -> r.StoredAnswer:
        entry = self.answers.get(answer_id)
        result = await self.answers.wait(entry, self._wait)
        if result is None:
            return r.StoredAnswer(status="running", answer_id=entry.id, tool=entry.tool)
        return r.StoredAnswer(**result.model_dump(), tool=entry.tool)

    async def _now_or_later(self, entry: "Entry[r._ModelResult]", kind: "type[M]") -> M:
        result = None
        try:
            result = await self.answers.wait(entry, self._wait)
        except ToolError:
            self.answers.discard(entry)         # told now, so there is nothing to collect
            raise
        if result is None:
            return kind(status="running", answer_id=entry.id)
        self.answers.discard(entry)
        assert isinstance(result, kind)
        return result

    async def _ask(self, doc_id: str, question: str, section_id: Optional[int]) -> r.AskResult:
        with plain_errors():
            doc, structure = await asyncio.gather(self._read.get_document(doc_id), self._read.get_structure(doc_id))
            # Only text up to the section is searched, and the service's default is the reading position: ask from the end.
            section = _last(structure) if section_id is None else _section(structure, section_id)
            # Only the chat gives citations. Without a session of its own, the question would join the one open in the app.
            session = await self._read.create_session(doc_id, SESSION_TITLE)
            try:
                reply = await self._model.chat(doc_id, question, section_id=section.ordinal, session_id=session.id)
            finally:
                await self._drop_session(doc_id, session.id)
        text, shortened = r.cut(reply.text, r.MAX_TEXT_BYTES)
        citations: List[r.Citation] = []
        for c in reply.citations:
            passage, cut = r.cut(c.passage, r.MAX_PASSAGE_BYTES)
            shortened = shortened or cut
            citations.append(r.Citation(page=c.page, section=c.section, passage=passage, position=c.at))
        return r.fit(r.AskResult(
            status="done", doc_id=doc_id, answer=text, citations=citations, truncated=shortened, note=_partial_note(doc),
            searched="the whole document" if section_id is None else f"the document up to the end of section {section.ordinal}"), "citations")

    async def _drop_session(self, doc_id: str, session_id: str) -> None:
        try:
            await self._read.delete_session(doc_id, session_id)
        except DocExplainerError as e:          # the answer is worth more than a tidy list
            logger.warning("A temporary session could not be deleted (%s); it is called %r", e.code, SESSION_TITLE)

    async def _summarize(self, doc_id: str, section_id: int) -> r.SummaryResult:
        with plain_errors():
            _section(await self._read.get_structure(doc_id), section_id)
            section = await self._read.get_section_text(doc_id, section_id)
            if not section.text.strip():
                raise ToolError("This section has no text to summarize; choose another one from get_outline.")
            sent = section.text[:MAX_SUMMARY_CHARS]
            reply = await self._model.summarize(doc_id, sent, section_id=section_id)
        summary, shortened = r.cut(reply.text, r.MAX_TEXT_BYTES)
        total, was_cut = len(section.text), len(section.text) > len(sent)
        return r.SummaryResult(
            status="done", doc_id=doc_id, section_id=section_id, section_title=section.title, page=section.page_start, page_end=section.page_end,
            summary=summary, truncated=shortened, section_cut=was_cut, characters_read=len(sent), characters_total=total,
            note=f"The section is too long: only its first {len(sent)} of {total} characters were summarized." if was_cut else None)

    async def _quiz(self, doc_id: str, section_id: Optional[int], count: int) -> r.QuizResult:
        with plain_errors():
            structure = await self._read.get_structure(doc_id)
            if section_id is not None:
                covers = f"the document up to the end of section {_section(structure, section_id).ordinal}"
            elif (await self._read.get_learner(doc_id)).position is not None:
                covers = "what has been read so far"
            else:                               # the service would take the first section
                section_id, covers = _last(structure).ordinal, "the whole document"
            questions = await self._model.practice_quiz(doc_id, section_id, count)
        if not questions:
            raise ToolError("There are no known concepts to ask about; choose a later section, or build the document's knowledge graph in the app.")
        items = [r.QuizItem(question_id=q.id, concept=q.concept, question=q.question, options=q.options, difficulty=q.difficulty) for q in questions]
        return r.fit(r.QuizResult(status="done", doc_id=doc_id, questions=items, covers=covers, truncated=False,
                                  note="The correct options are not included."), "questions")
