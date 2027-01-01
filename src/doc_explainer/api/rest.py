"""REST protocol: resource-style routes under ``/v1``. Thin: parse, call the service, return."""
from __future__ import annotations
import base64
import hmac
import json
import re
from typing import Literal, Optional

from fastapi import APIRouter, Depends, File, Form, Header, Query, Request, Response, UploadFile
from fastapi.responses import StreamingResponse

from doc_explainer.core.usage import charged_to

from .errors import ServiceError
from .schemas import OcrBody, OcrInfo
from .schemas import EmbeddingsBody, EmbeddingsInfo, SayBody, SpeechInfo, SpeechSound, TranscribeBody, Transcript, decode_b64
from .schemas import (BalanceBody, IndexBody, LlmBody, LlmInfo, LlmModels, UsageReport,
    Ack, ChatBody, ChatResult, ExportOut, HistoryOut, DailyReviewOut, ReviewExportOut, ReviewOut, ReviewQuestionsBody, SearchBody, SearchOut, TermsOut, LiteratureReviewBody, LiteratureReviewChanges, LiteratureReviewFile, LiteratureReviewList, LiteratureReviewOut, OutlineBody, SectionText, WriteBody, CardBody, CardChanges, CardOut, ComparisonBody, ComparisonChanges, ComparisonFile, ComparisonList, ComparisonOut, RegionExplainBody, RegionExplanationOut, RegionsOut, NoteBody, NoteOut, SessionCreateBody, SessionDetail, SessionList, SessionOut, SessionRenameBody,
    AnswerBody, AnswerOut, AskBody, ConceptResult, ContextOut, DiagnosticBody, DiagnosticOut, DocumentInfo, DocumentList,
    ExplainBody, ExplanationResult, FeedbackBody, GrowthOut, Health, JobInfo, JobList, KnowledgeOut, KnownBody, LearnerOut, NotSameBody, ProgressBody,
    QuizBody, QuizOut, SectionKnowledgeOut, SectionRef, SectionTextOut, StructureOut, SummarizeBody, SummaryBody,
)
from .schemas import (AreaListOut, AreasBody, CompareBody, GlanceOut, NewsBody, NewsChanges, NewsIssueOut, NewsOut, NewsSummaryBody, PlacementBody, PlacementOut)
from .schemas import (CollectionBody, CollectionChanges, CollectionList, CollectionOut, DependencyBody, DependencyOut, GroupSuggestions, ReferencesBody, ReferencesOut, ReferencesRead, LibraryChatBody, LibrarySessionCreateBody, PaperBody, PaperChanges,
                      PaperDetail, PaperGraph, PaperList, PaperOut, QueueBody, QueueOut, ReadingTimeBody, ResearchProgress, Status)
from .schemas import (BuildModelBody, ExperimentBody, LabExperimentDetail, LabExperimentList, LabExperimentOut, LabModelList, LabModelOut,
                      LabProjectList, LabStatus, PaperProject, PaperProjectBody, Spec, SpecBody)
from .service import DocumentApiService

_USER_RE = re.compile(r"^[A-Za-z0-9_.@-]{1,64}$")


def get_service(request: Request) -> DocumentApiService:
    service = getattr(request.app.state, "service", None)
    if service is None:
        raise ServiceError("not_ready", "The server is still starting up.")
    return service


def authorize(request: Request, authorization: Optional[str] = Header(default=None)) -> None:
    """Bearer-token check shared by REST and RPC. No key configured = open (loopback only)."""
    expected = request.app.state.settings.api_key
    if not expected:
        return
    supplied = authorization[7:] if authorization and authorization.lower().startswith("bearer ") else ""
    if not hmac.compare_digest(supplied.encode(), expected.encode()):
        raise ServiceError("unauthorized", "Missing or invalid API key.")


def current_user(request: Request, x_user_id: Optional[str] = Header(default=None)) -> str:
    user = (x_user_id or request.app.state.settings.default_user_id).strip()
    if not _USER_RE.match(user):
        raise ServiceError("invalid_params", "X-User-Id may only contain letters, digits and _.@-")
    return user


def _as_stream(session: SessionOut, events) -> StreamingResponse:
    def sse():
        yield f"event: session\ndata: {json.dumps(session.model_dump(mode='json'))}\n\n"
        for ev in events:
            yield f"event: {ev['event']}\ndata: {json.dumps(ev['data'])}\n\n"
    return StreamingResponse(sse(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


def build_rest_router() -> APIRouter:
    open_router = APIRouter(prefix="/v1")
    router = APIRouter(prefix="/v1", dependencies=[Depends(authorize)])

    @open_router.get("/health", response_model=Health, tags=["system"])
    def health(svc: DocumentApiService = Depends(get_service)):
        return svc.health()

    @router.post("/documents", response_model=JobInfo, status_code=202, tags=["documents"],
                 summary="Upload a document; processing continues in the background")
    def register_document(request: Request, response: Response, file: UploadFile = File(...),
                          build_graph: bool = Form(True),
                          pages: Optional[int] = Form(None, ge=1),
                          user: str = Depends(current_user),
                          svc: DocumentApiService = Depends(get_service)):
        limit = request.app.state.settings.max_upload_bytes
        data = file.file.read(limit + 1)  # never read more than limit+1 bytes
        job = svc.register_document(user, file.filename or "", data, build_graph, pages)
        response.headers["Location"] = f"/v1/jobs/{job.job_id}"
        return job

    @router.get("/jobs", response_model=JobList, tags=["jobs"])
    def list_jobs(user: str = Depends(current_user),
                  svc: DocumentApiService = Depends(get_service)):
        return svc.list_jobs(user)

    @router.get("/jobs/{job_id}", response_model=JobInfo, tags=["jobs"])
    def get_job(job_id: str, user: str = Depends(current_user),
                svc: DocumentApiService = Depends(get_service)):
        return svc.get_job(user, job_id)

    @router.post("/jobs/{job_id}/pause", response_model=JobInfo, tags=["jobs"], summary="Stop at the next step, keeping the work")
    def pause_job(job_id: str, user: str = Depends(current_user), svc: DocumentApiService = Depends(get_service)):
        return svc.pause_job(user, job_id)

    @router.post("/jobs/{job_id}/resume", response_model=JobInfo, tags=["jobs"], summary="Continue a paused job")
    def resume_job(job_id: str, user: str = Depends(current_user), svc: DocumentApiService = Depends(get_service)):
        return svc.resume_job(user, job_id)

    @router.post("/jobs/{job_id}/cancel", response_model=JobInfo, tags=["jobs"], summary="Stop and discard the work")
    def cancel_job(job_id: str, user: str = Depends(current_user), svc: DocumentApiService = Depends(get_service)):
        return svc.cancel_job(user, job_id)

    @router.get("/documents", response_model=DocumentList, tags=["documents"])
    def list_documents(user: str = Depends(current_user),
                       svc: DocumentApiService = Depends(get_service)):
        return svc.list_documents(user)

    @router.get("/documents/{doc_id}", response_model=DocumentInfo, tags=["documents"])
    def get_document(doc_id: str, user: str = Depends(current_user),
                     svc: DocumentApiService = Depends(get_service)):
        return svc.get_document(user, doc_id)

    @router.get("/documents/{doc_id}/section", response_model=SectionRef, tags=["documents"])
    def section_at(doc_id: str, page: int = Query(ge=0), position: int = Query(ge=0),
                   user: str = Depends(current_user),
                   svc: DocumentApiService = Depends(get_service)):
        return svc.section_at(user, doc_id, page, position)

    @router.get("/documents/{doc_id}/context", response_model=ContextOut, tags=["documents"])
    def context(doc_id: str, section_id: int = Query(default=0, ge=0),
                user: str = Depends(current_user),
                svc: DocumentApiService = Depends(get_service)):
        return svc.get_context(user, doc_id, section_id)

    @router.post("/documents/{doc_id}/explain", response_model=ExplanationResult, tags=["explain"])
    def explain(doc_id: str, body: ExplainBody, user: str = Depends(current_user),
                svc: DocumentApiService = Depends(get_service)):
        return svc.explain(user, doc_id, body)

    @router.post("/documents/{doc_id}/summarize", response_model=ExplanationResult, tags=["explain"])
    def summarize(doc_id: str, body: SummarizeBody, user: str = Depends(current_user),
                  svc: DocumentApiService = Depends(get_service)):
        return svc.summarize(user, doc_id, body)

    @router.post("/documents/{doc_id}/ask", response_model=ExplanationResult, tags=["explain"])
    def ask(doc_id: str, body: AskBody, user: str = Depends(current_user),
            svc: DocumentApiService = Depends(get_service)):
        return svc.ask(user, doc_id, body)

    # ---- the conversation: streamed replies, sessions, notes
    @router.post("/documents/{doc_id}/chat/stream", tags=["chat"],
                 summary="One turn of the conversation as a server-sent event stream: session, status, delta..., done | error")
    def chat_stream(doc_id: str, body: ChatBody, user: str = Depends(current_user), svc: DocumentApiService = Depends(get_service)):
        return _as_stream(*svc.chat_stream(user, doc_id, body))    # validation errors surface as normal JSON errors

    @router.post("/documents/{doc_id}/chat", response_model=ChatResult, tags=["chat"], summary="The same turn, answered in one piece")
    def chat(doc_id: str, body: ChatBody, user: str = Depends(current_user), svc: DocumentApiService = Depends(get_service)):
        return svc.chat_once(user, doc_id, body)

    @router.get("/documents/{doc_id}/sessions", response_model=SessionList, tags=["chat"])
    def list_sessions(doc_id: str, user: str = Depends(current_user), svc: DocumentApiService = Depends(get_service)):
        return svc.list_sessions(user, doc_id)

    @router.post("/documents/{doc_id}/sessions", response_model=SessionOut, status_code=201, tags=["chat"])
    def create_session(doc_id: str, body: SessionCreateBody, user: str = Depends(current_user), svc: DocumentApiService = Depends(get_service)):
        return svc.create_session(user, doc_id, body.title)

    @router.get("/documents/{doc_id}/sessions/{session_id}", response_model=SessionDetail, tags=["chat"])
    def get_session(doc_id: str, session_id: str, user: str = Depends(current_user), svc: DocumentApiService = Depends(get_service)):
        return svc.get_session(user, doc_id, session_id)

    @router.patch("/documents/{doc_id}/sessions/{session_id}", response_model=SessionOut, tags=["chat"])
    def rename_session(doc_id: str, session_id: str, body: SessionRenameBody, user: str = Depends(current_user),
                       svc: DocumentApiService = Depends(get_service)):
        return svc.rename_session(user, doc_id, session_id, body.title)

    @router.delete("/documents/{doc_id}/sessions/{session_id}", status_code=204, tags=["chat"])
    def delete_session(doc_id: str, session_id: str, user: str = Depends(current_user), svc: DocumentApiService = Depends(get_service)):
        svc.delete_session(user, doc_id, session_id)
        return Response(status_code=204)

    @router.post("/documents/{doc_id}/sessions/{session_id}/notes", response_model=NoteOut, status_code=201, tags=["chat"])
    def add_note(doc_id: str, session_id: str, body: NoteBody, user: str = Depends(current_user),
                 svc: DocumentApiService = Depends(get_service)):
        return svc.add_note(user, doc_id, session_id, body.text, body.kind)

    @router.put("/documents/{doc_id}/sessions/{session_id}/notes/{note_id}", status_code=204, tags=["chat"])
    def edit_note(doc_id: str, session_id: str, note_id: str, body: NoteBody,
                  user: str = Depends(current_user), svc: DocumentApiService = Depends(get_service)):
        svc.edit_note(user, doc_id, session_id, note_id, body.text)
        return Response(status_code=204)

    @router.delete("/documents/{doc_id}/sessions/{session_id}/notes/{note_id}", status_code=204, tags=["chat"])
    def delete_note(doc_id: str, session_id: str, note_id: str, user: str = Depends(current_user),
                    svc: DocumentApiService = Depends(get_service)):
        svc.delete_note(user, doc_id, session_id, note_id)
        return Response(status_code=204)

    @router.post("/documents/{doc_id}/sessions/{session_id}/summary", response_model=NoteOut, status_code=201, tags=["chat"],
                 summary="Have the tutor write a summary of the conversation, kept as a note")
    def summarize_session(doc_id: str, session_id: str, body: Optional[SummaryBody] = None, user: str = Depends(current_user),
                          svc: DocumentApiService = Depends(get_service)):
        return svc.summarize_session(user, doc_id, session_id, body.language if body else "")

    # ---- the same about several documents: a collection or the whole library
    @router.post("/library/chat/stream", tags=["library"], summary="A question to a collection or the library, as a server-sent event stream")
    def library_chat_stream(body: LibraryChatBody, user: str = Depends(current_user), svc: DocumentApiService = Depends(get_service)):
        return _as_stream(*svc.library.chat_stream(user, body))

    @router.post("/library/chat", response_model=ChatResult, tags=["library"], summary="The same question, answered in one piece")
    def library_chat(body: LibraryChatBody, user: str = Depends(current_user), svc: DocumentApiService = Depends(get_service)):
        return svc.library.chat_once(user, body)

    @router.get("/library/sessions", response_model=SessionList, tags=["library"])
    def list_library_sessions(collection_id: Optional[str] = Query(default=None, max_length=64), user: str = Depends(current_user),
                              svc: DocumentApiService = Depends(get_service)):
        return svc.library.list_sessions(user, collection_id)

    @router.post("/library/sessions", response_model=SessionOut, status_code=201, tags=["library"])
    def create_library_session(body: LibrarySessionCreateBody, user: str = Depends(current_user), svc: DocumentApiService = Depends(get_service)):
        return svc.library.create_session(user, body.title, body.collection_id)

    @router.get("/library/sessions/{session_id}", response_model=SessionDetail, tags=["library"])
    def get_library_session(session_id: str, user: str = Depends(current_user), svc: DocumentApiService = Depends(get_service)):
        return svc.library.get_session(user, session_id)

    @router.patch("/library/sessions/{session_id}", response_model=SessionOut, tags=["library"])
    def rename_library_session(session_id: str, body: SessionRenameBody, user: str = Depends(current_user),
                               svc: DocumentApiService = Depends(get_service)):
        return svc.library.rename_session(user, session_id, body.title)

    @router.delete("/library/sessions/{session_id}", status_code=204, tags=["library"])
    def delete_library_session(session_id: str, user: str = Depends(current_user), svc: DocumentApiService = Depends(get_service)):
        svc.library.delete_session(user, session_id)
        return Response(status_code=204)

    @router.post("/library/sessions/{session_id}/notes", response_model=NoteOut, status_code=201, tags=["library"])
    def add_library_note(session_id: str, body: NoteBody, user: str = Depends(current_user), svc: DocumentApiService = Depends(get_service)):
        return svc.library.add_note(user, session_id, body.text, body.kind)

    @router.put("/library/sessions/{session_id}/notes/{note_id}", status_code=204, tags=["library"])
    def edit_library_note(session_id: str, note_id: str, body: NoteBody, user: str = Depends(current_user),
                          svc: DocumentApiService = Depends(get_service)):
        svc.library.edit_note(user, session_id, note_id, body.text)
        return Response(status_code=204)

    @router.delete("/library/sessions/{session_id}/notes/{note_id}", status_code=204, tags=["library"])
    def delete_library_note(session_id: str, note_id: str, user: str = Depends(current_user), svc: DocumentApiService = Depends(get_service)):
        svc.library.delete_note(user, session_id, note_id)
        return Response(status_code=204)

    @router.post("/library/sessions/{session_id}/summary", response_model=NoteOut, status_code=201, tags=["library"])
    def summarize_library_session(session_id: str, body: Optional[SummaryBody] = None, user: str = Depends(current_user),
                                  svc: DocumentApiService = Depends(get_service)):
        return svc.library.summarize_session(user, session_id, body.language if body else "")

    @router.get("/library/sessions/{session_id}/export", response_model=ExportOut, tags=["library"])
    def export_library_session(session_id: str, time_zone: Optional[str] = Query(default=None, max_length=64),
                               user: str = Depends(current_user), svc: DocumentApiService = Depends(get_service)):
        return svc.library.export_session(user, session_id, time_zone)

    # ---- the document's structure and its knowledge graph
    @router.delete("/documents/{doc_id}", status_code=204, tags=["documents"])
    def delete_document(doc_id: str, user: str = Depends(current_user), svc: DocumentApiService = Depends(get_service)):
        svc.delete_document(user, doc_id)
        return Response(status_code=204)

    @router.post("/documents/{doc_id}/index", response_model=JobInfo, status_code=202, tags=["documents"],
                 summary="Process more pages of a partly indexed document")
    def index_pages(doc_id: str, body: IndexBody, user: str = Depends(current_user),
                    svc: DocumentApiService = Depends(get_service)):
        return svc.index_pages(user, doc_id, body.up_to_page)

    @router.get("/llm", response_model=LlmInfo, tags=["system"], summary="The language model in use and the choices")
    def get_llm(svc: DocumentApiService = Depends(get_service)):
        return svc.llm.describe()

    @router.put("/llm", response_model=LlmInfo, tags=["system"], summary="Switch model: it is tried first, then saved")
    def set_llm(body: LlmBody, user: str = Depends(current_user), svc: DocumentApiService = Depends(get_service)):
        with charged_to(user, "settings"):              # trying a model is a request too
            return svc.llm.select(body.provider, body.model, body.vision_model, body.reasoning_level)

    @router.post("/llm/keys/reload", response_model=LlmInfo, tags=["system"],
                 summary="Read the keys file the app wrote again (no key is sent); the model in use takes its key now")
    def reload_llm_keys(svc: DocumentApiService = Depends(get_service)):
        return svc.llm.reload_keys()

    @router.get("/usage", response_model=UsageReport, tags=["system"], summary="What the language model cost, and for what")
    def usage(days: int = Query(default=0, ge=0, le=3660), time_zone: Optional[str] = Query(default=None, max_length=64),
              user: str = Depends(current_user), svc: DocumentApiService = Depends(get_service)):
        return svc.usage.report(user, days, time_zone)

    @router.put("/usage/balance", response_model=Ack, tags=["system"], summary="Note what is left in the account, as its website says")
    def set_balance(body: BalanceBody, user: str = Depends(current_user), svc: DocumentApiService = Depends(get_service)):
        svc.usage.set_balance(body.amount)
        return Ack()

    @router.get("/llm/models", response_model=LlmModels, tags=["system"])
    def llm_models(provider: str = Query(min_length=1, max_length=40), svc: DocumentApiService = Depends(get_service)):
        return {"models": svc.llm.models(provider)}

    @router.get("/embeddings", response_model=EmbeddingsInfo, tags=["system"], summary="Where documents are embedded for searching")
    def embeddings_info(user: str = Depends(current_user), svc: DocumentApiService = Depends(get_service)):
        return svc.embeddings.describe()

    @router.put("/embeddings", response_model=EmbeddingsInfo, tags=["system"],
                summary="Embed on this computer or online; tried first, then every document is embedded again")
    def set_embeddings(body: EmbeddingsBody, user: str = Depends(current_user), svc: DocumentApiService = Depends(get_service)):
        return svc.embeddings.choose(body.where, body.provider, body.model)

    @router.get("/ocr", response_model=OcrInfo, tags=["system"], summary="Who reads scanned pages")
    def ocr_info(user: str = Depends(current_user), svc: DocumentApiService = Depends(get_service)):
        return svc.ocr.describe()

    @router.put("/ocr", response_model=OcrInfo, tags=["system"], summary="Read scanned pages on this computer or with the vision model")
    def set_ocr(body: OcrBody, user: str = Depends(current_user), svc: DocumentApiService = Depends(get_service)):
        return svc.ocr.choose(body.where)

    @router.get("/speech", response_model=SpeechInfo, tags=["system"], summary="Speech the chat model's provider offers, with prices")
    def speech_info(user: str = Depends(current_user), svc: DocumentApiService = Depends(get_service)):
        return svc.speech.describe()

    @router.post("/speech/transcribe", response_model=Transcript, tags=["system"], summary="The text of a recorded question (WAV)")
    def transcribe(body: TranscribeBody, user: str = Depends(current_user), svc: DocumentApiService = Depends(get_service)):
        return {"text": svc.speech.transcribe(user, decode_b64(body.audio_b64, "audio_b64"), body.language)}

    @router.post("/speech/say", response_model=SpeechSound, tags=["system"], summary="A sentence read aloud (WAV)")
    def say(body: SayBody, user: str = Depends(current_user), svc: DocumentApiService = Depends(get_service)):
        return {"audio_b64": base64.b64encode(svc.speech.say(user, body.text, body.voice)).decode()}

    @router.delete("/documents/{doc_id}/knowledge", status_code=204, tags=["knowledge"],
                   summary="Drop the knowledge graph and this reader's tracking; the document stays")
    def delete_knowledge(doc_id: str, user: str = Depends(current_user), svc: DocumentApiService = Depends(get_service)):
        svc.delete_knowledge(user, doc_id)
        return Response(status_code=204)

    @router.get("/documents/{doc_id}/review", response_model=ReviewOut, tags=["learner"],
                summary="Concepts the reader is likely forgetting, weakest first")
    def review(doc_id: str, limit: int = Query(default=20, ge=1, le=200),
               time_zone: Optional[str] = Query(default=None, max_length=64), user: str = Depends(current_user),
               svc: DocumentApiService = Depends(get_service)):
        return svc.learning.review(user, doc_id, limit, time_zone)

    @router.get("/search", response_model=SearchOut, tags=["search"], summary="Find words in titles, texts, notes and conversations")
    def search(q: str = Query(min_length=1, max_length=300), kinds: Optional[str] = Query(default=None, max_length=100),
               doc_id: Optional[str] = Query(default=None, max_length=64), collection_id: Optional[str] = Query(default=None, max_length=64),
               interactive: Optional[str] = Query(default=None, max_length=20000), limit: int = Query(default=5, ge=1, le=50),
               user: str = Depends(current_user), svc: DocumentApiService = Depends(get_service)):
        return svc.search.search(user, SearchBody(q=q, kinds=kinds, doc_id=doc_id, collection_id=collection_id, interactive=interactive, limit=limit))

    @router.get("/review", response_model=DailyReviewOut, tags=["learner"], summary="What is due today in all documents")
    def daily_review(time_zone: Optional[str] = Query(default=None, max_length=64), user: str = Depends(current_user),
                     svc: DocumentApiService = Depends(get_service)):
        return svc.learning.daily_review(user, time_zone)

    @router.post("/review/questions", response_model=QuizOut, tags=["learner"],
                 summary="The next questions of today's review, from several documents in one model call")
    def review_questions(body: ReviewQuestionsBody, user: str = Depends(current_user), svc: DocumentApiService = Depends(get_service)):
        return svc.learning.review_questions(user, body)

    @router.get("/review/export", response_model=ReviewExportOut, tags=["learner"], summary="Concepts and definitions as a text file for Anki")
    def export_review(doc_id: Optional[str] = Query(default=None, max_length=64), user: str = Depends(current_user),
                      svc: DocumentApiService = Depends(get_service)):
        return svc.learning.export_review(user, doc_id)

    @router.get("/documents/{doc_id}/history", response_model=HistoryOut, tags=["learner"],
                summary="How belief in each concept changed over time")
    def history(doc_id: str, limit: int = Query(default=200, ge=1, le=1000), user: str = Depends(current_user),
                svc: DocumentApiService = Depends(get_service)):
        return svc.learning.history(user, doc_id, limit)

    @router.get("/documents/{doc_id}/sessions/{session_id}/export", response_model=ExportOut, tags=["chat"],
                summary="A conversation and its notes as Markdown")
    def export_session(doc_id: str, session_id: str, time_zone: Optional[str] = Query(default=None, max_length=64),
                       user: str = Depends(current_user), svc: DocumentApiService = Depends(get_service)):
        return svc.export_session(user, doc_id, session_id, time_zone)

    @router.get("/documents/{doc_id}/structure", response_model=StructureOut, tags=["knowledge"])
    def structure(doc_id: str, user: str = Depends(current_user), svc: DocumentApiService = Depends(get_service)):
        return svc.learning.structure(user, doc_id)

    @router.get("/documents/{doc_id}/knowledge", response_model=KnowledgeOut, tags=["knowledge"],
                summary="The knowledge graph as of a reading position (whole document if omitted)")
    def knowledge(doc_id: str, upto: Optional[int] = Query(default=None, ge=0), user: str = Depends(current_user),
                  svc: DocumentApiService = Depends(get_service)):
        return svc.learning.knowledge(user, doc_id, upto)

    @router.get("/documents/{doc_id}/terms", response_model=TermsOut, tags=["knowledge"],
                summary="The concepts met up to a reading position, with what the text has said about them by then")
    def terms(doc_id: str, upto: Optional[int] = Query(default=None, ge=0), user: str = Depends(current_user), svc: DocumentApiService = Depends(get_service)):
        return svc.learning.terms(user, doc_id, upto)

    @router.get("/documents/{doc_id}/card", response_model=CardOut, tags=["comparisons"], summary="What has been read from a paper into its card")
    def card(doc_id: str, user: str = Depends(current_user), svc: DocumentApiService = Depends(get_service)):
        return svc.synthesis.card(user, doc_id)

    @router.post("/documents/{doc_id}/card", response_model=CardOut, tags=["comparisons"],
                 summary="Read the columns that are missing: one request to the model, or none")
    def read_card(doc_id: str, body: CardBody, user: str = Depends(current_user), svc: DocumentApiService = Depends(get_service)):
        return svc.synthesis.read_card(user, doc_id, body)

    @router.patch("/documents/{doc_id}/card", response_model=CardOut, tags=["comparisons"], summary="What the reader writes; never overwritten by a reading")
    def change_card(doc_id: str, body: CardChanges, user: str = Depends(current_user), svc: DocumentApiService = Depends(get_service)):
        return svc.synthesis.change_card(user, doc_id, body.changes)

    @router.get("/comparisons", response_model=ComparisonList, tags=["comparisons"])
    def comparisons(user: str = Depends(current_user), svc: DocumentApiService = Depends(get_service)):
        return svc.synthesis.comparisons(user)

    @router.post("/comparisons", response_model=ComparisonOut, status_code=201, tags=["comparisons"], summary="Reads nothing: the answer says what is missing")
    def create_comparison(body: ComparisonBody, user: str = Depends(current_user), svc: DocumentApiService = Depends(get_service)):
        return svc.synthesis.create(user, body)

    @router.get("/comparisons/{comparison_id}", response_model=ComparisonOut, tags=["comparisons"])
    def comparison(comparison_id: str, user: str = Depends(current_user), svc: DocumentApiService = Depends(get_service)):
        return svc.synthesis.comparison(user, comparison_id)

    @router.patch("/comparisons/{comparison_id}", response_model=ComparisonOut, tags=["comparisons"])
    def update_comparison(comparison_id: str, body: ComparisonChanges, user: str = Depends(current_user), svc: DocumentApiService = Depends(get_service)):
        return svc.synthesis.update(user, comparison_id, body)

    @router.delete("/comparisons/{comparison_id}", status_code=204, tags=["comparisons"], summary="The cards stay")
    def delete_comparison(comparison_id: str, user: str = Depends(current_user), svc: DocumentApiService = Depends(get_service)):
        svc.synthesis.delete(user, comparison_id)
        return Response(status_code=204)

    @router.get("/comparisons/{comparison_id}/export", response_model=ComparisonFile, tags=["comparisons"])
    def export_comparison(comparison_id: str, format: Literal["md", "csv"] = "md", user: str = Depends(current_user),
                          svc: DocumentApiService = Depends(get_service)):
        return svc.synthesis.export(user, comparison_id, format)

    @router.get("/reviews", response_model=LiteratureReviewList, tags=["literature reviews"])
    def literature_reviews(user: str = Depends(current_user), svc: DocumentApiService = Depends(get_service)):
        return svc.drafts.reviews(user)

    @router.post("/reviews", response_model=LiteratureReviewOut, tags=["literature reviews"], status_code=201)
    def create_literature_review(body: LiteratureReviewBody, user: str = Depends(current_user), svc: DocumentApiService = Depends(get_service)):
        return svc.drafts.create(user, body)

    @router.get("/reviews/{review_id}", response_model=LiteratureReviewOut, tags=["literature reviews"])
    def literature_review(review_id: str, user: str = Depends(current_user), svc: DocumentApiService = Depends(get_service)):
        return svc.drafts.review(user, review_id)

    @router.patch("/reviews/{review_id}", response_model=LiteratureReviewOut, tags=["literature reviews"])
    def update_literature_review(review_id: str, body: LiteratureReviewChanges, user: str = Depends(current_user), svc: DocumentApiService = Depends(get_service)):
        return svc.drafts.update(user, review_id, body)

    @router.delete("/reviews/{review_id}", tags=["literature reviews"], status_code=204)
    def delete_literature_review(review_id: str, user: str = Depends(current_user), svc: DocumentApiService = Depends(get_service)):
        svc.drafts.delete(user, review_id)
        return Response(status_code=204)

    @router.post("/reviews/{review_id}/outline", response_model=LiteratureReviewOut, tags=["literature reviews"], summary="One request to the model")
    def outline_literature_review(review_id: str, body: OutlineBody, user: str = Depends(current_user), svc: DocumentApiService = Depends(get_service)):
        return svc.drafts.outline(user, review_id, body)

    @router.post("/reviews/{review_id}/sections/{section_id}/write", response_model=LiteratureReviewOut, tags=["literature reviews"],
                 summary="One request to the model; a text that is there stays until the reader chooses")
    def write_review_section(review_id: str, section_id: str, body: WriteBody, user: str = Depends(current_user), svc: DocumentApiService = Depends(get_service)):
        return svc.drafts.write(user, review_id, section_id, body)

    @router.patch("/reviews/{review_id}/sections/{section_id}", response_model=LiteratureReviewOut, tags=["literature reviews"])
    def change_review_section(review_id: str, section_id: str, body: SectionText, user: str = Depends(current_user), svc: DocumentApiService = Depends(get_service)):
        return svc.drafts.change_section(user, review_id, section_id, body)

    @router.get("/reviews/{review_id}/export", response_model=LiteratureReviewFile, tags=["literature reviews"], summary="With its references")
    def export_literature_review(review_id: str, format: Literal["md", "tex"] = "md", name: str = Query("", max_length=200), user: str = Depends(current_user), svc: DocumentApiService = Depends(get_service)):
        return svc.drafts.export(user, review_id, format, name)

    @router.get("/documents/{doc_id}/glance", response_model=GlanceOut, tags=["documents"], summary="Abstract, conclusion and main figure, without the model")
    def glance(doc_id: str, user: str = Depends(current_user), svc: DocumentApiService = Depends(get_service)):
        return svc.regions.glance(user, doc_id)

    @router.get("/documents/{doc_id}/regions", response_model=RegionsOut, tags=["regions"],
                summary="The equations, figures and tables on a page of a PDF; none for other formats")
    def regions(doc_id: str, page: int = Query(ge=1), user: str = Depends(current_user), svc: DocumentApiService = Depends(get_service)):
        return svc.regions.list(user, doc_id, page)

    @router.post("/documents/{doc_id}/regions/{region_id}/explain", response_model=RegionExplanationOut, tags=["regions"],
                 summary="What its parts mean and where the document says so; made once, then kept")
    def explain_region(doc_id: str, region_id: str, body: RegionExplainBody, user: str = Depends(current_user),
                       svc: DocumentApiService = Depends(get_service)):
        return svc.regions.explain(user, doc_id, region_id, body.again, body.language)

    @router.get("/documents/{doc_id}/sections/{section_id}/knowledge", response_model=SectionKnowledgeOut, tags=["knowledge"])
    def section_knowledge(doc_id: str, section_id: int, user: str = Depends(current_user),
                          svc: DocumentApiService = Depends(get_service)):
        return svc.learning.section_knowledge(user, doc_id, section_id)

    @router.get("/documents/{doc_id}/sections/{section_id}/text", response_model=SectionTextOut, tags=["documents"],
                summary="The text of a section and its subsections")
    def section_text(doc_id: str, section_id: int, user: str = Depends(current_user),
                     svc: DocumentApiService = Depends(get_service)):
        return svc.learning.section_text(user, doc_id, section_id)

    @router.get("/documents/{doc_id}/growth", response_model=GrowthOut, tags=["knowledge"])
    def growth(doc_id: str, user: str = Depends(current_user), svc: DocumentApiService = Depends(get_service)):
        return svc.learning.growth(user, doc_id)

    @router.get("/documents/{doc_id}/concepts/{name}/prerequisites", response_model=ConceptResult, tags=["concepts"])
    def prerequisites(doc_id: str, name: str, max_depth: int = Query(default=3, ge=1, le=10), user: str = Depends(current_user),
                      svc: DocumentApiService = Depends(get_service)):
        return svc.learning.prerequisites(user, doc_id, name, max_depth)

    @router.get("/documents/{doc_id}/concepts/{name}/learning-path", response_model=ConceptResult, tags=["concepts"])
    def learning_path(doc_id: str, name: str, user: str = Depends(current_user), svc: DocumentApiService = Depends(get_service)):
        return svc.learning.learning_path(user, doc_id, name)

    @router.get("/documents/{doc_id}/concepts/{name}/recommendations", response_model=ConceptResult, tags=["concepts"])
    def recommendations(doc_id: str, name: str, limit: int = Query(default=5, ge=1, le=50), user: str = Depends(current_user),
                        svc: DocumentApiService = Depends(get_service)):
        return svc.learning.recommendations(user, doc_id, name, limit)

    @router.post("/documents/{doc_id}/concepts/{name}/not-same", response_model=Ack, tags=["learner"],
                 summary="The concept of this name in the other document is another one: carry nothing over")
    def not_same(doc_id: str, name: str, body: NotSameBody, user: str = Depends(current_user), svc: DocumentApiService = Depends(get_service)):
        return svc.learning.not_same(user, doc_id, name, body.other_doc_id)

    @router.post("/documents/{doc_id}/concepts/{name}/known", response_model=Ack, tags=["learner"],
                 summary="The reader says whether they know this concept")
    def say_known(doc_id: str, name: str, body: KnownBody, user: str = Depends(current_user), svc: DocumentApiService = Depends(get_service)):
        return svc.learning.say_known(user, doc_id, name, body.known)

    # ---- the learner
    @router.get("/documents/{doc_id}/learner", response_model=LearnerOut, tags=["learner"])
    def learner(doc_id: str, user: str = Depends(current_user), svc: DocumentApiService = Depends(get_service)):
        return svc.learning.learner(user, doc_id)

    @router.post("/documents/{doc_id}/diagnostic", response_model=DiagnosticOut, tags=["learner"],
                 summary="Say where you stand and get a few questions that pin it down")
    def start_diagnostic(doc_id: str, body: DiagnosticBody, user: str = Depends(current_user),
                         svc: DocumentApiService = Depends(get_service)):
        return svc.learning.start_diagnostic(user, doc_id, body)

    @router.post("/documents/{doc_id}/diagnostic/finish", response_model=DiagnosticOut, tags=["learner"])
    def finish_diagnostic(doc_id: str, user: str = Depends(current_user), svc: DocumentApiService = Depends(get_service)):
        return svc.learning.finish_diagnostic(user, doc_id)

    @router.post("/documents/{doc_id}/quiz", response_model=QuizOut, tags=["learner"])
    def quiz(doc_id: str, body: QuizBody, user: str = Depends(current_user), svc: DocumentApiService = Depends(get_service)):
        return svc.learning.quiz(user, doc_id, body.section_id, body.count, body.language)

    @router.post("/documents/{doc_id}/quiz/{question_id}/answer", response_model=AnswerOut, tags=["learner"])
    def answer(doc_id: str, question_id: str, body: AnswerBody, user: str = Depends(current_user),
               svc: DocumentApiService = Depends(get_service)):
        return svc.learning.answer(user, doc_id, question_id, body.choice)

    @router.post("/documents/{doc_id}/feedback", response_model=Ack, tags=["learner"])
    def feedback(doc_id: str, body: FeedbackBody, user: str = Depends(current_user), svc: DocumentApiService = Depends(get_service)):
        return svc.learning.feedback(user, doc_id, body)

    @router.post("/documents/{doc_id}/progress", response_model=Ack, tags=["learner"],
                 summary="The reader finished a section")
    def progress(doc_id: str, body: ProgressBody, user: str = Depends(current_user), svc: DocumentApiService = Depends(get_service)):
        return svc.learning.progress(user, doc_id, body.section_id)

    # ------------------------------------------------------------------ the lab: from a paper to a model in Modelwright (D09)
    @router.get("/lab/status", response_model=LabStatus, tags=["lab"], summary="Whether Modelwright answers and what it can do")
    def lab_status(user: str = Depends(current_user), svc: DocumentApiService = Depends(get_service)):
        return svc.lab.status()

    @router.get("/lab/projects", response_model=LabProjectList, tags=["lab"], summary="The Modelwright projects the server's token can open")
    def lab_projects(user: str = Depends(current_user), svc: DocumentApiService = Depends(get_service)):
        return svc.lab.projects()

    @router.get("/documents/{doc_id}/lab/project", response_model=PaperProject, tags=["lab"], summary="Where the paper's new models go")
    def lab_project(doc_id: str, user: str = Depends(current_user), svc: DocumentApiService = Depends(get_service)):
        return svc.lab.paper_project(user, doc_id)

    @router.put("/documents/{doc_id}/lab/project", response_model=PaperProject, tags=["lab"],
                summary="Choose the paper's Modelwright project (models built before stay where they are)")
    def lab_set_project(doc_id: str, body: PaperProjectBody, user: str = Depends(current_user), svc: DocumentApiService = Depends(get_service)):
        return svc.lab.set_paper_project(user, doc_id, body.project)

    @router.post("/documents/{doc_id}/lab/spec", response_model=Spec, tags=["lab"], summary="Read the paper's model into a spec (a model call)")
    def lab_extract_spec(doc_id: str, user: str = Depends(current_user), svc: DocumentApiService = Depends(get_service)):
        return svc.lab.extract_spec(user, doc_id)

    @router.get("/documents/{doc_id}/lab/spec", response_model=Spec, tags=["lab"])
    def lab_spec(doc_id: str, user: str = Depends(current_user), svc: DocumentApiService = Depends(get_service)):
        return svc.lab.spec(user, doc_id)

    @router.put("/documents/{doc_id}/lab/spec", response_model=Spec, tags=["lab"], summary="Save the reader's corrections of the spec")
    def lab_update_spec(doc_id: str, body: SpecBody, user: str = Depends(current_user), svc: DocumentApiService = Depends(get_service)):
        return svc.lab.update_spec(user, doc_id, body.spec)

    @router.post("/documents/{doc_id}/lab/models", response_model=LabModelOut, status_code=201, tags=["lab"],
                 summary="Build the paper's model, or a variant with an idea, in Modelwright")
    def lab_build_model(doc_id: str, body: BuildModelBody, user: str = Depends(current_user), svc: DocumentApiService = Depends(get_service)):
        return svc.lab.build_model(user, doc_id, body)

    @router.get("/documents/{doc_id}/lab/models", response_model=LabModelList, tags=["lab"])
    def lab_models(doc_id: str, user: str = Depends(current_user), svc: DocumentApiService = Depends(get_service)):
        return svc.lab.models(user, doc_id)

    @router.delete("/documents/{doc_id}/lab/models/{model_id}", status_code=204, tags=["lab"], summary="Forget a model (it stays in Modelwright)")
    def lab_remove_model(doc_id: str, model_id: str, user: str = Depends(current_user), svc: DocumentApiService = Depends(get_service)):
        svc.lab.remove_model(user, doc_id, model_id)
        return Response(status_code=204)

    @router.post("/documents/{doc_id}/lab/experiments", response_model=LabExperimentOut, status_code=201, tags=["lab"],
                 summary="Train the models over several seeds in Modelwright and compare them")
    def lab_start_experiment(doc_id: str, body: ExperimentBody, user: str = Depends(current_user), svc: DocumentApiService = Depends(get_service)):
        return svc.lab.start_experiment(user, doc_id, body)

    @router.get("/documents/{doc_id}/lab/experiments", response_model=LabExperimentList, tags=["lab"])
    def lab_experiments(doc_id: str, user: str = Depends(current_user), svc: DocumentApiService = Depends(get_service)):
        return svc.lab.experiments(user, doc_id)

    @router.get("/documents/{doc_id}/lab/experiments/{experiment_id}", response_model=LabExperimentDetail, tags=["lab"])
    def lab_experiment(doc_id: str, experiment_id: str, user: str = Depends(current_user), svc: DocumentApiService = Depends(get_service)):
        return svc.lab.experiment(user, doc_id, experiment_id)

    # ------------------------------------------------------------------ research journey
    @router.get("/research/papers", response_model=PaperList, tags=["research"])
    def research_papers(collection_id: Optional[str] = Query(default=None, max_length=64), status: Optional[Status] = None,
                        user: str = Depends(current_user), svc: DocumentApiService = Depends(get_service)):
        return svc.research.papers(user, collection_id, status)

    @router.post("/research/papers", response_model=PaperOut, status_code=201, tags=["research"],
                 summary="Add a paper; one that is already there is completed, not repeated")
    def research_add_paper(body: PaperBody, user: str = Depends(current_user), svc: DocumentApiService = Depends(get_service)):
        return svc.research.add_paper(user, body)

    @router.get("/research/papers/{paper_id}", response_model=PaperDetail, tags=["research"])
    def research_paper(paper_id: str, user: str = Depends(current_user), svc: DocumentApiService = Depends(get_service)):
        return svc.research.paper(user, paper_id)

    @router.patch("/research/papers/{paper_id}", response_model=PaperOut, tags=["research"])
    def research_update_paper(paper_id: str, body: PaperChanges, user: str = Depends(current_user), svc: DocumentApiService = Depends(get_service)):
        return svc.research.update_paper(user, paper_id, body)

    @router.post("/research/papers/{paper_id}/time", response_model=PaperOut, tags=["research"], summary="Add reading time; starts a waiting paper")
    def research_add_reading_time(paper_id: str, body: ReadingTimeBody, user: str = Depends(current_user), svc: DocumentApiService = Depends(get_service)):
        return svc.research.add_reading_time(user, paper_id, body.seconds)

    @router.delete("/research/papers/{paper_id}", status_code=204, tags=["research"])
    def research_delete_paper(paper_id: str, user: str = Depends(current_user), svc: DocumentApiService = Depends(get_service)):
        svc.research.delete_paper(user, paper_id)
        return Response(status_code=204)

    @router.get("/research/areas", response_model=AreaListOut, tags=["research"], summary="The parts of the field, as the reader divides it")
    def research_areas(user: str = Depends(current_user), svc: DocumentApiService = Depends(get_service)):
        return svc.research.areas(user)

    @router.put("/research/areas", response_model=AreaListOut, tags=["research"], summary="Replace the whole list; ``moved`` says where papers go")
    def research_save_areas(body: AreasBody, user: str = Depends(current_user), svc: DocumentApiService = Depends(get_service)):
        return svc.research.save_areas(user, body)

    @router.get("/research/papers/{paper_id}/placement", response_model=PlacementOut, tags=["research"], summary="Where a paper belongs, as far as it is known")
    def research_placement(paper_id: str, user: str = Depends(current_user), svc: DocumentApiService = Depends(get_service)):
        return svc.research.placement(user, paper_id)

    @router.post("/research/papers/{paper_id}/placement/compare", response_model=PlacementOut, tags=["research"],
                 summary="Keep the reader's guess (or skip it), then read the paper: at most one request to the model")
    def research_compare_placement(paper_id: str, body: CompareBody, user: str = Depends(current_user), svc: DocumentApiService = Depends(get_service)):
        return svc.research.compare_placement(user, paper_id, body)

    @router.put("/research/papers/{paper_id}/placement", response_model=PlacementOut, tags=["research"], summary="What the reader decided")
    def research_save_placement(paper_id: str, body: PlacementBody, user: str = Depends(current_user), svc: DocumentApiService = Depends(get_service)):
        return svc.research.save_placement(user, paper_id, body)

    @router.put("/research/papers/{paper_id}/prerequisites/{prerequisite_id}", response_model=DependencyOut, tags=["research"],
                summary="The first paper builds on the second; a cycle is refused")
    def research_set_dependency(paper_id: str, prerequisite_id: str, body: DependencyBody, user: str = Depends(current_user),
                                svc: DocumentApiService = Depends(get_service)):
        return svc.research.set_dependency(user, paper_id, prerequisite_id, body)

    @router.delete("/research/papers/{paper_id}/prerequisites/{prerequisite_id}", status_code=204, tags=["research"])
    def research_remove_dependency(paper_id: str, prerequisite_id: str, user: str = Depends(current_user),
                                   svc: DocumentApiService = Depends(get_service)):
        svc.research.remove_dependency(user, paper_id, prerequisite_id)
        return Response(status_code=204)

    @router.get("/research/graph", response_model=PaperGraph, tags=["research"], summary="Papers in reading order, with their dependencies")
    def research_graph(collection_id: Optional[str] = Query(default=None, max_length=64), user: str = Depends(current_user),
                       svc: DocumentApiService = Depends(get_service)):
        return svc.research.graph(user, collection_id)

    @router.get("/research/queue", response_model=QueueOut, tags=["research"])
    def research_queue(user: str = Depends(current_user), svc: DocumentApiService = Depends(get_service)):
        return svc.research.queue(user)

    @router.post("/research/queue", response_model=QueueOut, tags=["research"], summary="Add papers at the end, in reading order")
    def research_enqueue(body: QueueBody, user: str = Depends(current_user), svc: DocumentApiService = Depends(get_service)):
        return svc.research.enqueue(user, body.paper_ids)

    @router.put("/research/queue", response_model=QueueOut, tags=["research"], summary="Set the order; dependencies do not change")
    def research_reorder(body: QueueBody, user: str = Depends(current_user), svc: DocumentApiService = Depends(get_service)):
        return svc.research.reorder(user, body.paper_ids)

    @router.delete("/research/queue/{paper_id}", response_model=QueueOut, tags=["research"])
    def research_dequeue(paper_id: str, user: str = Depends(current_user), svc: DocumentApiService = Depends(get_service)):
        return svc.research.dequeue(user, paper_id)

    @router.get("/research/collections", response_model=CollectionList, tags=["research"])
    def research_collections(time_zone: Optional[str] = Query(default=None, max_length=64),
                             user: str = Depends(current_user), svc: DocumentApiService = Depends(get_service)):
        return svc.research.collections(user, time_zone)

    @router.post("/research/collections", response_model=CollectionOut, status_code=201, tags=["research"])
    def research_add_collection(body: CollectionBody, user: str = Depends(current_user), svc: DocumentApiService = Depends(get_service)):
        return svc.research.add_collection(user, body)

    @router.patch("/research/collections/{collection_id}", response_model=CollectionOut, tags=["research"])
    def research_update_collection(collection_id: str, body: CollectionChanges, user: str = Depends(current_user),
                                   svc: DocumentApiService = Depends(get_service)):
        return svc.research.update_collection(user, collection_id, body)

    @router.delete("/research/collections/{collection_id}", status_code=204, tags=["research"], summary="The papers stay")
    def research_delete_collection(collection_id: str, user: str = Depends(current_user), svc: DocumentApiService = Depends(get_service)):
        svc.research.delete_collection(user, collection_id)
        return Response(status_code=204)

    @router.post("/research/references/import", response_model=ReferencesRead, tags=["research"], summary="Papers of a BibTeX file; dry_run changes nothing")
    def research_import_references(body: ReferencesBody, user: str = Depends(current_user), svc: DocumentApiService = Depends(get_service)):
        return svc.research.import_references(user, body)

    @router.get("/research/references/export", response_model=ReferencesOut, tags=["research"], summary="All papers, or a collection, as BibTeX")
    def research_export_references(collection_id: Optional[str] = None, user: str = Depends(current_user),
                                   svc: DocumentApiService = Depends(get_service)):
        return svc.research.export_references(user, collection_id)

    @router.get("/research/groups", response_model=GroupSuggestions, tags=["research"],
                summary="Where papers without a collection could go; changes nothing")
    def research_groups(user: str = Depends(current_user), svc: DocumentApiService = Depends(get_service)):
        return svc.research.suggest_groups(user)

    @router.get("/research/progress", response_model=ResearchProgress, tags=["research"], summary="Over all papers, each counted once")
    def research_progress(time_zone: Optional[str] = Query(default=None, max_length=64),
                          user: str = Depends(current_user), svc: DocumentApiService = Depends(get_service)):
        return svc.research.progress(user, time_zone)

    # ------------------------------------------------------------------ the news
    @router.get("/news", response_model=NewsOut, tags=["news"], summary="The issues, and what to ask the public services for when one is due")
    def news(every: Literal["week", "half"] = "week", time_zone: Optional[str] = Query(default=None, max_length=64),
             user: str = Depends(current_user), svc: DocumentApiService = Depends(get_service)):
        return svc.news.news(user, every, time_zone)

    @router.post("/news", response_model=NewsIssueOut, tags=["news"], summary="Make the issue that is due from what was found; one that is there comes back as it is")
    def make_news(body: NewsBody, user: str = Depends(current_user), svc: DocumentApiService = Depends(get_service)):
        return svc.news.make(user, body)

    @router.post("/news/{issue_id}/summary", response_model=NewsIssueOut, tags=["news"], summary="Write a summary that is missing")
    def write_news(issue_id: str, body: NewsSummaryBody, user: str = Depends(current_user), svc: DocumentApiService = Depends(get_service)):
        return svc.news.write(user, issue_id, body)

    @router.patch("/news/{issue_id}", response_model=NewsIssueOut, tags=["news"], summary="Read, or not read")
    def change_news(issue_id: str, body: NewsChanges, user: str = Depends(current_user), svc: DocumentApiService = Depends(get_service)):
        return svc.news.change(user, issue_id, body)

    @router.delete("/news/{issue_id}", status_code=204, tags=["news"], summary="Delete an issue; its days do not come again")
    def delete_news(issue_id: str, user: str = Depends(current_user), svc: DocumentApiService = Depends(get_service)):
        svc.news.delete(user, issue_id)

    combined = APIRouter()
    combined.include_router(open_router)
    combined.include_router(router)
    return combined
