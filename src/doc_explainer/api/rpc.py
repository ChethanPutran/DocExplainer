"""RPC protocol: JSON-RPC 2.0 over ``POST /rpc`` (same port and auth as REST, no code generation).

Supports named params, notifications (no ``id`` -> no response) and batches. Methods are declared
once in ``METHODS`` and call the same service methods as the REST routes.
"""
from __future__ import annotations
import base64
import json
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Type

from fastapi import APIRouter, Depends, Request, Response
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, ValidationError

from doc_explainer.core.usage import charged_to

from .errors import ServiceError
from .rest import authorize, current_user, get_service
from .schemas import OcrBody
from .schemas import EmbeddingsBody, SayBody, TranscribeBody, decode_b64
from .schemas import (BalanceBody, IndexParams, LlmBody, LlmModelsParams, UsageParams,
    Ack, ChatParams, NoteEditParams, NoteIdParams, NoteParams, SessionCreateParams, SessionExportParams, SessionIdParams, SessionRenameParams, TimeZoneParams,
    AnswerParams, AskParams, ConceptParams, ContextParams, DiagnosticParams, DocIdParams, ExplainParams, FeedbackParams,
    JobIdParams, KnowledgeParams, KnownParams, LearningPathParams, NoParams, NotSameParams, PrerequisiteParams, ProgressParams, QuizParams, RecommendParams,
    LimitParams, RegisterParams, ReviewExportParams, ReviewParams, ReviewQuestionsBody, SearchBody, SectionAtParams, SectionParams, SummarizeParams,
)
from .schemas import (ReferencesBody, CollectionBody, CollectionChangesParams, CollectionIdParams, DependencyIdParams, DependencyParams, PaperBody,
                      PaperChangesParams, PaperFilterParams, PaperGraphParams, PaperIdParams, QueueBody, ReadingTimeParams)
from .schemas import (LibraryChatBody, LibraryExportParams, LibraryNoteEditParams, LibraryNoteIdParams, LibraryNoteParams, LibraryScopeParams,
                      LibrarySessionCreateBody, LibrarySessionParams, LibrarySessionRenameParams)
from .schemas import BuildModelParams, ExperimentIdParams, ExperimentParams, LabModelIdParams, PaperProjectParams, SpecParams
from .schemas import (CardChangesParams, CardParams, ComparisonBody, ComparisonChangesParams, ComparisonExportParams, ComparisonIdParams)
from .schemas import (LiteratureReviewBody, LiteratureReviewChangesParams, LiteratureReviewExportParams, LiteratureReviewIdParams, OutlineParams, SectionTextParams,
                      WriteParams)
from .schemas import LibrarySessionSummaryParams, SessionSummaryParams
from .schemas import AreasBody, CompareParams, NewsBody, NewsChangesParams, NewsIdParams, NewsParams, NewsSummaryParams, PlacementParams
from .schemas import RegionExplainParams, RegionsParams
from .service import DocumentApiService

PARSE_ERROR, INVALID_REQUEST, METHOD_NOT_FOUND, INVALID_PARAMS, INTERNAL = -32700, -32600, -32601, -32602, -32603
MAX_BATCH = 20


def _set_llm(service: DocumentApiService, user: str, p: LlmBody) -> dict:
    with charged_to(user, "settings"):                  # trying a model is a request too
        return service.llm.select(p.provider, p.model, p.vision_model, p.reasoning_level)


@dataclass(frozen=True)
class RpcMethod:
    params: Type[BaseModel]
    call: Callable[[DocumentApiService, str, Any], Any]


METHODS: Dict[str, RpcMethod] = {
    "system.health":        RpcMethod(NoParams, lambda s, u, p: s.health()),
    "document.register":    RpcMethod(RegisterParams, lambda s, u, p: s.register_document_b64(
                                u, p.filename, p.content_b64, p.build_graph, p.pages)),
    "llm.get":              RpcMethod(NoParams, lambda s, u, p: s.llm.describe()),
    "llm.set":              RpcMethod(LlmBody, lambda s, u, p: _set_llm(s, u, p)),
    "llm.reload_keys":      RpcMethod(NoParams, lambda s, u, p: s.llm.reload_keys()),
    "usage.set_balance":    RpcMethod(BalanceBody, lambda s, u, p: (s.usage.set_balance(p.amount), Ack())[1]),
    "usage.get":            RpcMethod(UsageParams, lambda s, u, p: s.usage.report(u, p.days, p.time_zone)),
    "llm.models":           RpcMethod(LlmModelsParams, lambda s, u, p: {"models": s.llm.models(p.provider)}),
    "embeddings.get":       RpcMethod(NoParams, lambda s, u, p: s.embeddings.describe()),
    "embeddings.set":       RpcMethod(EmbeddingsBody, lambda s, u, p: s.embeddings.choose(p.where, p.provider, p.model)),
    "ocr.get":              RpcMethod(NoParams, lambda s, u, p: s.ocr.describe()),
    "ocr.set":              RpcMethod(OcrBody, lambda s, u, p: s.ocr.choose(p.where)),
    "speech.get":           RpcMethod(NoParams, lambda s, u, p: s.speech.describe()),
    "speech.transcribe":    RpcMethod(TranscribeBody, lambda s, u, p: {"text": s.speech.transcribe(u, decode_b64(p.audio_b64, "audio_b64"),
                                                                                              p.language)}),
    "speech.say":           RpcMethod(SayBody, lambda s, u, p: {"audio_b64": base64.b64encode(s.speech.say(u, p.text, p.voice)).decode()}),
    "document.index":       RpcMethod(IndexParams, lambda s, u, p: s.index_pages(u, p.doc_id, p.up_to_page)),
    "document.list":        RpcMethod(NoParams, lambda s, u, p: s.list_documents(u)),
    "job.get":              RpcMethod(JobIdParams, lambda s, u, p: s.get_job(u, p.job_id)),
    "job.list":             RpcMethod(NoParams, lambda s, u, p: s.list_jobs(u)),
    "job.pause":            RpcMethod(JobIdParams, lambda s, u, p: s.pause_job(u, p.job_id)),
    "job.resume":           RpcMethod(JobIdParams, lambda s, u, p: s.resume_job(u, p.job_id)),
    "job.cancel":           RpcMethod(JobIdParams, lambda s, u, p: s.cancel_job(u, p.job_id)),
    "chat.send":            RpcMethod(ChatParams, lambda s, u, p: s.chat_once(u, p.doc_id, p)),
    "session.list":         RpcMethod(DocIdParams, lambda s, u, p: s.list_sessions(u, p.doc_id)),
    "session.create":       RpcMethod(SessionCreateParams, lambda s, u, p: s.create_session(u, p.doc_id, p.title)),
    "session.get":          RpcMethod(SessionIdParams, lambda s, u, p: s.get_session(u, p.doc_id, p.session_id)),
    "session.rename":       RpcMethod(SessionRenameParams, lambda s, u, p: s.rename_session(u, p.doc_id, p.session_id, p.title)),
    "session.delete":       RpcMethod(SessionIdParams, lambda s, u, p: (s.delete_session(u, p.doc_id, p.session_id), Ack())[1]),
    "session.summarize":    RpcMethod(SessionSummaryParams, lambda s, u, p: s.summarize_session(u, p.doc_id, p.session_id, p.language)),
    "note.add":             RpcMethod(NoteParams, lambda s, u, p: s.add_note(u, p.doc_id, p.session_id, p.text, p.kind)),
    "note.edit":            RpcMethod(NoteEditParams, lambda s, u, p: (s.edit_note(u, p.doc_id, p.session_id, p.note_id, p.text), Ack())[1]),
    "note.delete":          RpcMethod(NoteIdParams, lambda s, u, p: (s.delete_note(u, p.doc_id, p.session_id, p.note_id), Ack())[1]),
    "document.get":         RpcMethod(DocIdParams, lambda s, u, p: s.get_document(u, p.doc_id)),
    "document.section_at":  RpcMethod(SectionAtParams, lambda s, u, p: s.section_at(
                                u, p.doc_id, p.page, p.position)),
    "document.context":     RpcMethod(ContextParams, lambda s, u, p: s.get_context(
                                u, p.doc_id, p.section_id)),
    "document.explain":     RpcMethod(ExplainParams, lambda s, u, p: s.explain(u, p.doc_id, p)),
    "document.summarize":   RpcMethod(SummarizeParams, lambda s, u, p: s.summarize(u, p.doc_id, p)),
    "document.ask":         RpcMethod(AskParams, lambda s, u, p: s.ask(u, p.doc_id, p)),
    "document.delete":      RpcMethod(DocIdParams, lambda s, u, p: (s.delete_document(u, p.doc_id), Ack())[1]),
    "document.delete_knowledge": RpcMethod(DocIdParams, lambda s, u, p: (s.delete_knowledge(u, p.doc_id), Ack())[1]),
    "learner.review":       RpcMethod(ReviewParams, lambda s, u, p: s.learning.review(u, p.doc_id, p.limit, p.time_zone)),
    "library.chat":         RpcMethod(LibraryChatBody, lambda s, u, p: s.library.chat_once(u, p)),
    "library.session.list": RpcMethod(LibraryScopeParams, lambda s, u, p: s.library.list_sessions(u, p.collection_id)),
    "library.session.create": RpcMethod(LibrarySessionCreateBody, lambda s, u, p: s.library.create_session(u, p.title, p.collection_id)),
    "library.session.get":  RpcMethod(LibrarySessionParams, lambda s, u, p: s.library.get_session(u, p.session_id)),
    "library.session.rename": RpcMethod(LibrarySessionRenameParams, lambda s, u, p: s.library.rename_session(u, p.session_id, p.title)),
    "library.session.delete": RpcMethod(LibrarySessionParams, lambda s, u, p: (s.library.delete_session(u, p.session_id), Ack())[1]),
    "library.session.summarize": RpcMethod(LibrarySessionSummaryParams, lambda s, u, p: s.library.summarize_session(u, p.session_id, p.language)),
    "library.session.export": RpcMethod(LibraryExportParams, lambda s, u, p: s.library.export_session(u, p.session_id, p.time_zone)),
    "library.note.add":     RpcMethod(LibraryNoteParams, lambda s, u, p: s.library.add_note(u, p.session_id, p.text, p.kind)),
    "library.note.edit":    RpcMethod(LibraryNoteEditParams, lambda s, u, p: (s.library.edit_note(u, p.session_id, p.note_id, p.text), Ack())[1]),
    "library.note.delete":  RpcMethod(LibraryNoteIdParams, lambda s, u, p: (s.library.delete_note(u, p.session_id, p.note_id), Ack())[1]),
    "search.find":          RpcMethod(SearchBody, lambda s, u, p: s.search.search(u, p)),
    "review.get":           RpcMethod(TimeZoneParams, lambda s, u, p: s.learning.daily_review(u, p.time_zone)),
    "review.questions":     RpcMethod(ReviewQuestionsBody, lambda s, u, p: s.learning.review_questions(u, p)),
    "review.export":        RpcMethod(ReviewExportParams, lambda s, u, p: s.learning.export_review(u, p.doc_id)),
    "learner.history":      RpcMethod(LimitParams, lambda s, u, p: s.learning.history(u, p.doc_id, p.limit)),
    "session.export":       RpcMethod(SessionExportParams, lambda s, u, p: s.export_session(u, p.doc_id, p.session_id, p.time_zone)),
    "document.structure":   RpcMethod(DocIdParams, lambda s, u, p: s.learning.structure(u, p.doc_id)),
    "document.knowledge":   RpcMethod(KnowledgeParams, lambda s, u, p: s.learning.knowledge(u, p.doc_id, p.upto)),
    "document.terms":       RpcMethod(KnowledgeParams, lambda s, u, p: s.learning.terms(u, p.doc_id, p.upto)),
    "document.glance":      RpcMethod(DocIdParams, lambda s, u, p: s.regions.glance(u, p.doc_id)),
    "document.regions":     RpcMethod(RegionsParams, lambda s, u, p: s.regions.list(u, p.doc_id, p.page)),
    "document.region.explain": RpcMethod(RegionExplainParams, lambda s, u, p: s.regions.explain(u, p.doc_id, p.region_id, p.again, p.language)),
    "card.get":             RpcMethod(DocIdParams, lambda s, u, p: s.synthesis.card(u, p.doc_id)),
    "card.read":            RpcMethod(CardParams, lambda s, u, p: s.synthesis.read_card(u, p.doc_id, p)),
    "card.change":          RpcMethod(CardChangesParams, lambda s, u, p: s.synthesis.change_card(u, p.doc_id, p.changes)),
    "comparison.list":      RpcMethod(NoParams, lambda s, u, p: s.synthesis.comparisons(u)),
    "comparison.create":    RpcMethod(ComparisonBody, lambda s, u, p: s.synthesis.create(u, p)),
    "comparison.get":       RpcMethod(ComparisonIdParams, lambda s, u, p: s.synthesis.comparison(u, p.comparison_id)),
    "comparison.update":    RpcMethod(ComparisonChangesParams, lambda s, u, p: s.synthesis.update(u, p.comparison_id, p)),
    "comparison.delete":    RpcMethod(ComparisonIdParams, lambda s, u, p: (s.synthesis.delete(u, p.comparison_id), Ack())[1]),
    "comparison.export":    RpcMethod(ComparisonExportParams, lambda s, u, p: s.synthesis.export(u, p.comparison_id, p.format)),
    "news.get":             RpcMethod(NewsParams, lambda s, u, p: s.news.news(u, p.every, p.time_zone)),
    "news.make":            RpcMethod(NewsBody, lambda s, u, p: s.news.make(u, p)),
    "news.write":           RpcMethod(NewsSummaryParams, lambda s, u, p: s.news.write(u, p.issue_id, p)),
    "news.update":          RpcMethod(NewsChangesParams, lambda s, u, p: s.news.change(u, p.issue_id, p)),
    "news.delete":          RpcMethod(NewsIdParams, lambda s, u, p: (s.news.delete(u, p.issue_id), Ack())[1]),
    "literature.list":      RpcMethod(NoParams, lambda s, u, p: s.drafts.reviews(u)),
    "literature.create":    RpcMethod(LiteratureReviewBody, lambda s, u, p: s.drafts.create(u, p)),
    "literature.get":       RpcMethod(LiteratureReviewIdParams, lambda s, u, p: s.drafts.review(u, p.review_id)),
    "literature.update":    RpcMethod(LiteratureReviewChangesParams, lambda s, u, p: s.drafts.update(u, p.review_id, p)),
    "literature.delete":    RpcMethod(LiteratureReviewIdParams, lambda s, u, p: (s.drafts.delete(u, p.review_id), Ack())[1]),
    "literature.outline":   RpcMethod(OutlineParams, lambda s, u, p: s.drafts.outline(u, p.review_id, p)),
    "literature.write":     RpcMethod(WriteParams, lambda s, u, p: s.drafts.write(u, p.review_id, p.section_id, p)),
    "literature.change_section": RpcMethod(SectionTextParams, lambda s, u, p: s.drafts.change_section(u, p.review_id, p.section_id, p)),
    "literature.export":    RpcMethod(LiteratureReviewExportParams, lambda s, u, p: s.drafts.export(u, p.review_id, p.format, p.name)),
    "document.section_knowledge": RpcMethod(SectionParams, lambda s, u, p: s.learning.section_knowledge(u, p.doc_id, p.section_id)),
    "document.section_text": RpcMethod(SectionParams, lambda s, u, p: s.learning.section_text(u, p.doc_id, p.section_id)),
    "document.growth":      RpcMethod(DocIdParams, lambda s, u, p: s.learning.growth(u, p.doc_id)),
    "concept.prerequisites":   RpcMethod(PrerequisiteParams, lambda s, u, p: s.learning.prerequisites(u, p.doc_id, p.name, p.max_depth)),
    "concept.learning_path":   RpcMethod(LearningPathParams, lambda s, u, p: s.learning.learning_path(u, p.doc_id, p.name)),
    "concept.recommendations": RpcMethod(RecommendParams, lambda s, u, p: s.learning.recommendations(u, p.doc_id, p.name, p.limit)),
    "concept.not_same":     RpcMethod(NotSameParams, lambda s, u, p: s.learning.not_same(u, p.doc_id, p.name, p.other_doc_id)),
    "concept.known":        RpcMethod(KnownParams, lambda s, u, p: s.learning.say_known(u, p.doc_id, p.name, p.known)),
    "learner.get":          RpcMethod(DocIdParams, lambda s, u, p: s.learning.learner(u, p.doc_id)),
    "learner.diagnostic_start":  RpcMethod(DiagnosticParams, lambda s, u, p: s.learning.start_diagnostic(u, p.doc_id, p)),
    "learner.diagnostic_finish": RpcMethod(DocIdParams, lambda s, u, p: s.learning.finish_diagnostic(u, p.doc_id)),
    "learner.feedback":     RpcMethod(FeedbackParams, lambda s, u, p: s.learning.feedback(u, p.doc_id, p)),
    "learner.progress":     RpcMethod(ProgressParams, lambda s, u, p: s.learning.progress(u, p.doc_id, p.section_id)),
    "quiz.new":             RpcMethod(QuizParams, lambda s, u, p: s.learning.quiz(u, p.doc_id, p.section_id, p.count, p.language)),
    "quiz.answer":          RpcMethod(AnswerParams, lambda s, u, p: s.learning.answer(u, p.doc_id, p.question_id, p.choice)),
    "research.papers":      RpcMethod(PaperFilterParams, lambda s, u, p: s.research.papers(u, p.collection_id, p.status)),
    "research.add_paper":   RpcMethod(PaperBody, lambda s, u, p: s.research.add_paper(u, p)),
    "research.paper":       RpcMethod(PaperIdParams, lambda s, u, p: s.research.paper(u, p.paper_id)),
    "research.update_paper": RpcMethod(PaperChangesParams, lambda s, u, p: s.research.update_paper(u, p.paper_id, p)),
    "research.add_reading_time": RpcMethod(ReadingTimeParams, lambda s, u, p: s.research.add_reading_time(u, p.paper_id, p.seconds)),
    "research.delete_paper": RpcMethod(PaperIdParams, lambda s, u, p: (s.research.delete_paper(u, p.paper_id), Ack())[1]),
    "research.areas":       RpcMethod(NoParams, lambda s, u, p: s.research.areas(u)),
    "research.save_areas":  RpcMethod(AreasBody, lambda s, u, p: s.research.save_areas(u, p)),
    "research.placement":   RpcMethod(PaperIdParams, lambda s, u, p: s.research.placement(u, p.paper_id)),
    "research.compare_placement": RpcMethod(CompareParams, lambda s, u, p: s.research.compare_placement(u, p.paper_id, p)),
    "research.save_placement": RpcMethod(PlacementParams, lambda s, u, p: s.research.save_placement(u, p.paper_id, p)),
    "research.set_dependency": RpcMethod(DependencyParams, lambda s, u, p: s.research.set_dependency(u, p.paper_id, p.prerequisite_id, p)),
    "research.remove_dependency": RpcMethod(DependencyIdParams, lambda s, u, p: (
                                s.research.remove_dependency(u, p.paper_id, p.prerequisite_id), Ack())[1]),
    "research.graph":       RpcMethod(PaperGraphParams, lambda s, u, p: s.research.graph(u, p.collection_id)),
    "research.queue":       RpcMethod(NoParams, lambda s, u, p: s.research.queue(u)),
    "research.enqueue":     RpcMethod(QueueBody, lambda s, u, p: s.research.enqueue(u, p.paper_ids)),
    "research.reorder":     RpcMethod(QueueBody, lambda s, u, p: s.research.reorder(u, p.paper_ids)),
    "research.dequeue":     RpcMethod(PaperIdParams, lambda s, u, p: s.research.dequeue(u, p.paper_id)),
    "research.collections": RpcMethod(TimeZoneParams, lambda s, u, p: s.research.collections(u, p.time_zone)),
    "research.add_collection": RpcMethod(CollectionBody, lambda s, u, p: s.research.add_collection(u, p)),
    "research.update_collection": RpcMethod(CollectionChangesParams, lambda s, u, p: s.research.update_collection(u, p.collection_id, p)),
    "research.import_references": RpcMethod(ReferencesBody, lambda s, u, p: s.research.import_references(u, p)),
    "research.export_references": RpcMethod(LibraryScopeParams, lambda s, u, p: s.research.export_references(u, p.collection_id)),
    "research.groups":      RpcMethod(NoParams, lambda s, u, p: s.research.suggest_groups(u)),
    "research.delete_collection": RpcMethod(CollectionIdParams, lambda s, u, p: (s.research.delete_collection(u, p.collection_id), Ack())[1]),
    "research.progress":    RpcMethod(TimeZoneParams, lambda s, u, p: s.research.progress(u, p.time_zone)),
    "lab.status":           RpcMethod(NoParams, lambda s, u, p: s.lab.status()),
    "lab.projects":         RpcMethod(NoParams, lambda s, u, p: s.lab.projects()),
    "lab.project":          RpcMethod(DocIdParams, lambda s, u, p: s.lab.paper_project(u, p.doc_id)),
    "lab.set_project":      RpcMethod(PaperProjectParams, lambda s, u, p: s.lab.set_paper_project(u, p.doc_id, p.project)),
    "lab.extract_spec":     RpcMethod(DocIdParams, lambda s, u, p: s.lab.extract_spec(u, p.doc_id)),
    "lab.spec":             RpcMethod(DocIdParams, lambda s, u, p: s.lab.spec(u, p.doc_id)),
    "lab.update_spec":      RpcMethod(SpecParams, lambda s, u, p: s.lab.update_spec(u, p.doc_id, p.spec)),
    "lab.build_model":      RpcMethod(BuildModelParams, lambda s, u, p: s.lab.build_model(u, p.doc_id, p)),
    "lab.models":           RpcMethod(DocIdParams, lambda s, u, p: s.lab.models(u, p.doc_id)),
    "lab.remove_model":     RpcMethod(LabModelIdParams, lambda s, u, p: (s.lab.remove_model(u, p.doc_id, p.model_id), Ack())[1]),
    "lab.start_experiment": RpcMethod(ExperimentParams, lambda s, u, p: s.lab.start_experiment(u, p.doc_id, p)),
    "lab.experiments":      RpcMethod(DocIdParams, lambda s, u, p: s.lab.experiments(u, p.doc_id)),
    "lab.experiment":       RpcMethod(ExperimentIdParams, lambda s, u, p: s.lab.experiment(u, p.doc_id, p.experiment_id)),
}


def _error(id_: Any, code: int, message: str, data: Optional[dict] = None) -> dict:
    err: Dict[str, Any] = {"code": code, "message": message}
    if data:
        err["data"] = data
    return {"jsonrpc": "2.0", "error": err, "id": id_}


def _dispatch(service: DocumentApiService, user: str, req: Any) -> Optional[dict]:
    if not isinstance(req, dict) or req.get("jsonrpc") != "2.0" or not isinstance(req.get("method"), str):
        return _error(None, INVALID_REQUEST, "Invalid JSON-RPC 2.0 request.")
    notification = "id" not in req
    id_ = req.get("id")
    if id_ is not None and (isinstance(id_, bool) or not isinstance(id_, (str, int))):
        return _error(None, INVALID_REQUEST, "id must be a string, a number or null.")

    def reply(result: Any = None, error: Optional[dict] = None) -> Optional[dict]:
        return None if notification else (error or {"jsonrpc": "2.0", "result": result, "id": id_})

    name = req["method"]
    if name == "rpc.discover":
        return reply({n: {"params": m.params.model_json_schema()} for n, m in METHODS.items()})
    method = METHODS.get(name)
    if method is None:
        return reply(error=_error(id_, METHOD_NOT_FOUND, f"Method {name!r} not found."))
    raw = req.get("params", {})
    if not isinstance(raw, dict):
        return reply(error=_error(id_, INVALID_PARAMS, "params must be an object (named parameters)."))
    try:
        params = method.params.model_validate(raw)
    except ValidationError as e:
        details = [{"field": ".".join(map(str, d["loc"])), "message": d["msg"]} for d in e.errors()]
        return reply(error=_error(id_, INVALID_PARAMS, "Invalid params.",
                                  {"code": "invalid_params", "details": details}))
    try:
        result = method.call(service, user, params)
    except ServiceError as e:
        return reply(error=_error(id_, e.rpc_code, e.message, {"code": e.code}))
    except Exception:
        return reply(error=_error(id_, INTERNAL, "The server failed to process the request.",
                                  {"code": "internal_error"}))
    return reply(result.model_dump(mode="json") if isinstance(result, BaseModel) else result)


def handle_payload(service: DocumentApiService, user: str, payload: Any) -> Any:
    """Return the JSON-RPC response (dict / list), or None when nothing is to be sent back."""
    if isinstance(payload, list):
        if not payload:
            return _error(None, INVALID_REQUEST, "Empty batch.")
        if len(payload) > MAX_BATCH:
            return _error(None, INVALID_REQUEST, f"Batch too large (max {MAX_BATCH}).")
        out = [r for r in (_dispatch(service, user, item) for item in payload) if r is not None]
        return out or None
    return _dispatch(service, user, payload)


def build_rpc_router() -> APIRouter:
    router = APIRouter(dependencies=[Depends(authorize)])

    @router.post("/rpc", tags=["rpc"], include_in_schema=True)
    async def rpc(request: Request, user: str = Depends(current_user),
                  service: DocumentApiService = Depends(get_service)):
        limit = request.app.state.settings.max_upload_bytes * 4 // 3 + 4096
        body = await request.body()
        if len(body) > limit:
            raise ServiceError("file_too_large", "Request body too large.")
        try:
            payload = json.loads(body)
        except ValueError:
            return _error(None, PARSE_ERROR, "Parse error.")
        result = await run_in_threadpool(handle_payload, service, user, payload)
        return Response(status_code=204) if result is None else result

    return router
