"""The two wire protocols. Both are driven by the same ``OPERATIONS`` table, so a REST call and an
RPC call for the same operation take the same logical parameters and return the same result.

A protocol only *builds* a request and *parses* a response; the client sends it (sync or async)."""
from __future__ import annotations
import base64
import itertools
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple
from urllib.parse import quote

import httpx

from .errors import (DocExplainerError, ProtocolError, ServerError, ServerUnavailableError,
                      AuthenticationError, error_from_code)

PROTOCOLS = ("rest", "rpc")


@dataclass(frozen=True)
class Operation:
    rpc: str                       # JSON-RPC method name
    method: str                    # REST verb
    path: str                      # REST path; {name} placeholders come from the params
    query: Tuple[str, ...] = ()    # REST: params sent in the query string
    body: Tuple[str, ...] = ()     # REST: params sent as the JSON body
    upload: bool = False           # REST: multipart file upload


LIBRARY_CHAT = ("text", "collection_id", "doc_ids", "only_read", "session_id", "level", "background", "language", "visualize")
OPERATIONS: Dict[str, Operation] = {
    "health":          Operation("system.health", "GET", "/v1/health"),
    "register":        Operation("document.register", "POST", "/v1/documents", upload=True),
    "get_llm":         Operation("llm.get", "GET", "/v1/llm"),
    "set_llm":         Operation("llm.set", "PUT", "/v1/llm", body=("provider", "model", "vision_model", "reasoning_level")),
    "set_balance":     Operation("usage.set_balance", "PUT", "/v1/usage/balance", body=("amount",)),
    "usage":           Operation("usage.get", "GET", "/v1/usage", query=("days", "time_zone")),
    "reload_keys":     Operation("llm.reload_keys", "POST", "/v1/llm/keys/reload"),
    "llm_models":      Operation("llm.models", "GET", "/v1/llm/models", query=("provider",)),
    "embeddings":      Operation("embeddings.get", "GET", "/v1/embeddings"),
    "set_embeddings":  Operation("embeddings.set", "PUT", "/v1/embeddings", body=("where", "provider", "model")),
    "ocr":             Operation("ocr.get", "GET", "/v1/ocr"),
    "set_ocr":         Operation("ocr.set", "PUT", "/v1/ocr", body=("where",)),
    "speech_info":     Operation("speech.get", "GET", "/v1/speech"),
    "transcribe":      Operation("speech.transcribe", "POST", "/v1/speech/transcribe", body=("audio_b64", "language")),
    "say":             Operation("speech.say", "POST", "/v1/speech/say", body=("text", "voice")),
    "index_pages":     Operation("document.index", "POST", "/v1/documents/{doc_id}/index", body=("up_to_page",)),
    "list_documents":  Operation("document.list", "GET", "/v1/documents"),
    "get_job":         Operation("job.get", "GET", "/v1/jobs/{job_id}"),
    "list_jobs":       Operation("job.list", "GET", "/v1/jobs"),
    "get_document":    Operation("document.get", "GET", "/v1/documents/{doc_id}"),
    "section_at":      Operation("document.section_at", "GET", "/v1/documents/{doc_id}/section",
                                 query=("page", "position")),
    "context":         Operation("document.context", "GET", "/v1/documents/{doc_id}/context",
                                 query=("section_id",)),
    "explain":         Operation("document.explain", "POST", "/v1/documents/{doc_id}/explain",
                                 body=("selected_text", "section_id", "style")),
    "summarize":       Operation("document.summarize", "POST", "/v1/documents/{doc_id}/summarize",
                                 body=("selected_text", "section_id")),
    "ask":             Operation("document.ask", "POST", "/v1/documents/{doc_id}/ask",
                                 body=("question", "section_id")),
    "delete_document": Operation("document.delete", "DELETE", "/v1/documents/{doc_id}"),
    "structure":       Operation("document.structure", "GET", "/v1/documents/{doc_id}/structure"),
    "knowledge":       Operation("document.knowledge", "GET", "/v1/documents/{doc_id}/knowledge", query=("upto",)),
    "terms":           Operation("document.terms", "GET", "/v1/documents/{doc_id}/terms", query=("upto",)),
    "glance":          Operation("document.glance", "GET", "/v1/documents/{doc_id}/glance"),
    "regions":         Operation("document.regions", "GET", "/v1/documents/{doc_id}/regions", query=("page",)),
    "explain_region":  Operation("document.region.explain", "POST", "/v1/documents/{doc_id}/regions/{region_id}/explain", body=("again", "language")),
    "get_card":        Operation("card.get", "GET", "/v1/documents/{doc_id}/card"),
    "read_card":       Operation("card.read", "POST", "/v1/documents/{doc_id}/card", body=("columns", "again")),
    "change_card":     Operation("card.change", "PATCH", "/v1/documents/{doc_id}/card", body=("changes",)),
    "list_comparisons": Operation("comparison.list", "GET", "/v1/comparisons"),
    "create_comparison": Operation("comparison.create", "POST", "/v1/comparisons", body=("name", "papers", "columns", "collection_id")),
    "get_comparison":  Operation("comparison.get", "GET", "/v1/comparisons/{comparison_id}"),
    "update_comparison": Operation("comparison.update", "PATCH", "/v1/comparisons/{comparison_id}", body=("name", "papers", "columns")),
    "delete_comparison": Operation("comparison.delete", "DELETE", "/v1/comparisons/{comparison_id}"),
    "export_comparison": Operation("comparison.export", "GET", "/v1/comparisons/{comparison_id}/export", query=("format",)),
    "list_reviews":    Operation("literature.list", "GET", "/v1/reviews"),
    "create_review":   Operation("literature.create", "POST", "/v1/reviews", body=("name", "paper_ids", "collection_id", "question", "language", "words")),
    "get_literature_review": Operation("literature.get", "GET", "/v1/reviews/{review_id}"),
    "update_review":   Operation("literature.update", "PATCH", "/v1/reviews/{review_id}", body=("name", "paper_ids", "question", "language", "words", "sections")),
    "delete_review":   Operation("literature.delete", "DELETE", "/v1/reviews/{review_id}"),
    "outline_review":  Operation("literature.outline", "POST", "/v1/reviews/{review_id}/outline", body=("replace",)),
    "write_section":   Operation("literature.write", "POST", "/v1/reviews/{review_id}/sections/{section_id}/write", body=("use_notes", "own")),
    "change_section":  Operation("literature.change_section", "PATCH", "/v1/reviews/{review_id}/sections/{section_id}", body=("text", "take_new", "seen")),
    "export_review_draft": Operation("literature.export", "GET", "/v1/reviews/{review_id}/export", query=("format", "name")),
    "section_knowledge": Operation("document.section_knowledge", "GET", "/v1/documents/{doc_id}/sections/{section_id}/knowledge"),
    "section_text":    Operation("document.section_text", "GET", "/v1/documents/{doc_id}/sections/{section_id}/text"),
    "delete_knowledge": Operation("document.delete_knowledge", "DELETE", "/v1/documents/{doc_id}/knowledge"),
    "review":          Operation("learner.review", "GET", "/v1/documents/{doc_id}/review", query=("limit", "time_zone")),
    "ask_library":     Operation("library.chat", "POST", "/v1/library/chat", body=LIBRARY_CHAT),
    "ask_library_stream": Operation("library.chat", "POST", "/v1/library/chat/stream", body=LIBRARY_CHAT),
    "list_library_sessions": Operation("library.session.list", "GET", "/v1/library/sessions", query=("collection_id",)),
    "create_library_session": Operation("library.session.create", "POST", "/v1/library/sessions", body=("title", "collection_id")),
    "get_library_session": Operation("library.session.get", "GET", "/v1/library/sessions/{session_id}"),
    "rename_library_session": Operation("library.session.rename", "PATCH", "/v1/library/sessions/{session_id}", body=("title",)),
    "delete_library_session": Operation("library.session.delete", "DELETE", "/v1/library/sessions/{session_id}"),
    "summarize_library_session": Operation("library.session.summarize", "POST", "/v1/library/sessions/{session_id}/summary", body=("language",)),
    "export_library_session": Operation("library.session.export", "GET", "/v1/library/sessions/{session_id}/export", query=("time_zone",)),
    "add_library_note": Operation("library.note.add", "POST", "/v1/library/sessions/{session_id}/notes", body=("text", "kind")),
    "edit_library_note": Operation("library.note.edit", "PUT", "/v1/library/sessions/{session_id}/notes/{note_id}", body=("text",)),
    "delete_library_note": Operation("library.note.delete", "DELETE", "/v1/library/sessions/{session_id}/notes/{note_id}"),
    "search":          Operation("search.find", "GET", "/v1/search", query=("q", "kinds", "doc_id", "collection_id", "interactive", "limit")),
    "daily_review":    Operation("review.get", "GET", "/v1/review", query=("time_zone",)),
    "review_questions": Operation("review.questions", "POST", "/v1/review/questions", body=("count", "have", "anyway", "time_zone", "language")),
    "export_review":   Operation("review.export", "GET", "/v1/review/export", query=("doc_id",)),
    "history":         Operation("learner.history", "GET", "/v1/documents/{doc_id}/history", query=("limit",)),
    "export_session":  Operation("session.export", "GET", "/v1/documents/{doc_id}/sessions/{session_id}/export", query=("time_zone",)),
    "growth":          Operation("document.growth", "GET", "/v1/documents/{doc_id}/growth"),
    "prerequisites":   Operation("concept.prerequisites", "GET", "/v1/documents/{doc_id}/concepts/{name}/prerequisites",
                                 query=("max_depth",)),
    "learning_path":   Operation("concept.learning_path", "GET", "/v1/documents/{doc_id}/concepts/{name}/learning-path"),
    "recommendations": Operation("concept.recommendations", "GET", "/v1/documents/{doc_id}/concepts/{name}/recommendations",
                                 query=("limit",)),
    "not_same":        Operation("concept.not_same", "POST", "/v1/documents/{doc_id}/concepts/{name}/not-same", body=("other_doc_id",)),
    "say_known":       Operation("concept.known", "POST", "/v1/documents/{doc_id}/concepts/{name}/known", body=("known",)),
    "learner":         Operation("learner.get", "GET", "/v1/documents/{doc_id}/learner"),
    "diagnostic_start": Operation("learner.diagnostic_start", "POST", "/v1/documents/{doc_id}/diagnostic",
                                  body=("level", "known_topics", "questions", "language")),
    "diagnostic_finish": Operation("learner.diagnostic_finish", "POST", "/v1/documents/{doc_id}/diagnostic/finish"),
    "quiz_new":        Operation("quiz.new", "POST", "/v1/documents/{doc_id}/quiz", body=("section_id", "count", "language")),
    "quiz_answer":     Operation("quiz.answer", "POST", "/v1/documents/{doc_id}/quiz/{question_id}/answer", body=("choice",)),
    "feedback":        Operation("learner.feedback", "POST", "/v1/documents/{doc_id}/feedback", body=("verdict", "concept_ids")),
    "progress":        Operation("learner.progress", "POST", "/v1/documents/{doc_id}/progress", body=("section_id",)),
    "pause_job":       Operation("job.pause", "POST", "/v1/jobs/{job_id}/pause"),
    "resume_job":      Operation("job.resume", "POST", "/v1/jobs/{job_id}/resume"),
    "cancel_job":      Operation("job.cancel", "POST", "/v1/jobs/{job_id}/cancel"),
    "chat":            Operation("chat.send", "POST", "/v1/documents/{doc_id}/chat", body=("kind", "text", "section_id", "session_id", "level", "background", "language", "context", "visualize", "image")),
    # streamed over REST only (JSON-RPC is request/response): the client replays a non-streamed turn instead
    "chat_stream":     Operation("chat.send", "POST", "/v1/documents/{doc_id}/chat/stream", body=("kind", "text", "section_id", "session_id", "level", "background", "language", "context", "visualize", "image")),
    "list_sessions":   Operation("session.list", "GET", "/v1/documents/{doc_id}/sessions"),
    "create_session":  Operation("session.create", "POST", "/v1/documents/{doc_id}/sessions", body=("title",)),
    "get_session":     Operation("session.get", "GET", "/v1/documents/{doc_id}/sessions/{session_id}"),
    "rename_session":  Operation("session.rename", "PATCH", "/v1/documents/{doc_id}/sessions/{session_id}", body=("title",)),
    "delete_session":  Operation("session.delete", "DELETE", "/v1/documents/{doc_id}/sessions/{session_id}"),
    "summarize_session": Operation("session.summarize", "POST", "/v1/documents/{doc_id}/sessions/{session_id}/summary", body=("language",)),
    "add_note":        Operation("note.add", "POST", "/v1/documents/{doc_id}/sessions/{session_id}/notes", body=("text", "kind")),
    "edit_note":       Operation("note.edit", "PUT", "/v1/documents/{doc_id}/sessions/{session_id}/notes/{note_id}", body=("text",)),
    "delete_note":     Operation("note.delete", "DELETE", "/v1/documents/{doc_id}/sessions/{session_id}/notes/{note_id}"),
    "research_papers": Operation("research.papers", "GET", "/v1/research/papers", query=("collection_id", "status")),
    "add_paper": Operation("research.add_paper", "POST", "/v1/research/papers", body=("doc_id", "title", "authors", "year", "arxiv_id", "doi", "url", "pages", "status", "depth", "priority", "deadline")),
    "get_paper": Operation("research.paper", "GET", "/v1/research/papers/{paper_id}"),
    "update_paper": Operation("research.update_paper", "PATCH", "/v1/research/papers/{paper_id}", body=("title", "authors", "year", "arxiv_id", "doi", "url", "pages", "status", "depth", "priority", "deadline")),
    "add_reading_time": Operation("research.add_reading_time", "POST", "/v1/research/papers/{paper_id}/time", body=("seconds",)),
    "delete_paper": Operation("research.delete_paper", "DELETE", "/v1/research/papers/{paper_id}"),
    "research_areas": Operation("research.areas", "GET", "/v1/research/areas"),
    "save_areas": Operation("research.save_areas", "PUT", "/v1/research/areas", body=("areas", "moved")),
    "get_placement": Operation("research.placement", "GET", "/v1/research/papers/{paper_id}/placement"),
    "compare_placement": Operation("research.compare_placement", "POST", "/v1/research/papers/{paper_id}/placement/compare", body=("guess", "skip", "again")),
    "save_placement": Operation("research.save_placement", "PUT", "/v1/research/papers/{paper_id}/placement", body=("areas", "kind", "idea", "equation", "relations")),
    "set_dependency": Operation("research.set_dependency", "PUT", "/v1/research/papers/{paper_id}/prerequisites/{prerequisite_id}", body=("strength", "state", "waived", "reason")),
    "remove_dependency": Operation("research.remove_dependency", "DELETE", "/v1/research/papers/{paper_id}/prerequisites/{prerequisite_id}"),
    "paper_graph": Operation("research.graph", "GET", "/v1/research/graph", query=("collection_id",)),
    "reading_queue": Operation("research.queue", "GET", "/v1/research/queue"),
    "enqueue": Operation("research.enqueue", "POST", "/v1/research/queue", body=("paper_ids",)),
    "reorder_queue": Operation("research.reorder", "PUT", "/v1/research/queue", body=("paper_ids",)),
    "dequeue": Operation("research.dequeue", "DELETE", "/v1/research/queue/{paper_id}"),
    "list_collections": Operation("research.collections", "GET", "/v1/research/collections", query=("time_zone",)),
    "add_collection": Operation("research.add_collection", "POST", "/v1/research/collections", body=("name", "description", "objective", "target_date")),
    "update_collection": Operation("research.update_collection", "PATCH", "/v1/research/collections/{collection_id}", body=("name", "description", "objective", "target_date", "paper_ids")),
    "import_references": Operation("research.import_references", "POST", "/v1/research/references/import", body=("text", "collection_id", "dry_run")),
    "export_references": Operation("research.export_references", "GET", "/v1/research/references/export", query=("collection_id",)),
    "suggest_groups": Operation("research.groups", "GET", "/v1/research/groups"),
    "delete_collection": Operation("research.delete_collection", "DELETE", "/v1/research/collections/{collection_id}"),
    "research_progress": Operation("research.progress", "GET", "/v1/research/progress", query=("time_zone",)),
    "news":            Operation("news.get", "GET", "/v1/news", query=("every", "time_zone")),
    "make_news":       Operation("news.make", "POST", "/v1/news", body=("start", "end", "every", "papers", "counts", "language", "time_zone")),
    "write_news":      Operation("news.write", "POST", "/v1/news/{issue_id}/summary", body=("language", "time_zone")),
    "update_news":     Operation("news.update", "PATCH", "/v1/news/{issue_id}", body=("read",)),
    "delete_news":     Operation("news.delete", "DELETE", "/v1/news/{issue_id}"),
    "lab_status":      Operation("lab.status", "GET", "/v1/lab/status"),
    "lab_projects":    Operation("lab.projects", "GET", "/v1/lab/projects"),
    "lab_project":     Operation("lab.project", "GET", "/v1/documents/{doc_id}/lab/project"),
    "set_lab_project": Operation("lab.set_project", "PUT", "/v1/documents/{doc_id}/lab/project", body=("project",)),
    "extract_spec":    Operation("lab.extract_spec", "POST", "/v1/documents/{doc_id}/lab/spec"),
    "get_spec":        Operation("lab.spec", "GET", "/v1/documents/{doc_id}/lab/spec"),
    "update_spec":     Operation("lab.update_spec", "PUT", "/v1/documents/{doc_id}/lab/spec", body=("spec",)),
    "build_model":     Operation("lab.build_model", "POST", "/v1/documents/{doc_id}/lab/models", body=("role", "idea", "based_on", "name")),
    "lab_models":      Operation("lab.models", "GET", "/v1/documents/{doc_id}/lab/models"),
    "remove_lab_model": Operation("lab.remove_model", "DELETE", "/v1/documents/{doc_id}/lab/models/{model_id}"),
    "start_experiment": Operation("lab.start_experiment", "POST", "/v1/documents/{doc_id}/lab/experiments",
                                  body=("model_ids", "dataset", "seeds", "data_seed", "metric", "settings", "name")),
    "lab_experiments": Operation("lab.experiments", "GET", "/v1/documents/{doc_id}/lab/experiments"),
    "lab_experiment":  Operation("lab.experiment", "GET", "/v1/documents/{doc_id}/lab/experiments/{experiment_id}"),
}


@dataclass
class RequestSpec:
    method: str
    url: str
    params: Optional[dict] = None
    json: Any = None
    data: Optional[dict] = None
    files: Optional[dict] = None
    request_id: Any = None


def _clean(params: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in params.items() if v is not None}


def _status_error(status: int, message: str) -> DocExplainerError:
    if status in (502, 503, 504):
        return ServerUnavailableError(message, code="unavailable", status=status)
    if status == 401:
        return AuthenticationError(message, code="unauthorized", status=status)
    return ServerError(message, code="http_error", status=status)


class RestProtocol:
    name = "rest"

    def __init__(self, base_url: str):
        self._base = base_url

    def build(self, op: Operation, params: Dict[str, Any]) -> RequestSpec:
        params = _clean(params)
        path = op.path.format(**{k: quote(str(v), safe="") for k, v in params.items()})
        spec = RequestSpec(op.method, self._base + path)
        query = {k: params[k] for k in op.query if k in params}
        if query:
            spec.params = query
        if op.upload:
            spec.files = {"file": (params["filename"], params["content"])}
            spec.data = {"build_graph": "true" if params.get("build_graph", True) else "false"}
            if "pages" in params:
                spec.data["pages"] = str(params["pages"])
        elif op.body:
            spec.json = {k: params[k] for k in op.body if k in params}
        return spec

    def parse(self, response: httpx.Response, request_id: Any = None) -> Any:
        if response.is_success:
            if response.status_code == 204 or not response.content:
                return None
            try:
                return response.json()
            except ValueError:
                raise ProtocolError("The server returned a success status with a non-JSON body.",
                                    code="protocol_error", status=response.status_code)
        try:
            err = response.json()["error"]
            code, message = str(err["code"]), str(err["message"])
        except (ValueError, KeyError, TypeError):
            raise _status_error(response.status_code,
                                f"HTTP {response.status_code} from the server (not a Doc Explainer "
                                f"error response; is the URL right?)")
        raise error_from_code(code, message, status=response.status_code, details=err.get("details"))


_RPC_TO_CODE = {-32602: "invalid_params", -32001: "unauthorized", -32002: "processing_failed",
                -32003: "not_ready", -32004: "document_not_found", -32005: "file_too_large",
                -32006: "unsupported_file_type", -32008: "job_not_found", -32009: "queue_full",
                -32010: "question_not_found", -32011: "concept_not_found", -32012: "session_not_found",
                -32013: "note_not_found", -32014: "job_not_active", -32015: "nothing_to_summarize",
                -32016: "empty_summary", -32603: "internal_error"}


class RpcProtocol:
    name = "rpc"

    def __init__(self, base_url: str):
        self._url = base_url + "/rpc"
        self._ids = itertools.count(1)

    def build(self, op: Operation, params: Dict[str, Any]) -> RequestSpec:
        params = _clean(params)
        if op.upload:
            params = {"filename": params["filename"], "build_graph": params.get("build_graph", True),
                      "content_b64": base64.b64encode(params["content"]).decode("ascii"),
                      **({"pages": params["pages"]} if "pages" in params else {})}
        rid = next(self._ids)
        return RequestSpec("POST", self._url, request_id=rid,
                           json={"jsonrpc": "2.0", "method": op.rpc, "params": params, "id": rid})

    def parse(self, response: httpx.Response, request_id: Any = None) -> Any:
        # Auth and size problems are rejected before JSON-RPC dispatch, as plain HTTP errors.
        if response.status_code in (401, 413) or (not response.is_success):
            try:
                err = response.json()["error"]
                raise error_from_code(str(err["code"]), str(err["message"]), status=response.status_code)
            except (ValueError, KeyError, TypeError):
                raise _status_error(response.status_code, f"HTTP {response.status_code} from the server")
        try:
            msg = response.json()
        except ValueError:
            raise ProtocolError("The server returned a non-JSON body.", code="protocol_error",
                                status=response.status_code)
        if not isinstance(msg, dict) or msg.get("jsonrpc") != "2.0":
            raise ProtocolError("Not a JSON-RPC 2.0 response; is the URL right?", code="protocol_error")
        if "error" in msg:
            e = msg["error"] or {}
            data = e.get("data") or {}
            code = data.get("code") or _RPC_TO_CODE.get(e.get("code"), "internal_error")
            raise error_from_code(code, str(e.get("message", "RPC error")),
                                  status=response.status_code, details=data.get("details"))
        if request_id is not None and msg.get("id") != request_id:
            raise ProtocolError("Response id does not match the request id.", code="protocol_error")
        return msg.get("result")


def make_protocol(name: str, base_url: str):
    if name == "rest":
        return RestProtocol(base_url)
    if name == "rpc":
        return RpcProtocol(base_url)
    raise ValueError(f"protocol must be one of {PROTOCOLS}, got {name!r}")
