"""``DocExplainerClient`` (sync) and ``AsyncDocExplainerClient``: the one way to use the service.

    client = DocExplainerClient("http://localhost:8000", protocol="rest")   # or protocol="rpc"
    doc = client.register_document("paper.pdf")
    print(client.ask(doc.doc_id, "What is the main finding?").text)

The protocol only changes how requests travel; every method returns the same typed result either
way. Nothing is retried automatically: an explain call can take a while and is not free.

Registering a document is slow (the server calls a model for every section), so it is a background
job on the server. ``register_document`` waits for it and returns the ``Document``; use
``start_registration`` + ``get_job`` / ``wait_for_job`` to stay in control (show progress, or resume
waiting after your own program restarts).
"""
from __future__ import annotations
import asyncio
import base64
import os
import time
from pathlib import Path
import json
from typing import Any, AsyncIterator, Callable, Dict, Iterator, List, Optional, Sequence, Union

import httpx

from . import models as m
from .errors import (DocExplainerError, JobCancelledError, JobTimeoutError, ProtocolError, ServerUnavailableError, error_from_code)
from .protocols import OPERATIONS, PROTOCOLS, RequestSpec, make_protocol

DEFAULT_URL = "http://127.0.0.1:8000"
DEFAULT_TIMEOUT = 120.0  # model calls are slow
LAB_TIMEOUT = 600.0      # reading a paper's model or building it: up to a few model calls in a row
CARD_TIMEOUT = 300.0            # a whole paper goes with the request
REGION_TIMEOUT = 180.0          # a model that looks at a picture and writes a table

Style = Union[m.ExplanationStyle, Dict[str, Any]]


class _Base:
    def __init__(self, base_url: Optional[str], protocol: Optional[str], api_key: Optional[str],
                 user_id: Optional[str], timeout: float):
        self.base_url = (base_url or os.getenv("DOC_EXPLAINER_URL") or DEFAULT_URL).rstrip("/")
        self.protocol = (protocol or os.getenv("DOC_EXPLAINER_PROTOCOL") or "rest").lower()
        if self.protocol not in PROTOCOLS:
            raise ValueError(f"protocol must be one of {PROTOCOLS}, got {self.protocol!r}")
        self._proto = make_protocol(self.protocol, self.base_url)
        self._timeout = timeout
        headers = {"User-Agent": "doc-explainer-sdk/1.0", "Accept": "application/json"}
        key = api_key if api_key is not None else os.getenv("DOC_EXPLAINER_API_KEY")
        if key:
            headers["Authorization"] = f"Bearer {key}"
        if user_id:
            headers["X-User-Id"] = user_id
        self._headers = headers

    def __repr__(self) -> str:  # never includes the API key
        return f"{type(self).__name__}(base_url={self.base_url!r}, protocol={self.protocol!r})"

    # ---- request preparation / error translation shared by sync and async
    def _prepare(self, op_name: str, params: Dict[str, Any]) -> RequestSpec:
        return self._proto.build(OPERATIONS[op_name], params)

    def _kwargs(self, spec: RequestSpec) -> Dict[str, Any]:
        kw: Dict[str, Any] = {"headers": self._headers, "timeout": self._timeout}
        for name in ("params", "json", "data", "files"):
            value = getattr(spec, name)
            if value is not None:
                kw[name] = value
        return kw

    def _unavailable(self, exc: httpx.HTTPError) -> ServerUnavailableError:
        if isinstance(exc, httpx.TimeoutException):
            msg = f"The server at {self.base_url} did not answer within {self._timeout:g}s."
        else:
            msg = f"Cannot reach the Doc Explainer server at {self.base_url}. Is it running?"
        return ServerUnavailableError(msg, code="unavailable")

    @staticmethod
    def _style(style: Optional[Style]) -> Optional[dict]:
        if style is None:
            return None
        if isinstance(style, m.ExplanationStyle):
            return style.model_dump(mode="json", exclude_none=True)
        return {k: (v.value if hasattr(v, "value") else v) for k, v in style.items()}

    @staticmethod
    def _upload(source: Union[str, Path, bytes], filename: Optional[str]):
        if isinstance(source, (bytes, bytearray)):
            if not filename:
                raise ValueError("filename is required when uploading bytes")
            return filename, bytes(source)
        path = Path(source)
        return filename or path.name, path.read_bytes()

    @staticmethod
    def _section(v: Any) -> int:
        return int(v["section_id"])

    @staticmethod
    def _failed(job: "m.Job") -> DocExplainerError:
        e = job.error
        return error_from_code(e.code if e else "processing_failed",
                               e.message if e else f"Job {job.job_id} failed.")

    @staticmethod
    def _timed_out(job_id: str, job: Optional["m.Job"], timeout: float) -> JobTimeoutError:
        state = f"still {job.state}" if job else "state unknown"
        return JobTimeoutError(f"Job {job_id} was {state} after {timeout:g}s. It keeps running on "
                               f"the server; wait again with wait_for_job({job_id!r}).",
                               job_id=job_id, job=job)

    @staticmethod
    def _progress_key(job: "m.Job"):
        return (job.state, job.queue_position, job.stage)

    @staticmethod
    def _cancelled(job: "m.Job") -> DocExplainerError:
        return JobCancelledError(f"The job for {job.filename} was cancelled.", code="job_cancelled")

    def _chat_params(self, doc_id: str, text: str, kind: str, section_id: int, session_id: Optional[str],
                     level: Optional[str], context: str = "earlier",
                     visualize: bool = False, image: Optional[str] = None,
             background: str = "", language: str = "") -> Dict[str, Any]:
        if kind not in ("ask", "explain", "summarize"):
            raise ValueError("kind must be 'ask', 'explain' or 'summarize'")
        level = getattr(level, "value", level)
        if context not in ("earlier", "selection"):
            raise ValueError("context must be 'earlier' or 'selection'")
        return dict(doc_id=doc_id, kind=kind, text=text, section_id=section_id, session_id=session_id, level=level,
                    context=None if context == "earlier" else context, visualize=visualize or None, image=image, background=background or None, language=language or None)

    def _stream_spec(self, params: Dict[str, Any], operation: str = "chat_stream"):
        return self._proto.build(OPERATIONS[operation], params)

    @staticmethod
    def _library_params(text: str, collection_id: Optional[str], doc_ids: Sequence[str], only_read: bool, session_id: Optional[str],
                        level: Optional[str], background: str, visualize: bool, language: str) -> Dict[str, Any]:
        return dict(text=text, collection_id=collection_id or None, doc_ids=list(doc_ids) or None, only_read=only_read or None, session_id=session_id,
                    level=getattr(level, "value", level), background=background or None, visualize=visualize or None, language=language or None)

    @staticmethod
    def _events_of(result: "m.ChatResult") -> List["m.StreamEvent"]:
        """A turn that was not streamed, replayed as events (JSON-RPC cannot stream)."""
        return [m.StreamEvent(type="session", data={"id": result.session_id}),
                m.StreamEvent(type="delta", data={"text": result.text}),
                m.StreamEvent(type="done", data=result.model_dump(mode="json"))]

    def _sse_event(self, name: str, payload: str) -> "m.StreamEvent":
        try:
            data = json.loads(payload)
        except ValueError:
            raise ProtocolError("The server sent a malformed stream event.", code="protocol_error")
        if name == "error":
            raise error_from_code(str(data.get("code", "error")), str(data.get("message", "The reply failed.")))
        return m.StreamEvent(type=name, data=data)


class DocExplainerClient(_Base):
    """Blocking client."""

    def __init__(self, base_url: Optional[str] = None, *, protocol: Optional[str] = None,
                 api_key: Optional[str] = None, user_id: Optional[str] = None,
                 timeout: float = DEFAULT_TIMEOUT, http_client: Optional[httpx.Client] = None):
        super().__init__(base_url, protocol, api_key, user_id, timeout)
        self._owns_http = http_client is None
        self._http = http_client or httpx.Client()

    def close(self) -> None:
        if self._owns_http:
            self._http.close()

    def __enter__(self) -> "DocExplainerClient":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def _call(self, op: str, _timeout: Optional[float] = None, **params: Any) -> Any:
        spec = self._prepare(op, params)
        kwargs = self._kwargs(spec)
        if _timeout is not None:                        # a call known to take longer than most
            kwargs["timeout"] = max(_timeout, self._timeout or 0)
        try:
            response = self._http.request(spec.method, spec.url, **kwargs)
        except httpx.HTTPError as e:
            raise self._unavailable(e) from e
        return self._proto.parse(response, spec.request_id)

    # ---- API
    def health(self) -> m.Health:
        return m.Health.model_validate(self._call("health"))

    def start_registration(self, source: Union[str, Path, bytes], *, filename: Optional[str] = None,
                           build_graph: bool = True, pages: Optional[int] = None) -> m.Job:
        """Upload a document and return immediately with the background ``Job``."""
        name, content = self._upload(source, filename)
        return m.Job.model_validate(self._call(
            "register", filename=name, content=content, build_graph=build_graph, pages=pages))

    def get_job(self, job_id: str) -> m.Job:
        return m.Job.model_validate(self._call("get_job", job_id=job_id))

    def list_jobs(self) -> List[m.Job]:
        return [m.Job.model_validate(j) for j in self._call("list_jobs")["jobs"]]

    def wait_for_job(self, job_id: str, *, timeout: Optional[float] = None,
                     poll_interval: float = 0.5, max_poll_interval: float = 5.0,
                     on_update: Optional[Callable[[m.Job], None]] = None,
                     max_poll_errors: int = 3) -> m.Job:
        """Poll until the job finishes and return it. Raises the matching error if it failed.

        ``timeout=None`` waits as long as it takes (registration can take many minutes). Polling
        backs off from ``poll_interval`` to ``max_poll_interval``. ``on_update`` is called whenever
        the state or queue position changes. Up to ``max_poll_errors`` consecutive "server
        unreachable or queue-full" answers are tolerated, so a brief restart does not abort a long wait.
        """
        deadline = None if timeout is None else time.monotonic() + timeout
        interval, errors, last, job = poll_interval, 0, None, None
        while True:
            try:
                job, errors = self.get_job(job_id), 0
            except ServerUnavailableError:
                errors += 1
                if errors > max_poll_errors:
                    raise
            else:
                if on_update and self._progress_key(job) != last:
                    on_update(job)
                last = self._progress_key(job)
                if job.done:
                    if job.state == "failed":
                        raise self._failed(job)
                    if job.state == "cancelled":
                        raise self._cancelled(job)
                    return job
            if deadline is not None and time.monotonic() >= deadline:
                raise self._timed_out(job_id, job, timeout)
            time.sleep(interval if deadline is None else max(0.0, min(interval, deadline - time.monotonic())))
            interval = min(interval * 1.5, max_poll_interval)

    def register_document(self, source: Union[str, Path, bytes], *, filename: Optional[str] = None,
                          build_graph: bool = True, pages: Optional[int] = None,
                          timeout: Optional[float] = None,
                          poll_interval: float = 0.5,
                          on_update: Optional[Callable[[m.Job], None]] = None) -> m.Document:
        """Upload a document and wait until the server has processed it.

        Identical content that is already registered returns its ``Document`` straight away.
        Raises ``JobTimeoutError`` (job keeps running) if ``timeout`` seconds pass first.
        """
        job = self.start_registration(source, filename=filename, build_graph=build_graph, pages=pages)
        if on_update:
            on_update(job)
        if not job.done:
            job = self.wait_for_job(job.job_id, timeout=timeout, poll_interval=poll_interval,
                                    on_update=on_update)
        elif job.state == "failed":
            raise self._failed(job)
        elif job.state == "cancelled":
            raise self._cancelled(job)
        return job.document

    def list_documents(self) -> List[m.Document]:
        return [m.Document.model_validate(d) for d in self._call("list_documents")["documents"]]

    def get_document(self, doc_id: str) -> m.Document:
        return m.Document.model_validate(self._call("get_document", doc_id=doc_id))

    def get_section_id(self, doc_id: str, page: int, position: int) -> int:
        return self._section(self._call("section_at", doc_id=doc_id, page=page, position=position))

    def get_context(self, doc_id: str, section_id: int = 0) -> m.Context:
        return m.Context.model_validate(self._call("context", doc_id=doc_id, section_id=section_id))

    def explain(self, doc_id: str, text: str, *, section_id: int = 0,
                style: Optional[Style] = None) -> m.ExplanationResult:
        return m.ExplanationResult.model_validate(self._call(
            "explain", doc_id=doc_id, selected_text=text, section_id=section_id,
            style=self._style(style)))

    def summarize(self, doc_id: str, text: str, *, section_id: int = 0) -> m.ExplanationResult:
        return m.ExplanationResult.model_validate(self._call(
            "summarize", doc_id=doc_id, selected_text=text, section_id=section_id))

    def ask(self, doc_id: str, question: str, *, section_id: int = 0) -> m.ExplanationResult:
        return m.ExplanationResult.model_validate(self._call(
            "ask", doc_id=doc_id, question=question, section_id=section_id))

    def delete_document(self, doc_id: str) -> None:
        self._call("delete_document", doc_id=doc_id)

    # ---- job control
    def pause_job(self, job_id: str) -> m.Job:
        """Stop at the next step and keep the work. A paused job stays on the server (also across a restart)."""
        return m.Job.model_validate(self._call("pause_job", job_id=job_id))

    def resume_job(self, job_id: str) -> m.Job:
        return m.Job.model_validate(self._call("resume_job", job_id=job_id))

    def cancel_job(self, job_id: str) -> m.Job:
        """Stop and discard the work."""
        return m.Job.model_validate(self._call("cancel_job", job_id=job_id))

    # ---- the conversation
    def chat(self, doc_id: str, text: str, *, kind: str = "ask", section_id: int = 0, session_id: Optional[str] = None,
             level: Optional[str] = None,
             context: str = "earlier", visualize: bool = False, image: Optional[str] = None,
             background: str = "", language: str = "") -> m.ChatResult:
        """One turn, answered in one piece and recorded in a session (the one used last unless ``session_id`` is given).
        ``language``: of the answer, by its name; "" = that of the document."""
        return m.ChatResult.model_validate(self._call("chat", **self._chat_params(doc_id, text, kind, section_id, session_id, level, context, visualize, image, background, language)))

    def chat_stream(self, doc_id: str, text: str, *, kind: str = "ask", section_id: int = 0,
                    session_id: Optional[str] = None, level: Optional[str] = None,
             context: str = "earlier", visualize: bool = False, image: Optional[str] = None,
             background: str = "", language: str = "") -> Iterator[m.StreamEvent]:
        """One turn as it happens: ``session``, ``status`` (what the tutor is doing), ``delta`` (text as it is written),
        then ``done`` (the complete ``ChatResult``). Over JSON-RPC, which cannot stream, the same events arrive at once."""
        params = self._chat_params(doc_id, text, kind, section_id, session_id, level, context, visualize, image, background, language)
        if self.protocol != "rest":
            yield from self._events_of(self.chat(doc_id, text, kind=kind, section_id=section_id, session_id=session_id, level=level, context=context, visualize=visualize, image=image, background=background, language=language))
            return
        yield from self._events(self._stream_spec(params))

    def _events(self, spec) -> Iterator[m.StreamEvent]:
        try:
            with self._http.stream(spec.method, spec.url, json=spec.json, headers=self._headers, timeout=self._timeout) as response:
                if not response.is_success:
                    response.read()
                    self._proto.parse(response)
                name = ""
                for line in response.iter_lines():
                    if line.startswith("event: "):
                        name = line[7:].strip()
                    elif line.startswith("data: "):
                        yield self._sse_event(name, line[6:])
        except httpx.HTTPError as e:
            raise self._unavailable(e) from e

    def list_sessions(self, doc_id: str) -> List[m.Session]:
        return [m.Session.model_validate(s) for s in self._call("list_sessions", doc_id=doc_id)["sessions"]]

    def create_session(self, doc_id: str, title: str = "") -> m.Session:
        return m.Session.model_validate(self._call("create_session", doc_id=doc_id, title=title))

    def get_session(self, doc_id: str, session_id: str) -> m.SessionDetail:
        """The conversation so far, with its notes and summaries."""
        return m.SessionDetail.model_validate(self._call("get_session", doc_id=doc_id, session_id=session_id))

    def rename_session(self, doc_id: str, session_id: str, title: str) -> m.Session:
        return m.Session.model_validate(self._call("rename_session", doc_id=doc_id, session_id=session_id, title=title))

    def delete_session(self, doc_id: str, session_id: str) -> None:
        self._call("delete_session", doc_id=doc_id, session_id=session_id)

    def add_note(self, doc_id: str, session_id: str, text: str, kind: str = "note") -> m.Note:
        return m.Note.model_validate(self._call("add_note", doc_id=doc_id, session_id=session_id, text=text, kind=kind))

    def edit_note(self, doc_id: str, session_id: str, note_id: str, text: str) -> None:
        self._call("edit_note", doc_id=doc_id, session_id=session_id, note_id=note_id, text=text)

    def delete_note(self, doc_id: str, session_id: str, note_id: str) -> None:
        self._call("delete_note", doc_id=doc_id, session_id=session_id, note_id=note_id)

    def summarize_session(self, doc_id: str, session_id: str, language: str = "") -> m.Note:
        """Have the tutor write a summary of the conversation; it is kept as a note of the session."""
        return m.Note.model_validate(self._call("summarize_session", doc_id=doc_id, session_id=session_id, language=language or None))

    # ---- several documents at once: a collection or the whole library
    def ask_library(self, text: str, *, collection_id: Optional[str] = None, doc_ids: Sequence[str] = (), only_read: bool = False,
                    session_id: Optional[str] = None, level: Optional[str] = None, background: str = "", visualize: bool = False,
                    language: str = "") -> m.ChatResult:
        """One question to the documents ``doc_ids``, else to a collection, else to all. ``only_read``: nothing after the reader's position in each.
        ``coverage`` of the result says which ones could be searched; each citation names its document."""
        return m.ChatResult.model_validate(self._call("ask_library", **self._library_params(
            text, collection_id, doc_ids, only_read, session_id, level, background, visualize, language)))

    def ask_library_stream(self, text: str, *, collection_id: Optional[str] = None, doc_ids: Sequence[str] = (), only_read: bool = False,
                           session_id: Optional[str] = None, level: Optional[str] = None, background: str = "",
                           visualize: bool = False, language: str = "") -> Iterator[m.StreamEvent]:
        """``ask_library`` as it happens; the events are those of ``chat_stream``."""
        params = self._library_params(text, collection_id, doc_ids, only_read, session_id, level, background, visualize, language)
        if self.protocol != "rest":
            for ev in self._events_of(m.ChatResult.model_validate(self._call("ask_library", **params))):
                yield ev
            return
        for ev in self._events(self._stream_spec(params, "ask_library_stream")):
            yield ev

    def list_library_sessions(self, collection_id: Optional[str] = None) -> List[m.Session]:
        """The conversations about a collection, or (without one) about the library."""
        return [m.Session.model_validate(s) for s in (self._call("list_library_sessions", collection_id=collection_id or None))["sessions"]]

    def create_library_session(self, title: str = "", collection_id: Optional[str] = None) -> m.Session:
        return m.Session.model_validate(self._call("create_library_session", title=title, collection_id=collection_id or None))

    def get_library_session(self, session_id: str) -> m.SessionDetail:
        return m.SessionDetail.model_validate(self._call("get_library_session", session_id=session_id))

    def rename_library_session(self, session_id: str, title: str) -> m.Session:
        return m.Session.model_validate(self._call("rename_library_session", session_id=session_id, title=title))

    def delete_library_session(self, session_id: str) -> None:
        self._call("delete_library_session", session_id=session_id)

    def summarize_library_session(self, session_id: str, language: str = "") -> m.Note:
        return m.Note.model_validate(self._call("summarize_library_session", session_id=session_id, language=language or None))

    def export_library_session(self, session_id: str, time_zone: Optional[str] = None) -> m.Export:
        return m.Export.model_validate(self._call("export_library_session", session_id=session_id, time_zone=time_zone))

    def add_library_note(self, session_id: str, text: str, kind: str = "note") -> m.Note:
        return m.Note.model_validate(self._call("add_library_note", session_id=session_id, text=text, kind=kind))

    def edit_library_note(self, session_id: str, note_id: str, text: str) -> None:
        self._call("edit_library_note", session_id=session_id, note_id=note_id, text=text)

    def delete_library_note(self, session_id: str, note_id: str) -> None:
        self._call("delete_library_note", session_id=session_id, note_id=note_id)

    # ---- the document's structure and knowledge
    def get_structure(self, doc_id: str) -> m.Structure:
        return m.Structure.model_validate(self._call("structure", doc_id=doc_id))

    def get_knowledge(self, doc_id: str, upto: Optional[int] = None) -> m.Knowledge:
        """The knowledge graph as a reader at reading position ``upto`` would know it (default: all of it)."""
        return m.Knowledge.model_validate(self._call("knowledge", doc_id=doc_id, upto=upto))

    def get_terms(self, doc_id: str, upto: Optional[int] = None) -> List[m.Term]:
        """The concepts met up to reading position ``upto`` (default: all), with the definition and place the text has given by then."""
        return m.Terms.model_validate(self._call("terms", doc_id=doc_id, upto=upto)).terms

    def glance(self, doc_id: str) -> m.Glance:
        """Abstract, conclusion and main figure of a paper, for a quick pass. No request to the model."""
        return m.Glance.model_validate(self._call("glance", doc_id=doc_id))

    def get_regions(self, doc_id: str, page: int) -> List[m.Region]:
        """The equations, figures and tables on a page (from 1) of a PDF; none for other formats."""
        return m.Regions.model_validate(self._call("regions", doc_id=doc_id, page=page)).regions

    def explain_region(self, doc_id: str, region_id: str, again: bool = False, *, language: str = "",
                       timeout: float = REGION_TIMEOUT) -> m.RegionExplanation:
        """What the parts of an equation, figure or table mean, and where the document says so. The first request asks the model; the
        answer is kept. ``again`` asks it once more."""
        return m.RegionExplanation.model_validate(self._call("explain_region", _timeout=timeout, doc_id=doc_id, region_id=region_id, again=again,
                                                              language=language or None))

    def get_card(self, doc_id: str) -> m.Card:
        """What has been read from a paper so far. A column that is not there has not been read."""
        return m.Card.model_validate(self._call("get_card", doc_id=doc_id))

    def read_card(self, doc_id: str, columns: Optional[List[str]] = None, again: bool = False, *, timeout: float = CARD_TIMEOUT) -> m.Card:
        """Read a paper for the ``columns`` that are missing (default: the six of every card; or questions of your own): one request to the
        model, or none. ``again``: also for those that are there, except what the reader wrote."""
        return m.Card.model_validate(self._call("read_card", _timeout=timeout, doc_id=doc_id, columns=columns, again=again))

    def change_card(self, doc_id: str, changes: Dict[str, Optional[str]]) -> m.Card:
        """The reader's own text for a column; empty or None takes it away."""
        return m.Card.model_validate(self._call("change_card", doc_id=doc_id, changes=changes))

    def list_comparisons(self) -> List[m.ComparisonInfo]:
        return [m.ComparisonInfo.model_validate(c) for c in (self._call("list_comparisons"))["comparisons"]]

    def create_comparison(self, name: str, papers: List[Dict[str, str]], columns: Optional[List[str]] = None,
                          collection_id: Optional[str] = None) -> m.Comparison:
        """``papers``: ``{"paper_id": ...}`` or ``{"doc_id": ...}`` for each. Nothing is read; ``missing`` says what ``read_card`` has to be asked for."""
        return m.Comparison.model_validate(self._call("create_comparison", name=name, papers=papers, columns=columns, collection_id=collection_id))

    def get_comparison(self, comparison_id: str) -> m.Comparison:
        return m.Comparison.model_validate(self._call("get_comparison", comparison_id=comparison_id))

    def update_comparison(self, comparison_id: str, name: Optional[str] = None, papers: Optional[List[Dict[str, str]]] = None,
                          columns: Optional[List[str]] = None) -> m.Comparison:
        return m.Comparison.model_validate(self._call("update_comparison", comparison_id=comparison_id, name=name, papers=papers, columns=columns))

    def delete_comparison(self, comparison_id: str) -> None:
        """The cards of its papers stay."""
        self._call("delete_comparison", comparison_id=comparison_id)

    def export_comparison(self, comparison_id: str, format: str = "md") -> m.ComparisonFile:
        """``format``: "md" or "csv"."""
        return m.ComparisonFile.model_validate(self._call("export_comparison", comparison_id=comparison_id, format=format))

    def list_reviews(self) -> List[m.LiteratureReviewInfo]:
        """Drafts of literature reviews."""
        return [m.LiteratureReviewInfo.model_validate(r) for r in (self._call("list_reviews"))["reviews"]]

    def create_review(self, name: str, paper_ids: List[str], collection_id: Optional[str] = None, question: Optional[str] = None,
                      language: Optional[str] = None, words: Optional[int] = None) -> m.LiteratureReview:
        return m.LiteratureReview.model_validate(self._call("create_review", name=name, paper_ids=paper_ids, collection_id=collection_id, question=question,
                                                               language=language, words=words))

    def get_literature_review(self, review_id: str) -> m.LiteratureReview:
        return m.LiteratureReview.model_validate(self._call("get_literature_review", review_id=review_id))

    def update_review(self, review_id: str, name: Optional[str] = None, paper_ids: Optional[List[str]] = None, question: Optional[str] = None,
                      language: Optional[str] = None, words: Optional[int] = None, sections: Optional[List[Dict[str, Any]]] = None) -> m.LiteratureReview:
        """``sections``: the whole outline in its order, each {id, title, point, papers}; a known id keeps its text."""
        return m.LiteratureReview.model_validate(self._call("update_review", review_id=review_id, name=name, paper_ids=paper_ids, question=question,
                                                               language=language, words=words, sections=sections))

    def delete_review(self, review_id: str) -> None:
        self._call("delete_review", review_id=review_id)

    def outline_review(self, review_id: str, replace: bool = False, *, timeout: float = CARD_TIMEOUT) -> m.LiteratureReview:
        """One request to the model. ``replace``: also if sections have a text, which is lost then."""
        return m.LiteratureReview.model_validate(self._call("outline_review", _timeout=timeout, review_id=review_id, replace=replace))

    def write_section(self, review_id: str, section_id: str, use_notes: bool = False, own: Optional[List[Dict[str, Any]]] = None, *,
                      timeout: float = CARD_TIMEOUT) -> m.LiteratureReview:
        """One request to the model. ``own``: highlights and notes ({doc_id, text, note, page}), used for this request and not stored. If the section has a
        text, the new one waits in ``new_text``."""
        return m.LiteratureReview.model_validate(self._call("write_section", _timeout=timeout, review_id=review_id, section_id=section_id, use_notes=use_notes, own=own))

    def change_section(self, review_id: str, section_id: str, text: Optional[str] = None, take_new: Optional[bool] = None,
                       seen: Optional[List[str]] = None) -> m.LiteratureReview:
        """The reader's text, the choice between two texts, or marks that were looked at."""
        return m.LiteratureReview.model_validate(self._call("change_section", review_id=review_id, section_id=section_id, text=text, take_new=take_new, seen=seen))

    def export_review_draft(self, review_id: str, format: str = "md", name: Optional[str] = None) -> m.LiteratureReviewFile:
        """``format``: "md" (Pandoc) or "tex". ``name``: of the files, without an ending."""
        return m.LiteratureReviewFile.model_validate(self._call("export_review_draft", review_id=review_id, format=format, name=name))

    def get_section_knowledge(self, doc_id: str, section_id: int) -> m.SectionKnowledge:
        return m.SectionKnowledge.model_validate(self._call("section_knowledge", doc_id=doc_id, section_id=section_id))

    def get_section_text(self, doc_id: str, section_id: int) -> m.SectionText:
        """The text of a section and its subsections."""
        return m.SectionText.model_validate(self._call("section_text", doc_id=doc_id, section_id=section_id))

    def get_llm(self) -> m.LlmInfo:
        """The server's language model and the providers it can use."""
        return m.LlmInfo.model_validate(self._call("get_llm"))

    def set_llm(self, provider: str, model: Optional[str] = None, vision_model: Optional[str] = None,
                reasoning_level: Optional[str] = None) -> m.LlmInfo:
        """Switch the server's model (None = the provider's default). Fails, changing nothing, if it does not answer."""
        return m.LlmInfo.model_validate(self._call("set_llm", provider=provider, model=model, vision_model=vision_model,
                                                   reasoning_level=reasoning_level))

    def reload_keys(self) -> m.LlmInfo:
        """The server reads the keys file the app wrote on its computer again (no key is sent); the model in use takes its key now."""
        return m.LlmInfo.model_validate(self._call("reload_keys"))

    def llm_models(self, provider: str) -> List[m.LlmModel]:
        """The models a provider offers, with prices where it lists them."""
        return [m.LlmModel.model_validate(x) for x in self._call("llm_models", provider=provider)["models"]]

    def embeddings(self) -> m.EmbeddingsInfo:
        """Where documents are embedded for searching, how many there are, and what embedding them online would cost."""
        return m.EmbeddingsInfo.model_validate(self._call("embeddings"))

    def set_embeddings(self, where: str, provider: Optional[str] = None, model: Optional[str] = None) -> m.EmbeddingsInfo:
        """``local`` or ``online`` (None = the chat model's provider, its embedding_model). Tried first; then every document is embedded again."""
        return m.EmbeddingsInfo.model_validate(self._call("set_embeddings", where=where, provider=provider, model=model))

    def ocr(self) -> m.OcrInfo:
        """Who reads scanned pages: on this computer, or the vision model (and roughly what a page costs)."""
        return m.OcrInfo.model_validate(self._call("ocr"))

    def set_ocr(self, where: str) -> m.OcrInfo:
        """``local`` or ``online``; applies to the next scanned page."""
        return m.OcrInfo.model_validate(self._call("set_ocr", where=where))

    def speech_info(self) -> m.SpeechInfo:
        """Speech to text and reading aloud through the chat model's provider: the models and their prices."""
        return m.SpeechInfo.model_validate(self._call("speech_info"))

    def transcribe(self, audio: bytes, language: Optional[str] = None) -> str:
        """The text of a recorded question (a WAV file, at most two minutes), by the provider. ``language``: ISO 639-1, None = found out."""
        return self._call("transcribe", audio_b64=base64.b64encode(audio).decode(), language=language)["text"]

    def say(self, text: str, voice: Optional[str] = None) -> bytes:
        """``text`` read aloud by the provider, as a WAV file."""
        return base64.b64decode(self._call("say", text=text, voice=voice)["audio_b64"])

    def usage(self, days: int = 0, time_zone: Optional[str] = None) -> m.UsageReport:
        """What the language model cost: in total and by day, document, conversation, activity and model. ``days``: today and
        the days before it, 0 = everything. ``time_zone`` ("Asia/Kolkata"): where the reader's days begin."""
        return m.UsageReport.model_validate(self._call("usage", days=days, time_zone=time_zone))

    def set_balance(self, amount: Optional[float]) -> None:
        """Note how many US dollars are left in the provider's account now, as its website says; None = forget it. ``usage`` then
        tells what is left as it is spent."""
        self._call("set_balance", amount=amount)

    # ---- research journey
    def research_papers(self, collection_id: Optional[str] = None, status: Optional[str] = None) -> List[m.Paper]:
        """The papers of the reader, or of one collection in learning order."""
        return [m.Paper.model_validate(x) for x in (self._call("research_papers", collection_id=collection_id, status=status))["papers"]]

    def add_paper(self, *, doc_id: Optional[str] = None, title: Optional[str] = None, authors: Optional[str] = None,
                  year: Optional[int] = None, arxiv_id: Optional[str] = None, doi: Optional[str] = None, url: Optional[str] = None,
                  pages: Optional[int] = None, status: Optional[str] = None, depth: Optional[str] = None, priority: Optional[str] = None,
                  deadline: Optional[str] = None) -> m.Paper:
        """Add a paper by title, or from a document of the library (``doc_id``). One that is already there is completed, not repeated."""
        return m.Paper.model_validate(self._call("add_paper", doc_id=doc_id, title=title, authors=authors, year=year, arxiv_id=arxiv_id,
            doi=doi, url=url, pages=pages, status=status, depth=depth, priority=priority, deadline=deadline))

    def get_paper(self, paper_id: str) -> m.PaperDetail:
        """A paper, what it builds on and what builds on it."""
        return m.PaperDetail.model_validate(self._call("get_paper", paper_id=paper_id))

    def update_paper(self, paper_id: str, *, title: Optional[str] = None, authors: Optional[str] = None, year: Optional[int] = None,
                     arxiv_id: Optional[str] = None, doi: Optional[str] = None, url: Optional[str] = None, pages: Optional[int] = None,
                     status: Optional[str] = None, depth: Optional[str] = None, priority: Optional[str] = None,
                     deadline: Optional[str] = None) -> m.Paper:
        """Change what is given; an empty text clears a field."""
        return m.Paper.model_validate(self._call("update_paper", paper_id=paper_id, title=title, authors=authors, year=year,
            arxiv_id=arxiv_id, doi=doi, url=url, pages=pages, status=status, depth=depth, priority=priority, deadline=deadline))

    def add_reading_time(self, paper_id: str, seconds: float) -> m.Paper:
        """The reader has just read for so long (up to an hour at a time). Starts a paper that was waiting."""
        return m.Paper.model_validate(self._call("add_reading_time", paper_id=paper_id, seconds=seconds))

    def delete_paper(self, paper_id: str) -> None:
        """Forget a paper, its dependencies and its reading time. Its document stays."""
        self._call("delete_paper", paper_id=paper_id)

    def research_areas(self) -> List[m.Area]:
        """The parts of the field, as the reader divides it."""
        return [m.Area.model_validate(x) for x in (self._call("research_areas"))["areas"]]

    def save_areas(self, areas: List[Dict[str, str]], moved: Optional[Dict[str, str]] = None) -> List[m.Area]:
        """The whole list: ``{id, name, question, search}``, without ``id`` for a new one. ``moved``: an area taken away -> where its papers go."""
        return [m.Area.model_validate(x) for x in (self._call("save_areas", areas=areas, moved=moved))["areas"]]

    def get_placement(self, paper_id: str) -> m.Placement:
        """Where a paper belongs: the reader's guess, what was found in the paper, and what the reader decided, as far as they are there."""
        return m.Placement.model_validate(self._call("get_placement", paper_id=paper_id))

    def compare_placement(self, paper_id: str, guess: Optional[Dict[str, Any]] = None, *, skip: Optional[bool] = None,
                          again: Optional[bool] = None, timeout: float = 600.0) -> m.Placement:
        """Keep the guess (``areas``, ``kind``, ``idea``, ``earlier``), then read the paper: at most one model request. The guess is not sent to the model."""
        return m.Placement.model_validate(self._call("compare_placement", _timeout=timeout, paper_id=paper_id, guess=guess, skip=skip, again=again))

    def save_placement(self, paper_id: str, *, areas: Optional[List[str]] = None, kind: Optional[str] = None, idea: Optional[str] = None,
                       equation: Optional[str] = None, relations: Optional[List[Dict[str, Any]]] = None) -> m.Placement:
        """What the reader decided. ``relations`` (``earlier_id`` or ``title``, ``relation``, ``change``) replaces those of before."""
        return m.Placement.model_validate(self._call("save_placement", paper_id=paper_id, areas=areas, kind=kind, idea=idea,
            equation=equation, relations=relations))

    def set_dependency(self, paper_id: str, prerequisite_id: str, *, strength: Optional[str] = None, state: Optional[str] = None,
                       waived: Optional[bool] = None, reason: Optional[str] = None) -> m.Dependency:
        """``paper_id`` builds on ``prerequisite_id``. Refused if it would close a cycle."""
        return m.Dependency.model_validate(self._call("set_dependency", paper_id=paper_id, prerequisite_id=prerequisite_id,
            strength=strength, state=state, waived=waived, reason=reason))

    def remove_dependency(self, paper_id: str, prerequisite_id: str) -> None:
        """Forget a dependency."""
        self._call("remove_dependency", paper_id=paper_id, prerequisite_id=prerequisite_id)

    def paper_graph(self, collection_id: Optional[str] = None) -> m.PaperGraph:
        """Papers in reading order, with their dependencies."""
        return m.PaperGraph.model_validate(self._call("paper_graph", collection_id=collection_id))

    def reading_queue(self) -> List[m.QueueItem]:
        """The reading queue in the reader's own order."""
        return [m.QueueItem.model_validate(x) for x in (self._call("reading_queue"))["items"]]

    def enqueue(self, paper_ids: List[str]) -> List[m.QueueItem]:
        """Add papers at the end, in reading order; returns the queue."""
        return [m.QueueItem.model_validate(x) for x in (self._call("enqueue", paper_ids=list(paper_ids)))["items"]]

    def reorder_queue(self, paper_ids: List[str]) -> List[m.QueueItem]:
        """Set the order; dependencies do not change. Returns the queue."""
        return [m.QueueItem.model_validate(x) for x in (self._call("reorder_queue", paper_ids=list(paper_ids)))["items"]]

    def dequeue(self, paper_id: str) -> List[m.QueueItem]:
        """Take a paper out of the queue; returns the queue."""
        return [m.QueueItem.model_validate(x) for x in (self._call("dequeue", paper_id=paper_id))["items"]]

    def list_collections(self, time_zone: Optional[str] = None) -> List[m.Collection]:
        """The collections, each with its progress."""
        return [m.Collection.model_validate(x) for x in (self._call("list_collections", time_zone=time_zone))["collections"]]

    def add_collection(self, name: str, *, description: Optional[str] = None, objective: Optional[str] = None,
                       target_date: Optional[str] = None) -> m.Collection:
        """A new, empty collection."""
        return m.Collection.model_validate(self._call("add_collection", name=name, description=description, objective=objective,
            target_date=target_date))

    def update_collection(self, collection_id: str, *, name: Optional[str] = None, description: Optional[str] = None,
                          objective: Optional[str] = None, target_date: Optional[str] = None,
                          paper_ids: Optional[List[str]] = None) -> m.Collection:
        """Change what is given; ``paper_ids`` replaces the papers and their learning order."""
        return m.Collection.model_validate(self._call("update_collection", collection_id=collection_id, name=name, description=description,
            objective=objective, target_date=target_date, paper_ids=paper_ids))

    def delete_collection(self, collection_id: str) -> None:
        """Delete a collection; its papers stay."""
        self._call("delete_collection", collection_id=collection_id)

    def import_references(self, text: str, collection_id: Optional[str] = None, dry_run: bool = True) -> m.ReferencesRead:
        """The papers of a BibTeX file. ``dry_run`` (the default) only says what would happen; of papers that are there only empty fields are filled."""
        return m.ReferencesRead.model_validate(self._call("import_references", collection_id=collection_id, text=text, dry_run=dry_run))

    def export_references(self, collection_id: Optional[str] = None) -> m.ReferencesFile:
        """All papers, or a collection, as BibTeX. A paper keeps its key for good."""
        return m.ReferencesFile.model_validate(self._call("export_references", collection_id=collection_id))

    def suggest_groups(self) -> m.GroupSuggestions:
        """Where the papers that are in no collection could go. Worked out on the server, which changes nothing."""
        return m.GroupSuggestions.model_validate(self._call("suggest_groups"))

    def research_progress(self, time_zone: Optional[str] = None) -> m.ResearchProgress:
        """Progress over all papers, each counted once. ``time_zone`` ("Asia/Kolkata"): where the reader's weeks begin."""
        return m.ResearchProgress.model_validate(self._call("research_progress", time_zone=time_zone))

    # ---- what happened in the field (D22)
    def news(self, every: str = "week", time_zone: Optional[str] = None) -> m.News:
        """The issues, how many are unread, and ``due``: what to ask the public services for. ``every``: week | half."""
        return m.News.model_validate(self._call("news", every=every, time_zone=time_zone))

    def make_news(self, start: str, end: str, *, every: str = "week", papers: Optional[List[Dict[str, Any]]] = None, counts: Optional[List[Dict[str, Any]]] = None,
                  language: Optional[str] = None, time_zone: Optional[str] = None, timeout: float = 600.0) -> m.NewsIssue:
        """The issue of the days that are due. ``papers``: arxiv_id, title, abstract, votes, comments (None = that service did not answer);
        ``counts``: area_id, new, before. One request to the model."""
        return m.NewsIssue.model_validate(self._call("make_news", _timeout=timeout, start=start, end=end, every=every, papers=papers, counts=counts or [],
                                                     language=language, time_zone=time_zone))

    def write_news(self, issue_id: str, *, language: Optional[str] = None, time_zone: Optional[str] = None, timeout: float = 600.0) -> m.NewsIssue:
        """Write a summary that is missing."""
        return m.NewsIssue.model_validate(self._call("write_news", _timeout=timeout, issue_id=issue_id, language=language, time_zone=time_zone))

    def update_news(self, issue_id: str, read: bool) -> m.NewsIssue:
        return m.NewsIssue.model_validate(self._call("update_news", issue_id=issue_id, read=read))

    def delete_news(self, issue_id: str) -> None:
        """Its days do not come again."""
        self._call("delete_news", issue_id=issue_id)

    # ---- the lab: from a paper to a model in Modelwright (D09)
    def lab_status(self) -> m.LabStatus:
        """Whether Modelwright answers, and what it can train."""
        return m.LabStatus.model_validate(self._call("lab_status"))

    def lab_projects(self) -> List[m.LabProject]:
        """The Modelwright projects the server's token can open, with its role in each."""
        return [m.LabProject.model_validate(x) for x in (self._call("lab_projects"))["projects"]]

    def lab_project(self, doc_id: str) -> m.PaperProject:
        """Where the paper's new models go."""
        return m.PaperProject.model_validate(self._call("lab_project", doc_id=doc_id))

    def set_lab_project(self, doc_id: str, project: str) -> m.PaperProject:
        """Choose the paper's Modelwright project; the token must be allowed to build there. Models built before stay where they are."""
        return m.PaperProject.model_validate(self._call("set_lab_project", doc_id=doc_id, project=project))

    def extract_spec(self, doc_id: str, *, timeout: float = LAB_TIMEOUT) -> m.Spec:
        """Read the model a paper proposes into a spec (a model call). Each fact has the page and quote it rests on, or is marked not stated."""
        return m.Spec.model_validate(self._call("extract_spec", _timeout=timeout, doc_id=doc_id))

    def get_spec(self, doc_id: str) -> m.Spec:
        return m.Spec.model_validate(self._call("get_spec", doc_id=doc_id))

    def update_spec(self, doc_id: str, spec: Union[m.Spec, Dict[str, Any]]) -> m.Spec:
        """Save the reader's corrections. What the reader changed is marked as theirs, never as stated by the paper."""
        data = spec.model_dump() if isinstance(spec, m.Spec) else spec
        return m.Spec.model_validate(self._call("update_spec", doc_id=doc_id, spec=data))

    def build_model(self, doc_id: str, *, role: str = "baseline", idea: Optional[str] = None, based_on: Optional[str] = None,
                    name: Optional[str] = None, timeout: float = LAB_TIMEOUT) -> m.LabModel:
        """Build the paper's model in Modelwright (``role="baseline"``), or a variant: ``idea`` applied to the model ``based_on``."""
        return m.LabModel.model_validate(self._call("build_model", _timeout=timeout, doc_id=doc_id, role=role, idea=idea,
                                                         based_on=based_on, name=name))

    def lab_models(self, doc_id: str) -> List[m.LabModel]:
        return [m.LabModel.model_validate(x) for x in (self._call("lab_models", doc_id=doc_id))["models"]]

    def remove_lab_model(self, doc_id: str, model_id: str) -> None:
        """Forget a model of the paper; its graph stays in Modelwright."""
        self._call("remove_lab_model", doc_id=doc_id, model_id=model_id)

    def start_experiment(self, doc_id: str, model_ids: List[str], *, dataset: str, seeds: List[int], data_seed: int, metric: str,
                         settings: Optional[Dict[str, Any]] = None, name: Optional[str] = None) -> m.LabExperiment:
        """Train the models over the same seeds and validation split in Modelwright, to compare them fairly."""
        return m.LabExperiment.model_validate(self._call("start_experiment", doc_id=doc_id, model_ids=model_ids, dataset=dataset,
                                                              seeds=seeds, data_seed=data_seed, metric=metric, settings=settings or {}, name=name))

    def lab_experiments(self, doc_id: str) -> List[m.LabExperiment]:
        return [m.LabExperiment.model_validate(x) for x in (self._call("lab_experiments", doc_id=doc_id))["experiments"]]

    def lab_experiment(self, doc_id: str, experiment_id: str) -> m.LabExperimentDetail:
        """Modelwright's result, with the numbers the paper reports."""
        return m.LabExperimentDetail.model_validate(self._call("lab_experiment", doc_id=doc_id, experiment_id=experiment_id))

    def index_pages(self, doc_id: str, up_to_page: int) -> m.Job:
        """Process a partly indexed document up to ``up_to_page``; returns the background job."""
        return m.Job.model_validate(self._call("index_pages", doc_id=doc_id, up_to_page=up_to_page))

    def delete_knowledge(self, doc_id: str) -> None:
        """Drop the knowledge graph (and this reader's tracking) of a document; the document stays readable."""
        self._call("delete_knowledge", doc_id=doc_id)

    def get_review(self, doc_id: str, limit: int = 20, time_zone: Optional[str] = None) -> List[m.ReviewItem]:
        """Concepts of one document that you showed something about, the most forgotten first (spaced repetition)."""
        return [m.ReviewItem.model_validate(i) for i in (self._call("review", doc_id=doc_id, limit=limit, time_zone=time_zone))["items"]]

    def search(self, query: str, kinds: Sequence[str] = (), doc_id: Optional[str] = None, collection_id: Optional[str] = None,
               interactive: Sequence[str] = (), limit: int = 5) -> m.SearchResults:
        """Find words in titles, texts, notes and conversations (``kinds``: "titles", "text", "notes", "conversations"; all when empty).
        ``interactive``: documents read page by page, of which locked pages give no text. ``limit``: hits in each group."""
        return m.SearchResults.model_validate(self._call("search", q=query, kinds=",".join(kinds) or None, doc_id=doc_id,
                                              collection_id=collection_id, interactive=",".join(interactive) or None, limit=limit))

    def daily_review(self, time_zone: Optional[str] = None) -> m.DailyReview:
        """What is due in all your documents. ``time_zone`` ("Asia/Kolkata"): where your days begin."""
        return m.DailyReview.model_validate(self._call("daily_review", time_zone=time_zone))

    def review_questions(self, count: int = 5, have: Sequence[str] = (), anyway: bool = False,
                         time_zone: Optional[str] = None, language: str = "") -> List[m.QuizQuestion]:
        """The next questions of today's review (at most five; one model call). ``have``: ids of questions you still have to answer.
        ``anyway``: also when nothing is due. Answer them with ``answer_quiz(question.doc_id, question.id, choice)``."""
        found = self._call("review_questions", count=count, have=list(have), anyway=anyway, time_zone=time_zone, language=language or None)
        return [m.QuizQuestion.model_validate(q) for q in found["questions"]]

    def export_review(self, doc_id: Optional[str] = None) -> m.ReviewExport:
        """Concepts and their definitions as a text file for Anki; all documents when ``doc_id`` is left out."""
        return m.ReviewExport.model_validate(self._call("export_review", doc_id=doc_id))

    def get_history(self, doc_id: str, limit: int = 200) -> List[m.HistoryPoint]:
        """How your belief in each concept changed, oldest first."""
        return [m.HistoryPoint.model_validate(i) for i in (self._call("history", doc_id=doc_id, limit=limit))["points"]]

    def export_session(self, doc_id: str, session_id: str, time_zone: Optional[str] = None) -> m.Export:
        """A conversation and its notes as Markdown, with the times in ``time_zone`` (the server's when left out)."""
        return m.Export.model_validate(self._call("export_session", doc_id=doc_id, session_id=session_id, time_zone=time_zone))

    def get_growth(self, doc_id: str) -> List[m.GrowthPoint]:
        return [m.GrowthPoint.model_validate(p) for p in self._call("growth", doc_id=doc_id)["points"]]

    def get_prerequisites(self, doc_id: str, concept: str, max_depth: int = 3) -> m.ConceptResult:
        return m.ConceptResult.model_validate(self._call("prerequisites", doc_id=doc_id, name=concept, max_depth=max_depth))

    def get_learning_path(self, doc_id: str, concept: str) -> m.ConceptResult:
        return m.ConceptResult.model_validate(self._call("learning_path", doc_id=doc_id, name=concept))

    def recommend_concepts(self, doc_id: str, concept: str, limit: int = 5) -> m.ConceptResult:
        return m.ConceptResult.model_validate(self._call("recommendations", doc_id=doc_id, name=concept, limit=limit))

    def not_same_concept(self, doc_id: str, concept: str, other_doc_id: str) -> None:
        """The concept of this name in the other document is another one: nothing is carried over between the two."""
        self._call("not_same", doc_id=doc_id, name=concept, other_doc_id=other_doc_id)

    def say_known(self, doc_id: str, concept: str, known: bool) -> None:
        """Tell the tutor that you know a concept, or that you do not."""
        self._call("say_known", doc_id=doc_id, name=concept, known=known)

    # ---- the learner
    def get_learner(self, doc_id: str) -> m.Learner:
        return m.Learner.model_validate(self._call("learner", doc_id=doc_id))

    def start_diagnostic(self, doc_id: str, level: str = "intermediate", known_topics: Sequence[str] = (),
                         questions: int = 6, language: str = "") -> m.Diagnostic:
        """Say where you stand (``level``, topics you know) and get a few questions that pin it down."""
        return m.Diagnostic.model_validate(self._call("diagnostic_start", doc_id=doc_id, level=level,
                                                      known_topics=list(known_topics), questions=questions, language=language or None))

    def finish_diagnostic(self, doc_id: str) -> m.Diagnostic:
        return m.Diagnostic.model_validate(self._call("diagnostic_finish", doc_id=doc_id))

    def practice_quiz(self, doc_id: str, section_id: Optional[int] = None, count: int = 5, language: str = "") -> List[m.QuizQuestion]:
        return [m.QuizQuestion.model_validate(q) for q in self._call("quiz_new", doc_id=doc_id, section_id=section_id, count=count, language=language or None)["questions"]]

    def answer_quiz(self, doc_id: str, question_id: str, choice: int) -> m.AnswerResult:
        return m.AnswerResult.model_validate(self._call("quiz_answer", doc_id=doc_id, question_id=question_id, choice=choice))

    def send_feedback(self, doc_id: str, verdict: str, concept_ids: Sequence[str]) -> None:
        """``verdict``: "too_easy", "too_hard" or "just_right"; concept ids are in ``explanation.context_used["concept_ids"]``."""
        self._call("feedback", doc_id=doc_id, verdict=verdict, concept_ids=list(concept_ids))

    def mark_progress(self, doc_id: str, section_id: int) -> None:
        """The reader finished this section."""
        self._call("progress", doc_id=doc_id, section_id=section_id)


class AsyncDocExplainerClient(_Base):
    """Same API as ``DocExplainerClient``, awaitable. Use ``async with`` or call ``await aclose()``."""

    def __init__(self, base_url: Optional[str] = None, *, protocol: Optional[str] = None,
                 api_key: Optional[str] = None, user_id: Optional[str] = None,
                 timeout: float = DEFAULT_TIMEOUT, http_client: Optional[httpx.AsyncClient] = None):
        super().__init__(base_url, protocol, api_key, user_id, timeout)
        self._owns_http = http_client is None
        self._http = http_client or httpx.AsyncClient()

    async def aclose(self) -> None:
        if self._owns_http:
            await self._http.aclose()

    async def __aenter__(self) -> "AsyncDocExplainerClient":
        return self

    async def __aexit__(self, *exc) -> None:
        await self.aclose()

    async def _call(self, op: str, _timeout: Optional[float] = None, **params: Any) -> Any:
        spec = self._prepare(op, params)
        kwargs = self._kwargs(spec)
        if _timeout is not None:                        # a call known to take longer than most
            kwargs["timeout"] = max(_timeout, self._timeout or 0)
        try:
            response = await self._http.request(spec.method, spec.url, **kwargs)
        except httpx.HTTPError as e:
            raise self._unavailable(e) from e
        return self._proto.parse(response, spec.request_id)

    async def health(self) -> m.Health:
        return m.Health.model_validate(await self._call("health"))

    async def start_registration(self, source: Union[str, Path, bytes], *,
                                 filename: Optional[str] = None, build_graph: bool = True, pages: Optional[int] = None) -> m.Job:
        name, content = self._upload(source, filename)
        return m.Job.model_validate(await self._call(
            "register", filename=name, content=content, build_graph=build_graph, pages=pages))

    async def get_job(self, job_id: str) -> m.Job:
        return m.Job.model_validate(await self._call("get_job", job_id=job_id))

    async def list_jobs(self) -> List[m.Job]:
        return [m.Job.model_validate(j) for j in (await self._call("list_jobs"))["jobs"]]

    async def wait_for_job(self, job_id: str, *, timeout: Optional[float] = None,
                           poll_interval: float = 0.5, max_poll_interval: float = 5.0,
                           on_update: Optional[Callable[[m.Job], None]] = None,
                           max_poll_errors: int = 3) -> m.Job:
        """See ``DocExplainerClient.wait_for_job``. Cancelling the task stops waiting only; the job
        keeps running on the server."""
        deadline = None if timeout is None else time.monotonic() + timeout
        interval, errors, last, job = poll_interval, 0, None, None
        while True:
            try:
                job, errors = await self.get_job(job_id), 0
            except ServerUnavailableError:
                errors += 1
                if errors > max_poll_errors:
                    raise
            else:
                if on_update and self._progress_key(job) != last:
                    on_update(job)
                last = self._progress_key(job)
                if job.done:
                    if job.state == "failed":
                        raise self._failed(job)
                    if job.state == "cancelled":
                        raise self._cancelled(job)
                    return job
            if deadline is not None and time.monotonic() >= deadline:
                raise self._timed_out(job_id, job, timeout)
            await asyncio.sleep(interval if deadline is None else max(0.0, min(interval, deadline - time.monotonic())))
            interval = min(interval * 1.5, max_poll_interval)

    async def register_document(self, source: Union[str, Path, bytes], *,
                                filename: Optional[str] = None, build_graph: bool = True,
                                pages: Optional[int] = None, timeout: Optional[float] = None, poll_interval: float = 0.5,
                                on_update: Optional[Callable[[m.Job], None]] = None) -> m.Document:
        job = await self.start_registration(source, filename=filename, build_graph=build_graph, pages=pages)
        if on_update:
            on_update(job)
        if not job.done:
            job = await self.wait_for_job(job.job_id, timeout=timeout, poll_interval=poll_interval,
                                          on_update=on_update)
        elif job.state == "failed":
            raise self._failed(job)
        elif job.state == "cancelled":
            raise self._cancelled(job)
        return job.document

    async def list_documents(self) -> List[m.Document]:
        return [m.Document.model_validate(d) for d in (await self._call("list_documents"))["documents"]]

    async def get_document(self, doc_id: str) -> m.Document:
        return m.Document.model_validate(await self._call("get_document", doc_id=doc_id))

    async def get_section_id(self, doc_id: str, page: int, position: int) -> int:
        return self._section(await self._call("section_at", doc_id=doc_id, page=page, position=position))

    async def get_context(self, doc_id: str, section_id: int = 0) -> m.Context:
        return m.Context.model_validate(await self._call("context", doc_id=doc_id, section_id=section_id))

    async def explain(self, doc_id: str, text: str, *, section_id: int = 0,
                      style: Optional[Style] = None) -> m.ExplanationResult:
        return m.ExplanationResult.model_validate(await self._call(
            "explain", doc_id=doc_id, selected_text=text, section_id=section_id,
            style=self._style(style)))

    async def summarize(self, doc_id: str, text: str, *, section_id: int = 0) -> m.ExplanationResult:
        return m.ExplanationResult.model_validate(await self._call(
            "summarize", doc_id=doc_id, selected_text=text, section_id=section_id))

    async def ask(self, doc_id: str, question: str, *, section_id: int = 0) -> m.ExplanationResult:
        return m.ExplanationResult.model_validate(await self._call(
            "ask", doc_id=doc_id, question=question, section_id=section_id))

    async def delete_document(self, doc_id: str) -> None:
        await self._call("delete_document", doc_id=doc_id)

    # ---- job control
    async def pause_job(self, job_id: str) -> m.Job:
        """Stop at the next step and keep the work. A paused job stays on the server (also across a restart)."""
        return m.Job.model_validate(await self._call("pause_job", job_id=job_id))

    async def resume_job(self, job_id: str) -> m.Job:
        return m.Job.model_validate(await self._call("resume_job", job_id=job_id))

    async def cancel_job(self, job_id: str) -> m.Job:
        """Stop and discard the work."""
        return m.Job.model_validate(await self._call("cancel_job", job_id=job_id))

    # ---- the conversation
    async def chat(self, doc_id: str, text: str, *, kind: str = "ask", section_id: int = 0, session_id: Optional[str] = None,
             level: Optional[str] = None,
             context: str = "earlier", visualize: bool = False, image: Optional[str] = None,
             background: str = "", language: str = "") -> m.ChatResult:
        """One turn, answered in one piece and recorded in a session (the one used last unless ``session_id`` is given).
        ``language``: of the answer, by its name; "" = that of the document."""
        return m.ChatResult.model_validate(await self._call("chat", **self._chat_params(doc_id, text, kind, section_id, session_id, level, context, visualize, image, background, language)))

    async def chat_stream(self, doc_id: str, text: str, *, kind: str = "ask", section_id: int = 0,
                          session_id: Optional[str] = None, level: Optional[str] = None,
             context: str = "earlier", visualize: bool = False, image: Optional[str] = None,
             background: str = "", language: str = "") -> AsyncIterator[m.StreamEvent]:
        """See ``DocExplainerClient.chat_stream``."""
        params = self._chat_params(doc_id, text, kind, section_id, session_id, level, context, visualize, image, background, language)
        if self.protocol != "rest":
            for ev in self._events_of(await self.chat(doc_id, text, kind=kind, section_id=section_id, session_id=session_id, level=level, context=context, visualize=visualize, image=image, background=background, language=language)):
                yield ev
            return
        async for ev in self._events(self._stream_spec(params)):
            yield ev

    async def _events(self, spec) -> AsyncIterator[m.StreamEvent]:
        try:
            async with self._http.stream(spec.method, spec.url, json=spec.json, headers=self._headers, timeout=self._timeout) as response:
                if not response.is_success:
                    await response.aread()
                    self._proto.parse(response)
                name = ""
                async for line in response.aiter_lines():
                    if line.startswith("event: "):
                        name = line[7:].strip()
                    elif line.startswith("data: "):
                        yield self._sse_event(name, line[6:])
        except httpx.HTTPError as e:
            raise self._unavailable(e) from e

    async def list_sessions(self, doc_id: str) -> List[m.Session]:
        return [m.Session.model_validate(s) for s in (await self._call("list_sessions", doc_id=doc_id))["sessions"]]

    async def create_session(self, doc_id: str, title: str = "") -> m.Session:
        return m.Session.model_validate(await self._call("create_session", doc_id=doc_id, title=title))

    async def get_session(self, doc_id: str, session_id: str) -> m.SessionDetail:
        """The conversation so far, with its notes and summaries."""
        return m.SessionDetail.model_validate(await self._call("get_session", doc_id=doc_id, session_id=session_id))

    async def rename_session(self, doc_id: str, session_id: str, title: str) -> m.Session:
        return m.Session.model_validate(await self._call("rename_session", doc_id=doc_id, session_id=session_id, title=title))

    async def delete_session(self, doc_id: str, session_id: str) -> None:
        await self._call("delete_session", doc_id=doc_id, session_id=session_id)

    async def add_note(self, doc_id: str, session_id: str, text: str, kind: str = "note") -> m.Note:
        return m.Note.model_validate(await self._call("add_note", doc_id=doc_id, session_id=session_id, text=text, kind=kind))

    async def edit_note(self, doc_id: str, session_id: str, note_id: str, text: str) -> None:
        await self._call("edit_note", doc_id=doc_id, session_id=session_id, note_id=note_id, text=text)

    async def delete_note(self, doc_id: str, session_id: str, note_id: str) -> None:
        await self._call("delete_note", doc_id=doc_id, session_id=session_id, note_id=note_id)

    async def summarize_session(self, doc_id: str, session_id: str, language: str = "") -> m.Note:
        """Have the tutor write a summary of the conversation; it is kept as a note of the session."""
        return m.Note.model_validate(await self._call("summarize_session", doc_id=doc_id, session_id=session_id, language=language or None))

    # ---- several documents at once: a collection or the whole library
    async def ask_library(self, text: str, *, collection_id: Optional[str] = None, doc_ids: Sequence[str] = (), only_read: bool = False,
                    session_id: Optional[str] = None, level: Optional[str] = None, background: str = "", visualize: bool = False,
                    language: str = "") -> m.ChatResult:
        """One question to the documents ``doc_ids``, else to a collection, else to all. ``only_read``: nothing after the reader's position in each.
        ``coverage`` of the result says which ones could be searched; each citation names its document."""
        return m.ChatResult.model_validate(await self._call("ask_library", **self._library_params(
            text, collection_id, doc_ids, only_read, session_id, level, background, visualize, language)))

    async def ask_library_stream(self, text: str, *, collection_id: Optional[str] = None, doc_ids: Sequence[str] = (), only_read: bool = False,
                           session_id: Optional[str] = None, level: Optional[str] = None, background: str = "",
                           visualize: bool = False, language: str = "") -> AsyncIterator[m.StreamEvent]:
        """``ask_library`` as it happens; the events are those of ``chat_stream``."""
        params = self._library_params(text, collection_id, doc_ids, only_read, session_id, level, background, visualize, language)
        if self.protocol != "rest":
            for ev in self._events_of(m.ChatResult.model_validate(await self._call("ask_library", **params))):
                yield ev
            return
        async for ev in self._events(self._stream_spec(params, "ask_library_stream")):
            yield ev

    async def list_library_sessions(self, collection_id: Optional[str] = None) -> List[m.Session]:
        """The conversations about a collection, or (without one) about the library."""
        return [m.Session.model_validate(s) for s in (await self._call("list_library_sessions", collection_id=collection_id or None))["sessions"]]

    async def create_library_session(self, title: str = "", collection_id: Optional[str] = None) -> m.Session:
        return m.Session.model_validate(await self._call("create_library_session", title=title, collection_id=collection_id or None))

    async def get_library_session(self, session_id: str) -> m.SessionDetail:
        return m.SessionDetail.model_validate(await self._call("get_library_session", session_id=session_id))

    async def rename_library_session(self, session_id: str, title: str) -> m.Session:
        return m.Session.model_validate(await self._call("rename_library_session", session_id=session_id, title=title))

    async def delete_library_session(self, session_id: str) -> None:
        await self._call("delete_library_session", session_id=session_id)

    async def summarize_library_session(self, session_id: str, language: str = "") -> m.Note:
        return m.Note.model_validate(await self._call("summarize_library_session", session_id=session_id, language=language or None))

    async def export_library_session(self, session_id: str, time_zone: Optional[str] = None) -> m.Export:
        return m.Export.model_validate(await self._call("export_library_session", session_id=session_id, time_zone=time_zone))

    async def add_library_note(self, session_id: str, text: str, kind: str = "note") -> m.Note:
        return m.Note.model_validate(await self._call("add_library_note", session_id=session_id, text=text, kind=kind))

    async def edit_library_note(self, session_id: str, note_id: str, text: str) -> None:
        await self._call("edit_library_note", session_id=session_id, note_id=note_id, text=text)

    async def delete_library_note(self, session_id: str, note_id: str) -> None:
        await self._call("delete_library_note", session_id=session_id, note_id=note_id)

    # ---- the document's structure and knowledge
    async def get_structure(self, doc_id: str) -> m.Structure:
        return m.Structure.model_validate(await self._call("structure", doc_id=doc_id))

    async def get_knowledge(self, doc_id: str, upto: Optional[int] = None) -> m.Knowledge:
        """The knowledge graph as a reader at reading position ``upto`` would know it (default: all of it)."""
        return m.Knowledge.model_validate(await self._call("knowledge", doc_id=doc_id, upto=upto))

    async def get_terms(self, doc_id: str, upto: Optional[int] = None) -> List[m.Term]:
        """The concepts met up to reading position ``upto`` (default: all), with the definition and place the text has given by then."""
        return m.Terms.model_validate(await self._call("terms", doc_id=doc_id, upto=upto)).terms

    async def glance(self, doc_id: str) -> m.Glance:
        """Abstract, conclusion and main figure of a paper, for a quick pass. No request to the model."""
        return m.Glance.model_validate(await self._call("glance", doc_id=doc_id))

    async def get_regions(self, doc_id: str, page: int) -> List[m.Region]:
        """The equations, figures and tables on a page (from 1) of a PDF; none for other formats."""
        return m.Regions.model_validate(await self._call("regions", doc_id=doc_id, page=page)).regions

    async def explain_region(self, doc_id: str, region_id: str, again: bool = False, *, language: str = "",
                       timeout: float = REGION_TIMEOUT) -> m.RegionExplanation:
        """What the parts of an equation, figure or table mean, and where the document says so. The first request asks the model; the
        answer is kept. ``again`` asks it once more."""
        return m.RegionExplanation.model_validate(await self._call("explain_region", _timeout=timeout, doc_id=doc_id, region_id=region_id, again=again,
                                                              language=language or None))

    async def get_card(self, doc_id: str) -> m.Card:
        """What has been read from a paper so far. A column that is not there has not been read."""
        return m.Card.model_validate(await self._call("get_card", doc_id=doc_id))

    async def read_card(self, doc_id: str, columns: Optional[List[str]] = None, again: bool = False, *, timeout: float = CARD_TIMEOUT) -> m.Card:
        """Read a paper for the ``columns`` that are missing (default: the six of every card; or questions of your own): one request to the
        model, or none. ``again``: also for those that are there, except what the reader wrote."""
        return m.Card.model_validate(await self._call("read_card", _timeout=timeout, doc_id=doc_id, columns=columns, again=again))

    async def change_card(self, doc_id: str, changes: Dict[str, Optional[str]]) -> m.Card:
        """The reader's own text for a column; empty or None takes it away."""
        return m.Card.model_validate(await self._call("change_card", doc_id=doc_id, changes=changes))

    async def list_comparisons(self) -> List[m.ComparisonInfo]:
        return [m.ComparisonInfo.model_validate(c) for c in (await self._call("list_comparisons"))["comparisons"]]

    async def create_comparison(self, name: str, papers: List[Dict[str, str]], columns: Optional[List[str]] = None,
                          collection_id: Optional[str] = None) -> m.Comparison:
        """``papers``: ``{"paper_id": ...}`` or ``{"doc_id": ...}`` for each. Nothing is read; ``missing`` says what ``read_card`` has to be asked for."""
        return m.Comparison.model_validate(await self._call("create_comparison", name=name, papers=papers, columns=columns, collection_id=collection_id))

    async def get_comparison(self, comparison_id: str) -> m.Comparison:
        return m.Comparison.model_validate(await self._call("get_comparison", comparison_id=comparison_id))

    async def update_comparison(self, comparison_id: str, name: Optional[str] = None, papers: Optional[List[Dict[str, str]]] = None,
                          columns: Optional[List[str]] = None) -> m.Comparison:
        return m.Comparison.model_validate(await self._call("update_comparison", comparison_id=comparison_id, name=name, papers=papers, columns=columns))

    async def delete_comparison(self, comparison_id: str) -> None:
        """The cards of its papers stay."""
        await self._call("delete_comparison", comparison_id=comparison_id)

    async def export_comparison(self, comparison_id: str, format: str = "md") -> m.ComparisonFile:
        """``format``: "md" or "csv"."""
        return m.ComparisonFile.model_validate(await self._call("export_comparison", comparison_id=comparison_id, format=format))

    async def list_reviews(self) -> List[m.LiteratureReviewInfo]:
        """Drafts of literature reviews."""
        return [m.LiteratureReviewInfo.model_validate(r) for r in (await self._call("list_reviews"))["reviews"]]

    async def create_review(self, name: str, paper_ids: List[str], collection_id: Optional[str] = None, question: Optional[str] = None,
                      language: Optional[str] = None, words: Optional[int] = None) -> m.LiteratureReview:
        return m.LiteratureReview.model_validate(await self._call("create_review", name=name, paper_ids=paper_ids, collection_id=collection_id, question=question,
                                                               language=language, words=words))

    async def get_literature_review(self, review_id: str) -> m.LiteratureReview:
        return m.LiteratureReview.model_validate(await self._call("get_literature_review", review_id=review_id))

    async def update_review(self, review_id: str, name: Optional[str] = None, paper_ids: Optional[List[str]] = None, question: Optional[str] = None,
                      language: Optional[str] = None, words: Optional[int] = None, sections: Optional[List[Dict[str, Any]]] = None) -> m.LiteratureReview:
        """``sections``: the whole outline in its order, each {id, title, point, papers}; a known id keeps its text."""
        return m.LiteratureReview.model_validate(await self._call("update_review", review_id=review_id, name=name, paper_ids=paper_ids, question=question,
                                                               language=language, words=words, sections=sections))

    async def delete_review(self, review_id: str) -> None:
        await self._call("delete_review", review_id=review_id)

    async def outline_review(self, review_id: str, replace: bool = False, *, timeout: float = CARD_TIMEOUT) -> m.LiteratureReview:
        """One request to the model. ``replace``: also if sections have a text, which is lost then."""
        return m.LiteratureReview.model_validate(await self._call("outline_review", _timeout=timeout, review_id=review_id, replace=replace))

    async def write_section(self, review_id: str, section_id: str, use_notes: bool = False, own: Optional[List[Dict[str, Any]]] = None, *,
                      timeout: float = CARD_TIMEOUT) -> m.LiteratureReview:
        """One request to the model. ``own``: highlights and notes ({doc_id, text, note, page}), used for this request and not stored. If the section has a
        text, the new one waits in ``new_text``."""
        return m.LiteratureReview.model_validate(await self._call("write_section", _timeout=timeout, review_id=review_id, section_id=section_id, use_notes=use_notes, own=own))

    async def change_section(self, review_id: str, section_id: str, text: Optional[str] = None, take_new: Optional[bool] = None,
                       seen: Optional[List[str]] = None) -> m.LiteratureReview:
        """The reader's text, the choice between two texts, or marks that were looked at."""
        return m.LiteratureReview.model_validate(await self._call("change_section", review_id=review_id, section_id=section_id, text=text, take_new=take_new, seen=seen))

    async def export_review_draft(self, review_id: str, format: str = "md", name: Optional[str] = None) -> m.LiteratureReviewFile:
        """``format``: "md" (Pandoc) or "tex". ``name``: of the files, without an ending."""
        return m.LiteratureReviewFile.model_validate(await self._call("export_review_draft", review_id=review_id, format=format, name=name))

    async def get_section_knowledge(self, doc_id: str, section_id: int) -> m.SectionKnowledge:
        return m.SectionKnowledge.model_validate(await self._call("section_knowledge", doc_id=doc_id, section_id=section_id))

    async def get_section_text(self, doc_id: str, section_id: int) -> m.SectionText:
        """The text of a section and its subsections."""
        return m.SectionText.model_validate(await self._call("section_text", doc_id=doc_id, section_id=section_id))

    async def get_llm(self) -> m.LlmInfo:
        """The server's language model and the providers it can use."""
        return m.LlmInfo.model_validate(await self._call("get_llm"))

    async def set_llm(self, provider: str, model: Optional[str] = None, vision_model: Optional[str] = None,
                      reasoning_level: Optional[str] = None) -> m.LlmInfo:
        """Switch the server's model (None = the provider's default). Fails, changing nothing, if it does not answer."""
        return m.LlmInfo.model_validate(await self._call("set_llm", provider=provider, model=model, vision_model=vision_model,
                                                         reasoning_level=reasoning_level))

    async def embeddings(self) -> m.EmbeddingsInfo:
        """Where documents are embedded for searching, how many there are, and what embedding them online would cost."""
        return m.EmbeddingsInfo.model_validate(await self._call("embeddings"))

    async def set_embeddings(self, where: str, provider: Optional[str] = None, model: Optional[str] = None) -> m.EmbeddingsInfo:
        """``local`` or ``online`` (None = the chat model's provider, its embedding_model). Tried first; then every document is embedded again."""
        return m.EmbeddingsInfo.model_validate(await self._call("set_embeddings", where=where, provider=provider, model=model))

    async def ocr(self) -> m.OcrInfo:
        """Who reads scanned pages: on this computer, or the vision model (and roughly what a page costs)."""
        return m.OcrInfo.model_validate(await self._call("ocr"))

    async def set_ocr(self, where: str) -> m.OcrInfo:
        """``local`` or ``online``; applies to the next scanned page."""
        return m.OcrInfo.model_validate(await self._call("set_ocr", where=where))

    async def speech_info(self) -> m.SpeechInfo:
        """Speech to text and reading aloud through the chat model's provider: the models and their prices."""
        return m.SpeechInfo.model_validate(await self._call("speech_info"))

    async def transcribe(self, audio: bytes, language: Optional[str] = None) -> str:
        """The text of a recorded question (a WAV file, at most two minutes), by the provider. ``language``: ISO 639-1, None = found out."""
        return (await self._call("transcribe", audio_b64=base64.b64encode(audio).decode(), language=language))["text"]

    async def say(self, text: str, voice: Optional[str] = None) -> bytes:
        """``text`` read aloud by the provider, as a WAV file."""
        return base64.b64decode((await self._call("say", text=text, voice=voice))["audio_b64"])

    async def reload_keys(self) -> m.LlmInfo:
        """The server reads the keys file the app wrote on its computer again (no key is sent); the model in use takes its key now."""
        return m.LlmInfo.model_validate(await self._call("reload_keys"))

    async def llm_models(self, provider: str) -> List[m.LlmModel]:
        """The models a provider offers, with prices where it lists them."""
        return [m.LlmModel.model_validate(x) for x in (await self._call("llm_models", provider=provider))["models"]]

    async def usage(self, days: int = 0, time_zone: Optional[str] = None) -> m.UsageReport:
        """What the language model cost: in total and by day, document, conversation, activity and model. ``days``: today and
        the days before it, 0 = everything. ``time_zone`` ("Asia/Kolkata"): where the reader's days begin."""
        return m.UsageReport.model_validate(await self._call("usage", days=days, time_zone=time_zone))

    async def set_balance(self, amount: Optional[float]) -> None:
        """Note how many US dollars are left in the provider's account now, as its website says; None = forget it. ``usage`` then
        tells what is left as it is spent."""
        await self._call("set_balance", amount=amount)

    # ---- research journey
    async def research_papers(self, collection_id: Optional[str] = None, status: Optional[str] = None) -> List[m.Paper]:
        """The papers of the reader, or of one collection in learning order."""
        return [m.Paper.model_validate(x) for x in (await self._call("research_papers", collection_id=collection_id,
            status=status))["papers"]]

    async def add_paper(self, *, doc_id: Optional[str] = None, title: Optional[str] = None, authors: Optional[str] = None,
                        year: Optional[int] = None, arxiv_id: Optional[str] = None, doi: Optional[str] = None, url: Optional[str] = None,
                        pages: Optional[int] = None, status: Optional[str] = None, depth: Optional[str] = None,
                        priority: Optional[str] = None, deadline: Optional[str] = None) -> m.Paper:
        """Add a paper by title, or from a document of the library (``doc_id``). One that is already there is completed, not repeated."""
        return m.Paper.model_validate(await self._call("add_paper", doc_id=doc_id, title=title, authors=authors, year=year,
            arxiv_id=arxiv_id, doi=doi, url=url, pages=pages, status=status, depth=depth, priority=priority, deadline=deadline))

    async def get_paper(self, paper_id: str) -> m.PaperDetail:
        """A paper, what it builds on and what builds on it."""
        return m.PaperDetail.model_validate(await self._call("get_paper", paper_id=paper_id))

    async def update_paper(self, paper_id: str, *, title: Optional[str] = None, authors: Optional[str] = None, year: Optional[int] = None,
                           arxiv_id: Optional[str] = None, doi: Optional[str] = None, url: Optional[str] = None,
                           pages: Optional[int] = None, status: Optional[str] = None, depth: Optional[str] = None,
                           priority: Optional[str] = None, deadline: Optional[str] = None) -> m.Paper:
        """Change what is given; an empty text clears a field."""
        return m.Paper.model_validate(await self._call("update_paper", paper_id=paper_id, title=title, authors=authors, year=year,
            arxiv_id=arxiv_id, doi=doi, url=url, pages=pages, status=status, depth=depth, priority=priority, deadline=deadline))

    async def add_reading_time(self, paper_id: str, seconds: float) -> m.Paper:
        """The reader has just read for so long (up to an hour at a time). Starts a paper that was waiting."""
        return m.Paper.model_validate(await self._call("add_reading_time", paper_id=paper_id, seconds=seconds))

    async def delete_paper(self, paper_id: str) -> None:
        """Forget a paper, its dependencies and its reading time. Its document stays."""
        await self._call("delete_paper", paper_id=paper_id)

    async def research_areas(self) -> List[m.Area]:
        """The parts of the field, as the reader divides it."""
        return [m.Area.model_validate(x) for x in (await self._call("research_areas"))["areas"]]

    async def save_areas(self, areas: List[Dict[str, str]], moved: Optional[Dict[str, str]] = None) -> List[m.Area]:
        """The whole list: ``{id, name, question, search}``, without ``id`` for a new one. ``moved``: an area taken away -> where its papers go."""
        return [m.Area.model_validate(x) for x in (await self._call("save_areas", areas=areas, moved=moved))["areas"]]

    async def get_placement(self, paper_id: str) -> m.Placement:
        """Where a paper belongs: the reader's guess, what was found in the paper, and what the reader decided, as far as they are there."""
        return m.Placement.model_validate(await self._call("get_placement", paper_id=paper_id))

    async def compare_placement(self, paper_id: str, guess: Optional[Dict[str, Any]] = None, *, skip: Optional[bool] = None,
                          again: Optional[bool] = None, timeout: float = 600.0) -> m.Placement:
        """Keep the guess (``areas``, ``kind``, ``idea``, ``earlier``), then read the paper: at most one model request. The guess is not sent to the model."""
        return m.Placement.model_validate(await self._call("compare_placement", _timeout=timeout, paper_id=paper_id, guess=guess, skip=skip, again=again))

    async def save_placement(self, paper_id: str, *, areas: Optional[List[str]] = None, kind: Optional[str] = None, idea: Optional[str] = None,
                       equation: Optional[str] = None, relations: Optional[List[Dict[str, Any]]] = None) -> m.Placement:
        """What the reader decided. ``relations`` (``earlier_id`` or ``title``, ``relation``, ``change``) replaces those of before."""
        return m.Placement.model_validate(await self._call("save_placement", paper_id=paper_id, areas=areas, kind=kind, idea=idea,
            equation=equation, relations=relations))

    async def set_dependency(self, paper_id: str, prerequisite_id: str, *, strength: Optional[str] = None, state: Optional[str] = None,
                             waived: Optional[bool] = None, reason: Optional[str] = None) -> m.Dependency:
        """``paper_id`` builds on ``prerequisite_id``. Refused if it would close a cycle."""
        return m.Dependency.model_validate(await self._call("set_dependency", paper_id=paper_id, prerequisite_id=prerequisite_id,
            strength=strength, state=state, waived=waived, reason=reason))

    async def remove_dependency(self, paper_id: str, prerequisite_id: str) -> None:
        """Forget a dependency."""
        await self._call("remove_dependency", paper_id=paper_id, prerequisite_id=prerequisite_id)

    async def paper_graph(self, collection_id: Optional[str] = None) -> m.PaperGraph:
        """Papers in reading order, with their dependencies."""
        return m.PaperGraph.model_validate(await self._call("paper_graph", collection_id=collection_id))

    async def reading_queue(self) -> List[m.QueueItem]:
        """The reading queue in the reader's own order."""
        return [m.QueueItem.model_validate(x) for x in (await self._call("reading_queue"))["items"]]

    async def enqueue(self, paper_ids: List[str]) -> List[m.QueueItem]:
        """Add papers at the end, in reading order; returns the queue."""
        return [m.QueueItem.model_validate(x) for x in (await self._call("enqueue", paper_ids=list(paper_ids)))["items"]]

    async def reorder_queue(self, paper_ids: List[str]) -> List[m.QueueItem]:
        """Set the order; dependencies do not change. Returns the queue."""
        return [m.QueueItem.model_validate(x) for x in (await self._call("reorder_queue", paper_ids=list(paper_ids)))["items"]]

    async def dequeue(self, paper_id: str) -> List[m.QueueItem]:
        """Take a paper out of the queue; returns the queue."""
        return [m.QueueItem.model_validate(x) for x in (await self._call("dequeue", paper_id=paper_id))["items"]]

    async def list_collections(self, time_zone: Optional[str] = None) -> List[m.Collection]:
        """The collections, each with its progress."""
        return [m.Collection.model_validate(x) for x in (await self._call("list_collections", time_zone=time_zone))["collections"]]

    async def add_collection(self, name: str, *, description: Optional[str] = None, objective: Optional[str] = None,
                             target_date: Optional[str] = None) -> m.Collection:
        """A new, empty collection."""
        return m.Collection.model_validate(await self._call("add_collection", name=name, description=description, objective=objective,
            target_date=target_date))

    async def update_collection(self, collection_id: str, *, name: Optional[str] = None, description: Optional[str] = None,
                                objective: Optional[str] = None, target_date: Optional[str] = None,
                                paper_ids: Optional[List[str]] = None) -> m.Collection:
        """Change what is given; ``paper_ids`` replaces the papers and their learning order."""
        return m.Collection.model_validate(await self._call("update_collection", collection_id=collection_id, name=name,
            description=description, objective=objective, target_date=target_date, paper_ids=paper_ids))

    async def delete_collection(self, collection_id: str) -> None:
        """Delete a collection; its papers stay."""
        await self._call("delete_collection", collection_id=collection_id)

    async def import_references(self, text: str, collection_id: Optional[str] = None, dry_run: bool = True) -> m.ReferencesRead:
        """The papers of a BibTeX file. ``dry_run`` (the default) only says what would happen; of papers that are there only empty fields are filled."""
        return m.ReferencesRead.model_validate(await self._call("import_references", collection_id=collection_id, text=text, dry_run=dry_run))

    async def export_references(self, collection_id: Optional[str] = None) -> m.ReferencesFile:
        """All papers, or a collection, as BibTeX. A paper keeps its key for good."""
        return m.ReferencesFile.model_validate(await self._call("export_references", collection_id=collection_id))

    async def suggest_groups(self) -> m.GroupSuggestions:
        """Where the papers that are in no collection could go. Worked out on the server, which changes nothing."""
        return m.GroupSuggestions.model_validate(await self._call("suggest_groups"))

    async def research_progress(self, time_zone: Optional[str] = None) -> m.ResearchProgress:
        """Progress over all papers, each counted once. ``time_zone`` ("Asia/Kolkata"): where the reader's weeks begin."""
        return m.ResearchProgress.model_validate(await self._call("research_progress", time_zone=time_zone))

    # ---- what happened in the field (D22)
    async def news(self, every: str = "week", time_zone: Optional[str] = None) -> m.News:
        """The issues, how many are unread, and ``due``: what to ask the public services for. ``every``: week | half."""
        return m.News.model_validate(await self._call("news", every=every, time_zone=time_zone))

    async def make_news(self, start: str, end: str, *, every: str = "week", papers: Optional[List[Dict[str, Any]]] = None, counts: Optional[List[Dict[str, Any]]] = None,
                  language: Optional[str] = None, time_zone: Optional[str] = None, timeout: float = 600.0) -> m.NewsIssue:
        """The issue of the days that are due. ``papers``: arxiv_id, title, abstract, votes, comments (None = that service did not answer);
        ``counts``: area_id, new, before. One request to the model."""
        return m.NewsIssue.model_validate(await self._call("make_news", _timeout=timeout, start=start, end=end, every=every, papers=papers, counts=counts or [],
                                                     language=language, time_zone=time_zone))

    async def write_news(self, issue_id: str, *, language: Optional[str] = None, time_zone: Optional[str] = None, timeout: float = 600.0) -> m.NewsIssue:
        """Write a summary that is missing."""
        return m.NewsIssue.model_validate(await self._call("write_news", _timeout=timeout, issue_id=issue_id, language=language, time_zone=time_zone))

    async def update_news(self, issue_id: str, read: bool) -> m.NewsIssue:
        return m.NewsIssue.model_validate(await self._call("update_news", issue_id=issue_id, read=read))

    async def delete_news(self, issue_id: str) -> None:
        """Its days do not come again."""
        await self._call("delete_news", issue_id=issue_id)

    # ---- the lab: from a paper to a model in Modelwright (D09)
    async def lab_status(self) -> m.LabStatus:
        """Whether Modelwright answers, and what it can train."""
        return m.LabStatus.model_validate(await self._call("lab_status"))

    async def lab_projects(self) -> List[m.LabProject]:
        """The Modelwright projects the server's token can open, with its role in each."""
        return [m.LabProject.model_validate(x) for x in (await self._call("lab_projects"))["projects"]]

    async def lab_project(self, doc_id: str) -> m.PaperProject:
        """Where the paper's new models go."""
        return m.PaperProject.model_validate(await self._call("lab_project", doc_id=doc_id))

    async def set_lab_project(self, doc_id: str, project: str) -> m.PaperProject:
        """Choose the paper's Modelwright project; the token must be allowed to build there. Models built before stay where they are."""
        return m.PaperProject.model_validate(await self._call("set_lab_project", doc_id=doc_id, project=project))

    async def extract_spec(self, doc_id: str, *, timeout: float = LAB_TIMEOUT) -> m.Spec:
        """Read the model a paper proposes into a spec (a model call). Each fact has the page and quote it rests on, or is marked not stated."""
        return m.Spec.model_validate(await self._call("extract_spec", _timeout=timeout, doc_id=doc_id))

    async def get_spec(self, doc_id: str) -> m.Spec:
        return m.Spec.model_validate(await self._call("get_spec", doc_id=doc_id))

    async def update_spec(self, doc_id: str, spec: Union[m.Spec, Dict[str, Any]]) -> m.Spec:
        """Save the reader's corrections. What the reader changed is marked as theirs, never as stated by the paper."""
        data = spec.model_dump() if isinstance(spec, m.Spec) else spec
        return m.Spec.model_validate(await self._call("update_spec", doc_id=doc_id, spec=data))

    async def build_model(self, doc_id: str, *, role: str = "baseline", idea: Optional[str] = None, based_on: Optional[str] = None,
                    name: Optional[str] = None, timeout: float = LAB_TIMEOUT) -> m.LabModel:
        """Build the paper's model in Modelwright (``role="baseline"``), or a variant: ``idea`` applied to the model ``based_on``."""
        return m.LabModel.model_validate(await self._call("build_model", _timeout=timeout, doc_id=doc_id, role=role, idea=idea,
                                                         based_on=based_on, name=name))

    async def lab_models(self, doc_id: str) -> List[m.LabModel]:
        return [m.LabModel.model_validate(x) for x in (await self._call("lab_models", doc_id=doc_id))["models"]]

    async def remove_lab_model(self, doc_id: str, model_id: str) -> None:
        """Forget a model of the paper; its graph stays in Modelwright."""
        await self._call("remove_lab_model", doc_id=doc_id, model_id=model_id)

    async def start_experiment(self, doc_id: str, model_ids: List[str], *, dataset: str, seeds: List[int], data_seed: int, metric: str,
                         settings: Optional[Dict[str, Any]] = None, name: Optional[str] = None) -> m.LabExperiment:
        """Train the models over the same seeds and validation split in Modelwright, to compare them fairly."""
        return m.LabExperiment.model_validate(await self._call("start_experiment", doc_id=doc_id, model_ids=model_ids, dataset=dataset,
                                                              seeds=seeds, data_seed=data_seed, metric=metric, settings=settings or {}, name=name))

    async def lab_experiments(self, doc_id: str) -> List[m.LabExperiment]:
        return [m.LabExperiment.model_validate(x) for x in (await self._call("lab_experiments", doc_id=doc_id))["experiments"]]

    async def lab_experiment(self, doc_id: str, experiment_id: str) -> m.LabExperimentDetail:
        """Modelwright's result, with the numbers the paper reports."""
        return m.LabExperimentDetail.model_validate(await self._call("lab_experiment", doc_id=doc_id, experiment_id=experiment_id))

    async def index_pages(self, doc_id: str, up_to_page: int) -> m.Job:
        """Process a partly indexed document up to ``up_to_page``; returns the background job."""
        return m.Job.model_validate(await self._call("index_pages", doc_id=doc_id, up_to_page=up_to_page))

    async def delete_knowledge(self, doc_id: str) -> None:
        """Drop the knowledge graph (and this reader's tracking) of a document; the document stays readable."""
        await self._call("delete_knowledge", doc_id=doc_id)

    async def get_review(self, doc_id: str, limit: int = 20, time_zone: Optional[str] = None) -> List[m.ReviewItem]:
        """Concepts of one document that you showed something about, the most forgotten first (spaced repetition)."""
        return [m.ReviewItem.model_validate(i) for i in (await self._call("review", doc_id=doc_id, limit=limit, time_zone=time_zone))["items"]]

    async def search(self, query: str, kinds: Sequence[str] = (), doc_id: Optional[str] = None, collection_id: Optional[str] = None,
                     interactive: Sequence[str] = (), limit: int = 5) -> m.SearchResults:
        """Find words in titles, texts, notes and conversations (``kinds``: "titles", "text", "notes", "conversations"; all when empty).
        ``interactive``: documents read page by page, of which locked pages give no text. ``limit``: hits in each group."""
        return m.SearchResults.model_validate(await self._call("search", q=query, kinds=",".join(kinds) or None, doc_id=doc_id,
                                              collection_id=collection_id, interactive=",".join(interactive) or None, limit=limit))

    async def daily_review(self, time_zone: Optional[str] = None) -> m.DailyReview:
        """What is due in all your documents. ``time_zone`` ("Asia/Kolkata"): where your days begin."""
        return m.DailyReview.model_validate(await self._call("daily_review", time_zone=time_zone))

    async def review_questions(self, count: int = 5, have: Sequence[str] = (), anyway: bool = False,
                               time_zone: Optional[str] = None, language: str = "") -> List[m.QuizQuestion]:
        """The next questions of today's review (at most five; one model call). ``have``: ids of questions you still have to answer.
        ``anyway``: also when nothing is due. Answer them with ``answer_quiz(question.doc_id, question.id, choice)``."""
        found = await self._call("review_questions", count=count, have=list(have), anyway=anyway, time_zone=time_zone, language=language or None)
        return [m.QuizQuestion.model_validate(q) for q in found["questions"]]

    async def export_review(self, doc_id: Optional[str] = None) -> m.ReviewExport:
        """Concepts and their definitions as a text file for Anki; all documents when ``doc_id`` is left out."""
        return m.ReviewExport.model_validate(await self._call("export_review", doc_id=doc_id))

    async def get_history(self, doc_id: str, limit: int = 200) -> List[m.HistoryPoint]:
        """How your belief in each concept changed, oldest first."""
        return [m.HistoryPoint.model_validate(i) for i in (await self._call("history", doc_id=doc_id, limit=limit))["points"]]

    async def export_session(self, doc_id: str, session_id: str, time_zone: Optional[str] = None) -> m.Export:
        """A conversation and its notes as Markdown, with the times in ``time_zone`` (the server's when left out)."""
        return m.Export.model_validate(await self._call("export_session", doc_id=doc_id, session_id=session_id, time_zone=time_zone))

    async def get_growth(self, doc_id: str) -> List[m.GrowthPoint]:
        return [m.GrowthPoint.model_validate(p) for p in (await self._call("growth", doc_id=doc_id))["points"]]

    async def get_prerequisites(self, doc_id: str, concept: str, max_depth: int = 3) -> m.ConceptResult:
        return m.ConceptResult.model_validate(await self._call("prerequisites", doc_id=doc_id, name=concept, max_depth=max_depth))

    async def get_learning_path(self, doc_id: str, concept: str) -> m.ConceptResult:
        return m.ConceptResult.model_validate(await self._call("learning_path", doc_id=doc_id, name=concept))

    async def recommend_concepts(self, doc_id: str, concept: str, limit: int = 5) -> m.ConceptResult:
        return m.ConceptResult.model_validate(await self._call("recommendations", doc_id=doc_id, name=concept, limit=limit))

    async def not_same_concept(self, doc_id: str, concept: str, other_doc_id: str) -> None:
        """The concept of this name in the other document is another one: nothing is carried over between the two."""
        await self._call("not_same", doc_id=doc_id, name=concept, other_doc_id=other_doc_id)

    async def say_known(self, doc_id: str, concept: str, known: bool) -> None:
        """Tell the tutor that you know a concept, or that you do not."""
        await self._call("say_known", doc_id=doc_id, name=concept, known=known)

    # ---- the learner
    async def get_learner(self, doc_id: str) -> m.Learner:
        return m.Learner.model_validate(await self._call("learner", doc_id=doc_id))

    async def start_diagnostic(self, doc_id: str, level: str = "intermediate", known_topics: Sequence[str] = (),
                         questions: int = 6, language: str = "") -> m.Diagnostic:
        """Say where you stand (``level``, topics you know) and get a few questions that pin it down."""
        return m.Diagnostic.model_validate(await self._call("diagnostic_start", doc_id=doc_id, level=level,
                                                      known_topics=list(known_topics), questions=questions, language=language or None))

    async def finish_diagnostic(self, doc_id: str) -> m.Diagnostic:
        return m.Diagnostic.model_validate(await self._call("diagnostic_finish", doc_id=doc_id))

    async def practice_quiz(self, doc_id: str, section_id: Optional[int] = None, count: int = 5, language: str = "") -> List[m.QuizQuestion]:
        return [m.QuizQuestion.model_validate(q) for q in (await self._call("quiz_new", doc_id=doc_id, section_id=section_id, count=count, language=language or None))["questions"]]

    async def answer_quiz(self, doc_id: str, question_id: str, choice: int) -> m.AnswerResult:
        return m.AnswerResult.model_validate(await self._call("quiz_answer", doc_id=doc_id, question_id=question_id, choice=choice))

    async def send_feedback(self, doc_id: str, verdict: str, concept_ids: Sequence[str]) -> None:
        """``verdict``: "too_easy", "too_hard" or "just_right"; concept ids are in ``explanation.context_used["concept_ids"]``."""
        await self._call("feedback", doc_id=doc_id, verdict=verdict, concept_ids=list(concept_ids))

    async def mark_progress(self, doc_id: str, section_id: int) -> None:
        """The reader finished this section."""
        await self._call("progress", doc_id=doc_id, section_id=section_id)
