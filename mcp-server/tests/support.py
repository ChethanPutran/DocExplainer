"""A real MCP client, the real server, and a small stand-in for the backend. Everything in this process: no network, no model."""
from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager

import httpx
import httpx2
from doc_explainer_mcp.settings import Settings
from doc_explainer_mcp.web import build_app
from mcp.client.client import Client
from mcp.client.streamable_http import streamable_http_client
from starlette.applications import Starlette
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

TOKEN = "t" * 20 + "0123456789abcdef"
KEY = "backend-key"
URL = "http://127.0.0.1:9102/mcp"


def settings(**kw) -> Settings:
    return Settings(**{"token": TOKEN, "api_key": KEY, "backend_url": "http://backend", **kw})


@asynccontextmanager
async def running(backend, wait_seconds=5.0, **kw):
    """The server's app, started, with its requests to the backend answered by ``backend`` (an ASGI app or a transport)."""
    transport = backend if isinstance(backend, httpx.AsyncBaseTransport) else httpx.ASGITransport(app=backend)
    app = build_app(settings(**kw), httpx.AsyncClient(transport=transport), wait_seconds)
    async with app.router.lifespan_context(app):
        yield app


@asynccontextmanager
async def connected(app, token=TOKEN, url=URL):
    async with httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app), headers={"Authorization": f"Bearer {token}"}) as http:
        async with Client(streamable_http_client(url, http_client=http)) as client:
            yield client


async def call(app, tool, **arguments):
    """One call on a connection of its own, as PAI does it. Returns the object, checked against the tool's published schema."""
    async with connected(app) as client:
        result = await client.call_tool(tool, arguments)
    assert not result.is_error, result.content[0].text
    assert isinstance(result.structured_content, dict)
    assert json.loads(result.content[0].text) == result.structured_content
    assert len(json.dumps(result.structured_content)) < 50_000 and len(result.content[0].text.encode()) < 50_000
    return result.structured_content


async def failure(app, tool, **arguments):
    async with connected(app) as client:
        result = await client.call_tool(tool, arguments)
    assert result.is_error
    text = result.content[0].text
    assert "\n" not in text and text.endswith(".") and "Traceback" not in text and KEY not in text and TOKEN not in text
    return text


class FakeBackend:
    """Answers the paths the server uses, and remembers what it was asked."""

    def __init__(self):
        self.requests, self.headers = [], []
        self.documents = [self.document("d1", "Plants"), self.document("d2", "Rocks", pages=30, indexed_pages=10)]
        self.sections = [self.section(1, "Start", 1, 2), self.section(5, "Middle", 3, 8), self.section(9, "End", 9, 12)]
        self.section_text, self.answer, self.citations = "Some text.", "An answer.", [self.citation("A passage.")]
        self.questions, self.position, self.fail = [self.question()], 5, {}
        self.gate = asyncio.Event()
        self.gate.set()
        self.app = Starlette(routes=[Route("/{path:path}", self.handle, methods=["GET", "POST", "DELETE"])])

    @staticmethod
    def document(doc_id, title, **kw):
        return {"doc_id": doc_id, "title": title, "filename": f"{doc_id}.pdf", "size_bytes": 10, "uploaded_at": "2026-12-26T10:00:00+00:00",
                "knowledge": "ready", "sections": 3, "concepts": 4, "pages": 12, "indexed_pages": 12, **kw}

    @staticmethod
    def section(ordinal, title, start, end):
        return {"id": f"s{ordinal}", "ordinal": ordinal, "title": title, "depth": 1, "page_start": start, "page_end": end}

    @staticmethod
    def citation(passage):
        return {"at": 9, "page": 4, "section": "Middle", "passage": passage, "sentence": passage}

    @staticmethod
    def question():
        return {"id": "q1", "concept_id": "c1", "concept": "ATP", "question": "What is ATP?", "options": ["a", "b", "c", "d"], "difficulty": 0.5,
                "kind": "practice"}

    @staticmethod
    def job(job_id="j1", **kw):
        return {"job_id": job_id, "state": "running", "filename": "new.pdf", "created_at": "2026-12-26T10:00:00+00:00", "progress": 0.42,
                "stage": "indexing", **kw}

    def asked(self, end):
        return [body for method, path, body in self.requests if path.endswith(end) and method == "POST"]

    async def handle(self, request):
        path, body = request.url.path, json.loads(await request.body() or b"null")
        self.requests.append((request.method, path, body))
        self.headers.append(dict(request.headers))
        end = path.rsplit("/", 1)[-1]
        if end in self.fail:
            status, code, message = self.fail[end]
            return JSONResponse({"error": {"code": code, "message": message}}, status_code=status)
        if request.method == "DELETE":
            return JSONResponse({"status": "ok"})
        if end in ("chat", "summarize", "quiz"):
            await self.gate.wait()
        ids = {d["doc_id"]: d for d in self.documents}
        if "/documents/" in path and path.split("/documents/")[1].split("/")[0] not in ids:
            return JSONResponse({"error": {"code": "document_not_found", "message": "Document '/home/x/secret' not found."}}, status_code=404)
        if end in ids:
            return JSONResponse(ids[end])
        text = {"text": self.answer, "explanation": {"explanation": self.answer}}
        answers = {
            "documents": {"documents": self.documents}, "jobs": {"jobs": [self.job()]}, "j1": self.job(),
            "structure": {"doc_id": "d1", "title": "Plants", "format": "pdf", "pages": 12, "sections": self.sections},
            "text": {"ordinal": 5, "title": "Middle", "page_start": 3, "page_end": 8, "text": self.section_text},
            "learner": {"level": "intermediate", "prior": 0.4, "position": self.position, "concepts": [
                {"concept_id": "c1", "name": "ATP", "p_known": 0.9, "evidence": 2}, {"concept_id": "c2", "name": "Sugar", "p_known": 0.4, "evidence": 0}]},
            "review": {"items": [{"concept_id": "c1", "name": "ATP", "p_known": 0.9, "retention": 0.3, "last_seen": 1766700000.0, "due": True}]},
            "sessions": {"id": "temp", "doc_id": "d1", "title": "t", "created_at": 1.0, "updated_at": 1.0},
            "chat": {**text, "session_id": "temp", "message_id": 2, "citations": self.citations}, "summarize": text,
            "quiz": {"questions": self.questions},
        }
        if end not in answers:
            return Response(status_code=404)
        return JSONResponse(answers[end])


async def until(condition):
    for _ in range(500):
        if condition():
            return
        await asyncio.sleep(0.01)
    raise AssertionError("it did not happen in time")
