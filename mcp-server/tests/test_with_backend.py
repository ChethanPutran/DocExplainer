"""The MCP server on the real backend (stores, retrieval, conversations), with the scripted model of the backend's tests."""
import sys
import threading
import time
from pathlib import Path

import pytest

pytest.importorskip("doc_explainer", reason="needs the backend installed: run it with the environment at the root of the repository")
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests"))

from doc_explainer.api import ApiSettings, create_app  # noqa: E402
from doc_explainer.api.service import DocumentApiService  # noqa: E402
from doc_explainer.orchestrator import System, SystemConfig  # noqa: E402
from fakes import BOOK, Brain, HashingEmbedder  # noqa: E402
from support import KEY, call, failure, running  # noqa: E402

FILLER = "".join(f"\n## Chapter {i}\n\nThis chapter talks about topic number {i} at some length.\n" for i in range(12))
LATE = "\n## Appendix\n\nThe zebrafish experiment used exactly forty-two aquariums.\n"
USER = "default"


class CitingBrain(Brain):
    """Cites the first passage it was given."""

    def stream_text(self, system, user, image=None):
        self.calls.append((system, user))
        if self.stream_gate is not None:
            self.stream_gate.wait(10)
        yield "Forty-two aquariums were used [[P1]].\n===FOLLOW-UPS===\n- Why?\n"


@pytest.fixture
def backend(tmp_path):
    brain = CitingBrain()
    system = System(SystemConfig(data_dir=tmp_path / "system"), llm=brain, embedder=HashingEmbedder())
    service = DocumentApiService(system, ApiSettings(data_dir=tmp_path / "api", api_key=KEY))
    job = service.register_document(USER, "book.md", (BOOK + FILLER + LATE).encode())
    deadline = time.time() + 30
    while service.get_job(USER, job.job_id).state not in ("succeeded", "failed") and time.time() < deadline:
        time.sleep(0.02)
    doc = service.get_job(USER, job.job_id).document
    brain.calls.clear()
    yield create_app(service=service, settings=service._settings), service, brain, doc.doc_id
    service.close()


async def test_a_question_without_a_section_reaches_the_end_of_the_document(backend):
    app, service, brain, doc_id = backend
    question = "How many aquariums did the zebrafish experiment use?"
    async with running(app, wait_seconds=20) as mcp:
        sections = {s["title"]: s["section_id"] for s in (await call(mcp, "get_outline", doc_id=doc_id))["sections"]}
        r = await call(mcp, "ask_document", doc_id=doc_id, question=question)
        assert "forty-two aquariums" in brain.calls[-1][1]
        assert r["answer"] == "Forty-two aquariums were used." and r["citations"][0]["passage"] and r["citations"][0]["section"]
        await call(mcp, "ask_document", doc_id=doc_id, question=question, section_id=sections["Light reactions"])
        assert "forty-two aquariums" not in brain.calls[-1][1]           # nothing after the section
        early = await call(mcp, "ask_document", doc_id=doc_id, question="What does chlorophyll absorb?")
        assert "Chlorophyll absorbs light" in brain.calls[-1][1] and early["status"] == "done"
    assert len(brain.calls) == 3


async def test_questions_do_not_touch_the_conversation_in_the_app_or_the_reading_position(backend):
    app, service, brain, doc_id = backend
    mine = service.create_session(USER, doc_id, "Mine")
    async with running(app, wait_seconds=20) as mcp:
        await call(mcp, "ask_document", doc_id=doc_id, question="What is chlorophyll?")
        await call(mcp, "summarize_section", doc_id=doc_id, section_id=1)
        await call(mcp, "ask_document", doc_id=doc_id, question="Tell me more")
        assert "What is chlorophyll" not in brain.calls[-1][1]            # questions do not see each other
        status = await call(mcp, "get_learning_status", doc_id=doc_id)
    sessions = service.list_sessions(USER, doc_id).sessions
    assert [(s.id, s.messages, s.updated_at) for s in sessions] == [(mine.id, 0, mine.updated_at)]
    assert "reading_position" not in status
    assert next(c for c in status["concepts"] if c["name"] == "chlorophyll")["evidence"] > 0      # weak evidence, as D10 says


async def test_summary_quiz_and_errors_on_the_real_service(backend):
    app, service, brain, doc_id = backend
    async with running(app, wait_seconds=20) as mcp:
        sections = {s["title"]: s["section_id"] for s in (await call(mcp, "get_outline", doc_id=doc_id))["sections"]}
        s = await call(mcp, "summarize_section", doc_id=doc_id, section_id=sections["Calvin cycle"])
        assert s["section_title"] == "Calvin cycle" and "fix carbon dioxide" in brain.calls[-1][1]
        quiz = await call(mcp, "make_quiz", doc_id=doc_id, count=2)
        assert quiz["covers"] == "the whole document" and len(quiz["questions"]) == 2 and "answer_index" not in quiz["questions"][0]
        job = (await call(mcp, "list_jobs"))["jobs"][0]
        assert job["doc_id"] == doc_id and await call(mcp, "get_job", job_id=job["job_id"]) == job
        doc = await call(mcp, "get_document", doc_id=doc_id)
        assert doc["ready"] and doc["title"] == "Photosynthesis" and (await call(mcp, "list_documents"))["documents"][0]["doc_id"] == doc_id
        assert "list_documents" in await failure(mcp, "get_document", doc_id="nope")
    async with running(app, user_id="someone-else") as mcp:
        assert (await call(mcp, "list_documents"))["count"] == 0
    async with running(app, api_key="wrong") as mcp:
        assert "DOC_EXPLAINER_API_KEY" in await failure(mcp, "list_documents")


async def test_a_slow_answer_costs_one_model_call(backend):
    app, service, brain, doc_id = backend
    brain.stream_gate = threading.Event()
    try:
        async with running(app, wait_seconds=0.5) as mcp:
            first = await call(mcp, "ask_document", doc_id=doc_id, question="How many aquariums?")
            assert first["status"] == "running"
            brain.stream_gate.set()
            for _ in range(20):
                r = await call(mcp, "get_answer", answer_id=first["answer_id"])
                if r["status"] == "done":
                    break
            assert r["answer"].startswith("Forty-two") and len(brain.calls) == 1
    finally:
        brain.stream_gate.set()
