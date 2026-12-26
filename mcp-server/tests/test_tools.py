"""What the assistant gets from each tool, over the real protocol."""
import asyncio
import json

import httpx
import pytest
from support import FakeBackend, call, connected, failure, running, until

pytestmark = pytest.mark.asyncio

PARAMETERS = {
    "list_documents": {"query"}, "get_document": {"doc_id"}, "get_outline": {"doc_id"}, "list_jobs": set(), "get_job": {"job_id"},
    "get_learning_status": {"doc_id"}, "ask_document": {"doc_id", "question", "section_id"}, "summarize_section": {"doc_id", "section_id"},
    "make_quiz": {"doc_id", "section_id", "count"}, "get_answer": {"answer_id"},
}
CHANGES = {"ask_document", "make_quiz"}
USES_MODEL = {"ask_document", "summarize_section", "make_quiz"}


async def test_the_list_of_tools_is_exactly_the_agreed_one():
    async with running(FakeBackend().app) as app, connected(app) as client:
        tools = {t.name: t for t in (await client.list_tools()).tools}
    assert {n: set(t.input_schema.get("properties", {})) for n, t in tools.items()} == PARAMETERS
    for name, tool in tools.items():
        assert 60 <= len(tool.description) <= 600, name
        assert "language model" in tool.description, name
        assert tool.output_schema["type"] == "object", name
        assert all(0 < len(p["description"]) < 200 for p in tool.input_schema.get("properties", {}).values()), name
        assert tool.annotations.read_only_hint == (name not in CHANGES) and tool.annotations.destructive_hint is False, name
        assert tool.annotations.open_world_hint == (name in USES_MODEL), name


async def test_the_reading_tools():
    b = FakeBackend()
    async with running(b.app) as app:
        docs = await call(app, "list_documents")
        assert docs == {"count": 2, "truncated": False, "documents": [
            {"doc_id": "d1", "title": "Plants", "pages": 12, "ready": True, "pages_processed": 12},
            {"doc_id": "d2", "title": "Rocks", "pages": 30, "ready": False, "pages_processed": 10}]}
        assert [d["doc_id"] for d in (await call(app, "list_documents", query="rOCK"))["documents"]] == ["d2"]
        assert (await call(app, "list_documents", query="nothing")) == {"documents": [], "count": 0, "truncated": False}
        doc = await call(app, "get_document", doc_id="d1")
        assert (doc["filename"], doc["sections"], doc["knowledge_graph"], doc["ready"]) == ("d1.pdf", 3, "ready", True)
        outline = await call(app, "get_outline", doc_id="d1")
        assert outline["sections"][1] == {"section_id": 5, "title": "Middle", "page": 3, "page_end": 8, "depth": 1} and outline["count"] == 3
        assert (await call(app, "list_jobs"))["jobs"][0]["progress_percent"] == 42
        assert (await call(app, "get_job", job_id="j1"))["state"] == "running"
        status = await call(app, "get_learning_status", doc_id="d1")
        assert status["reading_position"] == {"section_id": 5, "title": "Middle", "page": 3}
        assert status["concepts"][0] == {"name": "ATP", "known": 0.9, "evidence": 2}
        assert status["review"][0]["due"] is True and status["review"][0]["last_seen"].endswith("Z")
    assert not any(b.asked(end) for end in ("chat", "ask", "summarize", "quiz"))


async def test_a_question_searches_everything_unless_a_section_is_named_and_leaves_no_session():
    b = FakeBackend()
    async with running(b.app) as app:
        r = await call(app, "ask_document", doc_id="d1", question="What is it?")
        assert r == {"status": "done", "doc_id": "d1", "answer": "An answer.", "truncated": False, "searched": "the whole document",
                     "citations": [{"page": 4, "section": "Middle", "passage": "A passage.", "position": 9}]}
        assert (await call(app, "ask_document", doc_id="d1", question="And?", section_id=5))["searched"].endswith("section 5")
        note = (await call(app, "ask_document", doc_id="d2", question="What?"))["note"]
    assert [(c["section_id"], c["session_id"]) for c in b.asked("/chat")] == [(9, "temp"), (5, "temp"), (9, "temp")]
    assert len(b.asked("/sessions")) == sum(m == "DELETE" and p.endswith("/sessions/temp") for m, p, _ in b.requests) == 3
    assert "first 10 of 30 pages" in note


async def test_the_session_is_deleted_when_the_model_fails_too():
    b = FakeBackend()
    b.fail["chat"] = (422, "processing_failed", "The language model call failed: secret text")
    async with running(b.app) as app:
        text = await failure(app, "ask_document", doc_id="d1", question="What?")
    assert "language model failed" in text and "secret" not in text
    assert any(m == "DELETE" for m, _, _ in b.requests)


async def test_a_section_that_does_not_exist_is_refused_before_the_model_is_called():
    b = FakeBackend()
    async with running(b.app) as app:
        for tool, extra in (("ask_document", {"question": "x"}), ("summarize_section", {}), ("make_quiz", {})):
            assert "get_outline" in await failure(app, tool, doc_id="d1", section_id=6, **extra)
    assert not any(b.asked(end) for end in ("/chat", "/summarize", "/quiz"))


async def test_a_long_section_is_cut_and_the_result_says_so():
    b = FakeBackend()
    async with running(b.app) as app:
        short = await call(app, "summarize_section", doc_id="d1", section_id=5)
        assert short["summary"] == "An answer." and short["section_cut"] is False and "note" not in short
        b.section_text = "x" * 20_500
        long = await call(app, "summarize_section", doc_id="d1", section_id=5)
        b.section_text = " "
        assert "no text" in await failure(app, "summarize_section", doc_id="d1", section_id=5)
    assert (long["section_cut"], long["characters_read"], long["characters_total"]) == (True, 20_000, 20_500) and "20000 of 20500" in long["note"]
    assert [len(x["selected_text"]) for x in b.asked("/summarize")] == [10, 20_000]


async def test_a_quiz_covers_what_was_read_or_everything():
    b = FakeBackend()
    async with running(b.app) as app:
        quiz = await call(app, "make_quiz", doc_id="d1", count=1)
        assert quiz["covers"] == "what has been read so far" and quiz["questions"][0]["options"] == ["a", "b", "c", "d"]
        b.position = None
        assert (await call(app, "make_quiz", doc_id="d1"))["covers"] == "the whole document"
        await call(app, "make_quiz", doc_id="d1", section_id=5)
        b.questions = []
        assert "knowledge graph" in await failure(app, "make_quiz", doc_id="d1")
    assert [x.get("section_id") for x in b.asked("/quiz")] == [None, 9, 5, 9]


# ----------------------------------------------------------------------------- slow answers
async def test_a_slow_answer_is_collected_later_with_one_model_call():
    b = FakeBackend()
    b.gate.clear()
    async with running(b.app, wait_seconds=0.1) as app:
        first = await call(app, "ask_document", doc_id="d1", question="Slow?")
        assert set(first) == {"status", "answer_id"} and first["status"] == "running"
        assert await call(app, "ask_document", doc_id="d1", question="Slow?") == first          # a retry joins it
        assert (await call(app, "get_answer", answer_id=first["answer_id"]))["status"] == "running"
        b.gate.set()
        await until(lambda: any(m == "DELETE" for m, _, _ in b.requests))
        done = await call(app, "get_answer", answer_id=first["answer_id"])
        assert done["status"] == "done" and done["answer"] == "An answer." and done["citations"] and done["tool"] == "ask_document"
        assert await call(app, "get_answer", answer_id=first["answer_id"]) == done
    assert len(b.asked("/chat")) == 1


async def test_a_client_that_gives_up_does_not_stop_the_answer():
    b = FakeBackend()
    b.gate.clear()
    async with running(b.app, wait_seconds=0.3) as app:
        with pytest.raises(TimeoutError):
            async with asyncio.timeout(0.15):
                await call(app, "ask_document", doc_id="d1", question="Slow?")
        await until(lambda: b.asked("/chat"))
        again = await call(app, "ask_document", doc_id="d1", question="Slow?")
        b.gate.set()
        assert (await call(app, "get_answer", answer_id=again["answer_id"]))["answer"] == "An answer."
    assert len(b.asked("/chat")) == 1


async def test_a_slow_failure_is_told_by_get_answer_and_an_unknown_id_is_explained():
    b = FakeBackend()
    b.gate.clear()
    b.questions = []
    async with running(b.app, wait_seconds=0.1) as app:
        quiz = await call(app, "make_quiz", doc_id="d1")
        b.gate.set()
        assert "knowledge graph" in await failure(app, "get_answer", answer_id=quiz["answer_id"])
        assert "unknown or has expired" in await failure(app, "get_answer", answer_id="0" * 32)


async def test_stopping_the_server_deletes_the_session_of_an_unfinished_question():
    b = FakeBackend()
    b.gate.clear()
    async with running(b.app, wait_seconds=0.1) as app:
        await call(app, "ask_document", doc_id="d1", question="Slow?")
    assert any(m == "DELETE" for m, _, _ in b.requests)


# ----------------------------------------------------------------------------- limits
@pytest.mark.parametrize("letter", ["x", "अ", '"'])
async def test_large_results_are_cut_and_say_so(letter):
    b = FakeBackend()
    b.documents += [b.document(f"n{i}", letter * 100) for i in range(900)]
    b.sections = [b.section(i, letter * 400, i, i) for i in range(1, 900)]
    b.answer, b.citations = letter * 90_000, [b.citation(letter * 5_000)] * 60
    async with running(b.app) as app:                       # ``call`` checks the size
        docs = await call(app, "list_documents")
        assert docs["truncated"] and docs["count"] == 902 and 20 < len(docs["documents"]) < 902
        assert (await call(app, "get_outline", doc_id="d1"))["truncated"]
        answer = await call(app, "ask_document", doc_id="d1", question="Long?")
        assert answer["truncated"] and answer["answer"].endswith("…") and answer["citations"]
        assert (await call(app, "summarize_section", doc_id="d1", section_id=1))["truncated"]


async def test_wrong_parameters_are_named_without_repeating_them():
    b = FakeBackend()
    async with running(b.app) as app:
        assert "question" in await failure(app, "ask_document", doc_id="d1", question="  ")
        text = await failure(app, "ask_document", doc_id="d1", question="private " * 600)
        assert "question" in text and "private" not in text
        assert "count" in await failure(app, "make_quiz", doc_id="d1", count=11)
        for bad in ("..", "a/b", "d1?x=1", ""):
            assert "doc_id" in await failure(app, "get_document", doc_id=bad)
    assert b.requests == []


# ----------------------------------------------------------------------------- a backend that does not work
async def test_the_backend_is_down():
    def refuse(request):
        raise httpx.ConnectError("refused", request=request)
    async with running(httpx.MockTransport(refuse)) as app:
        for tool, arguments in (("list_documents", {}), ("ask_document", {"doc_id": "d1", "question": "x"})):
            assert "start doc-explainer-server" in await failure(app, tool, **arguments)


async def test_the_backend_is_too_slow_for_a_lookup():
    def hang(request):
        raise httpx.ReadTimeout("slow", request=request)
    async with running(httpx.MockTransport(hang)) as app:
        assert "did not answer in time" in await failure(app, "list_documents")


@pytest.mark.parametrize("status, code, expected", [
    (401, "unauthorized", "DOC_EXPLAINER_API_KEY"), (503, "not_ready", "still starting"), (500, "internal_error", "internal error"),
    (500, "something_new", "look in its log")])
async def test_errors_of_the_backend_become_one_plain_sentence(status, code, expected):
    b = FakeBackend()
    b.fail["documents"] = (status, code, "Traceback /home/someone/secret.pdf")
    async with running(b.app) as app:
        text = await failure(app, "list_documents")
    assert expected in text and "secret" not in text


async def test_unknown_ids_and_failed_jobs():
    b = FakeBackend()
    async with running(b.app) as app:
        for tool, extra in (("get_document", {}), ("get_outline", {}), ("get_learning_status", {}), ("ask_document", {"question": "x"})):
            text = await failure(app, tool, doc_id="nope", **extra)
            assert "list_documents" in text and "list_jobs" in text and "/home" not in text
        b.fail["zzz"] = (404, "job_not_found", "no")
        assert "list_jobs" in await failure(app, "get_job", job_id="zzz")
        b.job = lambda *a, **k: FakeBackend.job(state="failed", error={"code": "processing_failed", "message": "/home/x/secret.pdf is broken"})
        assert "secret" not in json.dumps(await call(app, "list_jobs"))


async def test_another_program_at_the_backends_address():
    async with running(httpx.MockTransport(lambda request: httpx.Response(200, text="<html>"))) as app:
        assert "DOC_EXPLAINER_URL" in await failure(app, "list_documents")


async def test_nothing_private_is_logged(caplog):
    caplog.set_level("DEBUG", logger="doc_explainer_mcp")
    caplog.set_level("INFO", logger="mcp")
    b = FakeBackend()
    b.answer, b.sections[0]["page_start"] = "PRIVATE-ANSWER", "PRIVATE-TEXT"            # does not fit the schema: a crash
    async with running(b.app) as app:
        assert "again" in await failure(app, "get_outline", doc_id="d1")
        assert "again" in await failure(app, "ask_document", doc_id="d1", question="PRIVATE-QUESTION")
    assert "failed unexpectedly" in caplog.text and "PRIVATE" not in caplog.text
