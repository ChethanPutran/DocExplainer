"""Contract test: the SDK against the real FastAPI app and the real system, over BOTH protocols, sync and async.

Only the language model is scripted. This is what keeps the SDK's own copy of the wire models and its two
protocol implementations in step with the server.
"""
import threading
import time

import httpx
import pytest
from fastapi.testclient import TestClient

sdk = pytest.importorskip("doc_explainer_sdk")
from doc_explainer.api import ApiSettings, create_app  # noqa: E402
from doc_explainer.api.service import DocumentApiService  # noqa: E402
from doc_explainer.orchestrator import System, SystemConfig  # noqa: E402

from fakes import BOOK, Brain, HashingEmbedder  # noqa: E402
from fakes import c as fakes_c

PROTOCOLS = ["rest", "rpc"]
BASE = "http://testserver"
_services = []


@pytest.fixture(autouse=True)
def _close_services():
    yield
    while _services:
        _services.pop().close()


def make_app(tmp_path, brain=None, **kw):
    settings = ApiSettings(data_dir=tmp_path / "api", **kw)
    system = System(SystemConfig(data_dir=tmp_path / "system"), llm=brain or Brain(), embedder=HashingEmbedder())
    service = DocumentApiService(system, settings)
    _services.append(service)
    return create_app(service=service, settings=settings)


@pytest.fixture
def book(tmp_path):
    p = tmp_path / "book.md"
    p.write_text(BOOK, encoding="utf-8")
    return p


def sync_client(app, protocol, **kw):
    return sdk.DocExplainerClient(BASE, protocol=protocol, http_client=TestClient(app), **kw)


def async_client(app, protocol, **kw):
    http = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url=BASE)
    return sdk.AsyncDocExplainerClient(BASE, protocol=protocol, http_client=http, **kw)


def ordinal(structure, title):
    return next(s.ordinal for s in structure.sections if s.title == title)


# ----------------------------------------------------------------------------- everything, over each protocol
@pytest.mark.parametrize("protocol", PROTOCOLS)
def test_sync_full_flow(tmp_path, book, protocol):
    c = sync_client(make_app(tmp_path), protocol)
    h = c.health()
    assert h.status == "ok" and h.protocols == ["rest", "rpc"] and ".md" in h.supported_types
    doc = c.register_document(book, poll_interval=0.02)
    assert (doc.title, doc.filename, doc.knowledge, doc.sections, doc.concepts) == ("Photosynthesis", "book.md", "ready", 4, 8)
    assert [d.doc_id for d in c.list_documents()] == [doc.doc_id] and c.get_document(doc.doc_id).title == "Photosynthesis"
    d = doc.doc_id

    s = c.get_structure(d)
    assert [(x.title, x.depth) for x in s.sections] == [("Photosynthesis", 1), ("Light reactions", 2), ("Calvin cycle", 2), ("Cellular respiration", 2)]
    calvin = ordinal(s, "Calvin cycle")
    assert c.get_section_id(d, 1, 0) in {x.ordinal for x in s.sections}

    r = c.explain(d, "The Calvin cycle uses ATP.", section_id=calvin)
    assert r.text.startswith("LEVEL=") and r.explanation.context_used["section"] == "Photosynthesis > Calvin cycle"
    assert r.explanation.style.level == "intermediate" and r.explanation.follow_up_questions == ["Why?"]
    assert c.explain(d, "ATP", section_id=calvin, style=sdk.ExplanationStyle(level="expert", depth="fixed")).text.startswith("LEVEL=expert")
    assert c.explain(d, "ATP", section_id=calvin, style={"level": sdk.ExplanationLevel.BEGINNER, "depth": "fixed"}).text.startswith("LEVEL=beginner")
    assert c.summarize(d, "x", section_id=calvin).text and c.ask(d, "What is ATP?", section_id=calvin).text
    ctx = c.get_context(d, calvin)
    assert ctx.document_context["introduces"] and "ATP" in ctx.user_knowledge

    k = c.get_knowledge(d)
    assert len(k.concepts) == 8 and k.as_of is None and any(x.type == "prerequisite_of" for x in k.relations)
    assert 0 < len(c.get_knowledge(d, upto=ordinal(s, "Light reactions") + 5).concepts) < 8
    sk = c.get_section_knowledge(d, calvin)
    assert {x.name for x in sk.introduces} == {"Calvin cycle", "carbon dioxide", "sugar"} and [x.title for x in sk.depends_on] == ["Light reactions"]
    assert [p.total_concepts for p in c.get_growth(d)] == [2, 4, 7, 8]
    assert [(x["name"], x["distance"]) for x in c.get_prerequisites(d, "cellular respiration").data] == [("sugar", 1), ("carbon dioxide", 2)]
    assert [x["name"] for x in c.get_learning_path(d, "cellular respiration").data][-1] == "cellular respiration"
    assert c.recommend_concepts(d, "photosynthesis").data

    diag = c.start_diagnostic(d, "beginner", known_topics=["photosynthesis"], questions=3)
    assert len(diag.questions) == 3 and diag.level == "beginner"
    assert c.explain(d, "The Calvin cycle uses ATP.", section_id=calvin).text.startswith("LEVEL=beginner")
    first = c.answer_quiz(d, diag.questions[0].id, 0)
    assert set(first.model_dump()) == {"correct", "correct_index", "explanation", "already_answered", "page", "passage"} and not first.already_answered
    assert c.answer_quiz(d, diag.questions[0].id, 1).already_answered
    assert c.finish_diagnostic(d).questions == []
    learner = c.get_learner(d)
    assert learner.concepts and all(0 <= b.p_known <= 1 for b in learner.concepts)
    quiz = c.practice_quiz(d, section_id=calvin, count=2)
    assert 1 <= len(quiz) <= 2 and quiz[0].kind == "practice"
    c.send_feedback(d, "too_hard", [learner.concepts[0].concept_id])
    c.mark_progress(d, calvin)
    assert c.get_learner(d).position is not None
    c.delete_document(d)
    with pytest.raises(sdk.NotFoundError):
        c.get_document(d)


@pytest.mark.asyncio
@pytest.mark.parametrize("protocol", PROTOCOLS)
async def test_async_full_flow(tmp_path, book, protocol):
    async with async_client(make_app(tmp_path), protocol) as c:
        doc = await c.register_document(book.read_bytes(), filename="book.md", poll_interval=0.02)
        d = doc.doc_id
        s = await c.get_structure(d)
        calvin = ordinal(s, "Calvin cycle")
        assert (await c.explain(d, "ATP", section_id=calvin)).text.startswith("LEVEL=")
        assert len((await c.get_knowledge(d)).concepts) == 8 and len(await c.get_growth(d)) == 4
        assert (await c.get_prerequisites(d, "cellular respiration")).data[0]["name"] == "sugar"
        diag = await c.start_diagnostic(d, "beginner", questions=2)
        assert len(diag.questions) == 2 and (await c.answer_quiz(d, diag.questions[0].id, 0)).explanation == "because"
        assert (await c.finish_diagnostic(d)).questions == [] and (await c.get_learner(d)).concepts
        assert len(await c.practice_quiz(d, count=1)) == 1
        await c.send_feedback(d, "too_easy", [(await c.get_learner(d)).concepts[0].concept_id])
        await c.mark_progress(d, calvin)
        await c.delete_document(d)


def test_rest_and_rpc_see_exactly_the_same_system(tmp_path, book):
    app = make_app(tmp_path)
    rest, rpc_ = sync_client(app, "rest"), sync_client(app, "rpc")
    d = rest.register_document(book, poll_interval=0.02).doc_id
    calvin = ordinal(rest.get_structure(d), "Calvin cycle")
    for call in (lambda c: c.get_structure(d), lambda c: c.get_knowledge(d), lambda c: c.get_growth(d),
                 lambda c: c.get_section_knowledge(d, calvin), lambda c: c.get_prerequisites(d, "cellular respiration"),
                 lambda c: c.get_learning_path(d, "cellular respiration"), lambda c: c.get_document(d)):
        assert call(rest) == call(rpc_)
    a, b = (c.explain(d, "The Calvin cycle uses ATP.", section_id=calvin) for c in (rest, rpc_))
    for x in (a, b):
        x.explanation.metadata.processing_time_ms = 0
    assert a == b


@pytest.mark.parametrize("protocol", PROTOCOLS)
def test_the_text_of_a_section_comes_with_its_subsections(tmp_path, book, protocol):
    app = make_app(tmp_path)
    c = sync_client(app, protocol, user_id="alice")
    d = c.register_document(book, poll_interval=0.02).doc_id
    s = c.get_structure(d)
    calvin = c.get_section_text(d, ordinal(s, "Calvin cycle"))
    assert calvin.title == "Calvin cycle" and calvin.text.startswith("The Calvin cycle uses ATP") and "respiration" not in calvin.text
    whole = c.get_section_text(d, ordinal(s, "Photosynthesis"))
    assert whole.text.startswith("Photosynthesis converts light") and calvin.text in whole.text
    with pytest.raises(sdk.InvalidRequestError):
        c.get_section_text(d, calvin.ordinal + 1)                                           # a paragraph, not a section
    with pytest.raises(sdk.NotFoundError):
        sync_client(app, protocol, user_id="bob").get_section_text(d, calvin.ordinal)


# ----------------------------------------------------------------------------- background jobs, progress
@pytest.mark.parametrize("protocol", PROTOCOLS)
def test_registration_progress_is_visible_from_the_sdk(tmp_path, book, protocol):
    brain = Brain()
    brain.gate = threading.Event()
    c = sync_client(make_app(tmp_path, brain), protocol)
    job = c.start_registration(book)
    assert not job.done
    deadline = time.time() + 10
    while time.time() < deadline and not any("build a knowledge graph" in s for s, _ in brain.calls):
        time.sleep(0.02)
    mid = c.get_job(job.job_id)
    assert mid.state == "running" and 0.35 <= mid.progress < 1.0 and mid.stage.startswith("reading")
    seen = []
    threading.Timer(0.2, brain.gate.set).start()
    done = c.wait_for_job(job.job_id, poll_interval=0.02, on_update=lambda j: seen.append((j.state, j.progress)))
    assert done.state == "succeeded" and done.progress == 1.0 and done.document.knowledge == "ready"
    assert seen[-1][0] == "succeeded"


@pytest.mark.parametrize("protocol", PROTOCOLS)
def test_a_corrupt_file_raises_ProcessingError_naming_the_file(tmp_path, protocol):
    c = sync_client(make_app(tmp_path), protocol)
    with pytest.raises(sdk.ProcessingError) as e:
        c.register_document(b"definitely not a pdf", filename="broken.pdf", poll_interval=0.02)
    assert e.value.code == "processing_failed" and "broken.pdf" in e.value.message


@pytest.mark.parametrize("protocol", PROTOCOLS)
def test_uploading_the_same_file_again_is_instant_and_not_reprocessed(tmp_path, book, protocol):
    brain = Brain()
    c = sync_client(make_app(tmp_path, brain), protocol)
    first = c.register_document(book, poll_interval=0.02)
    calls = len(brain.calls)
    job = c.start_registration(book)
    assert job.done and job.reused and job.document.doc_id == first.doc_id and len(brain.calls) == calls


@pytest.mark.parametrize("protocol", PROTOCOLS)
def test_a_full_queue_surfaces_as_a_retryable_error(tmp_path, protocol):
    brain = Brain()
    brain.gate = threading.Event()
    c = sync_client(make_app(tmp_path, brain, max_jobs_per_user=1), protocol)
    c.start_registration((BOOK + "\n\nA\n").encode(), filename="a.md")
    with pytest.raises(sdk.ServerBusyError) as e:
        c.start_registration((BOOK + "\n\nB\n").encode(), filename="b.md")
    assert e.value.code == "queue_full" and isinstance(e.value, sdk.ServerUnavailableError)
    brain.gate.set()


@pytest.mark.parametrize("protocol", PROTOCOLS)
def test_questions_are_answered_while_another_document_is_still_processing(tmp_path, book, protocol):
    brain = Brain()
    c = sync_client(make_app(tmp_path, brain), protocol)
    d = c.register_document(book, poll_interval=0.02).doc_id
    brain.gate = threading.Event()
    other = c.start_registration(b"# Rocks\n\nRocks are made of minerals.\n\n## More\n\nMore about geology.\n", filename="r.md")
    deadline = time.time() + 10
    while time.time() < deadline and not any("geology" in u for _, u in brain.calls):
        time.sleep(0.02)
    t0 = time.time()
    assert c.ask(d, "What is the Calvin cycle?").text.startswith("LEVEL=") and time.time() - t0 < 3
    brain.gate.set()
    c.wait_for_job(other.job_id, poll_interval=0.02)


# ----------------------------------------------------------------------------- errors, auth, isolation
@pytest.mark.parametrize("protocol", PROTOCOLS)
def test_errors_map_to_the_same_exceptions(tmp_path, book, protocol):
    c = sync_client(make_app(tmp_path), protocol)
    d = c.register_document(book, poll_interval=0.02).doc_id
    with pytest.raises(sdk.NotFoundError) as e:
        c.get_document("nope")
    assert e.value.code == "document_not_found"
    with pytest.raises(sdk.NotFoundError) as e:
        c.get_prerequisites(d, "unobtainium")
    assert e.value.code == "concept_not_found"
    with pytest.raises(sdk.NotFoundError) as e:
        c.answer_quiz(d, "no-such-question", 0)
    assert e.value.code == "question_not_found"
    with pytest.raises(sdk.InvalidRequestError) as e:
        c.register_document(b"x", filename="virus.exe")
    assert e.value.code == "unsupported_file_type"
    with pytest.raises(sdk.InvalidRequestError) as e:
        c.explain(d, "")
    assert e.value.code == "invalid_params"
    with pytest.raises(sdk.InvalidRequestError):
        c.get_section_knowledge(d, 3)                                                       # not a section's position


@pytest.mark.parametrize("protocol", PROTOCOLS)
def test_api_key_and_user_isolation(tmp_path, book, protocol):
    app = make_app(tmp_path, api_key="secret")
    with pytest.raises(sdk.AuthenticationError):
        sync_client(app, protocol).list_documents()
    with pytest.raises(sdk.AuthenticationError):
        sync_client(app, protocol, api_key="wrong").list_documents()
    if protocol == "rest":
        assert sync_client(app, protocol).health().status == "ok"                           # health is open
    alice = sync_client(app, protocol, api_key="secret", user_id="alice")
    bob = sync_client(app, protocol, api_key="secret", user_id="bob")
    d = alice.register_document(book, poll_interval=0.02).doc_id
    assert alice.get_document(d).doc_id == d and alice.get_learner(d).concepts
    for call in (lambda: bob.get_document(d), lambda: bob.get_structure(d), lambda: bob.get_knowledge(d), lambda: bob.get_learner(d),
                 lambda: bob.ask(d, "x"), lambda: bob.practice_quiz(d)):
        with pytest.raises(sdk.NotFoundError):
            call()
    assert bob.list_documents() == []


def test_a_protocol_the_server_does_not_serve_is_a_clear_error(tmp_path):
    rest_only = make_app(tmp_path / "a", enable_rpc=False)
    with pytest.raises(sdk.DocExplainerError) as e:
        sync_client(rest_only, "rpc").health()
    assert e.value.status == 404
    rpc_only = make_app(tmp_path / "b", enable_rest=False)
    assert sync_client(rpc_only, "rpc").health().protocols == ["rpc"]
    with pytest.raises(sdk.DocExplainerError):
        sync_client(rpc_only, "rest").health()


# ----------------------------------------------------------------------------- knowledge that carries over (D12)
@pytest.mark.parametrize("protocol", PROTOCOLS)
def test_a_reader_says_what_they_know_and_what_is_not_the_same(tmp_path, book, protocol):
    c = sync_client(make_app(tmp_path), protocol)
    a = c.register_document(book, poll_interval=0.02).doc_id
    b = c.register_document((BOOK + "\nMore.\n").encode(), filename="b.md", poll_interval=0.02).doc_id

    def atp():
        return next(x for x in c.get_learner(b).concepts if x.name == "ATP")
    assert atp().carried_from is None
    for _ in range(3):
        c.say_known(a, "ATP", True)
    assert atp().carried_from.doc_id == a and atp().carried_from.title == "Photosynthesis"
    assert (c.get_learner(b).known_before, c.get_learner(b).total) == (1, 8)
    c.not_same_concept(b, "ATP", a)
    assert atp().carried_from is None and c.get_learner(b).known_before == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("protocol", PROTOCOLS)
async def test_the_same_with_the_async_client(tmp_path, book, protocol):
    async with async_client(make_app(tmp_path), protocol) as c:
        a = (await c.register_document(book, poll_interval=0.02)).doc_id
        b = (await c.register_document((BOOK + "\nMore.\n").encode(), filename="b.md", poll_interval=0.02)).doc_id
        for _ in range(3):
            await c.say_known(a, "ATP", True)
        assert (await c.get_learner(b)).known_before == 1
        await c.not_same_concept(b, "ATP", a)
        assert (await c.get_learner(b)).known_before == 0


# ----------------------------------------------------------------------------- the daily review (D13)
@pytest.mark.parametrize("protocol", PROTOCOLS)
def test_the_daily_review_over_both_protocols(tmp_path, book, protocol):
    c = sync_client(make_app(tmp_path), protocol)
    d = c.register_document(book, poll_interval=0.02).doc_id
    c.say_known(d, "ATP", False)
    r = c.daily_review(time_zone="Asia/Kolkata")
    assert (r.due, r.today, r.items) == (0, 0, []) and r.next_due_at > time.time()
    assert c.review_questions() == [] and c.get_review(d, time_zone="Asia/Kolkata")[0].due_at == r.next_due_at
    [q] = c.review_questions(count=3, anyway=True)
    assert (q.kind, q.doc_id, q.title, q.concept) == ("review", d, "Photosynthesis", "ATP")
    assert c.review_questions(have=[q.id], anyway=True) == []
    assert c.answer_quiz(q.doc_id, q.id, 0).passage
    out = c.export_review(d)
    assert out.filename == "Photosynthesis - Anki.txt" and out.cards + out.left_out == 8 and "energy currency" in out.text
    assert c.export_review().cards == out.cards
    with pytest.raises(sdk.DocExplainerError):
        c.daily_review(time_zone="Nowhere/Land")
    with pytest.raises(sdk.NotFoundError):
        c.export_review("nope")


@pytest.mark.asyncio
@pytest.mark.parametrize("protocol", PROTOCOLS)
async def test_the_daily_review_with_the_async_client(tmp_path, book, protocol):
    async with async_client(make_app(tmp_path), protocol) as c:
        d = (await c.register_document(book, poll_interval=0.02)).doc_id
        await c.say_known(d, "ATP", False)
        assert (await c.daily_review()).due == 0 and len(await c.get_review(d)) == 1
        assert [q.concept for q in await c.review_questions(anyway=True)] == ["ATP"] and (await c.export_review()).cards


# ----------------------------------------------------------------------------- search (D17)
@pytest.mark.parametrize("protocol", PROTOCOLS)
def test_search_over_both_protocols(tmp_path, book, protocol):
    c = sync_client(make_app(tmp_path), protocol)
    d = c.register_document(book, poll_interval=0.02).doc_id
    r = c.search("chloro")
    assert [g.kind for g in r.groups] == ["titles", "text", "notes", "conversations"] and r.complete
    [hit, *_] = r.groups[1].hits
    assert hit.doc_id == d and hit.title == "Photosynthesis" and hit.snippet[slice(*hit.marks[0])].lower().startswith("chloro")
    [only] = c.search("chloro", kinds=["text"], doc_id=d, interactive=[d], limit=1).groups
    assert len(only.hits) == 1
    with pytest.raises(sdk.DocExplainerError):
        c.search("")
    with pytest.raises(sdk.NotFoundError):
        c.search("x", doc_id="nope")


@pytest.mark.asyncio
@pytest.mark.parametrize("protocol", PROTOCOLS)
async def test_search_with_the_async_client(tmp_path, book, protocol):
    async with async_client(make_app(tmp_path), protocol) as c:
        d = (await c.register_document(book, poll_interval=0.02)).doc_id
        assert (await c.search("chloro", kinds=["text"], limit=1)).groups[0].hits[0].doc_id == d


# ----------------------------------------------------------------------------- terms (D18)
@pytest.mark.parametrize("protocol", PROTOCOLS)
def test_terms_up_to_a_position_over_both_protocols(tmp_path, book, protocol):
    c = sync_client(make_app(tmp_path), protocol)
    d = c.register_document(book, poll_interval=0.02).doc_id
    last = c.get_structure(d).sections[-1].ordinal
    everything, before = ({t.name: t for t in c.get_terms(d, upto)} for upto in (None, last - 1))
    assert "cellular respiration" in everything and "cellular respiration" not in before
    assert everything["photosynthesis"].definition.startswith("The opposite") and before["photosynthesis"].definition.startswith("Making")
    t = before["ATP"]
    assert (t.defined.page, t.defined.section, t.evidence, t.carried_from) == (None, "Light reactions", 0, None) and "ATP" in t.defined.passage
    assert before["sugar"].definition == "" and before["sugar"].defined is None and before["sugar"].introduced.section == "Calvin cycle"
    with pytest.raises(sdk.NotFoundError):
        c.get_terms("nope")


@pytest.mark.asyncio
@pytest.mark.parametrize("protocol", PROTOCOLS)
async def test_terms_with_the_async_client(tmp_path, book, protocol):
    async with async_client(make_app(tmp_path), protocol) as c:
        d = (await c.register_document(book, poll_interval=0.02)).doc_id
        assert "ATP" in [t.name for t in await c.get_terms(d)]


def test_the_graph_as_of_a_position_has_no_definition_from_after_it(tmp_path):
    """ISS-0061: the concept is introduced early and defined later."""
    late = {"One": {"concepts": [fakes_c("enzyme")], "relations": []},
            "Two": {"concepts": [fakes_c("enzyme", "defines", definition="A protein that speeds up a reaction.")], "relations": []}}
    c = sync_client(make_app(tmp_path, Brain(late)), "rest")
    d = c.register_document(b"# One\n\nAn enzyme is used here.\n\n# Two\n\nAn enzyme is a protein.\n", filename="e.md", poll_interval=0.02).doc_id
    one, two = (s.ordinal for s in c.get_structure(d).sections)
    assert [x.definition for x in c.get_knowledge(d, two - 1).concepts] == [""]
    assert [x.definition for x in c.get_section_knowledge(d, one).introduces] == [""]
    assert [t.definition for t in c.get_terms(d, two - 1)] == [""]
    assert "protein" in c.get_knowledge(d).concepts[0].definition and "protein" in c.get_section_knowledge(d, two).uses_earlier[0].definition
