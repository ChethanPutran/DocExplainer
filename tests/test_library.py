"""One question to several documents (docs/design/d11-ask-across-documents.md)."""
import json
import random
import time

import httpx
import pytest
from fastapi.testclient import TestClient

import doc_explainer_sdk as sdk
from doc_explainer.api import ApiSettings, create_app
from doc_explainer.api.schemas import SearchBody
from doc_explainer.api.service import DocumentApiService
from doc_explainer.core.common.ports import Chunk, Hit
from doc_explainer.core.tutor.across import MAX_CHARS, PASSAGES, PER_DOCUMENT, InScope, find_passages
from doc_explainer.core.tutor.policy import plan_adaptation
from doc_explainer.core.tutor.prompts import library_prompt
from doc_explainer.orchestrator import System, SystemConfig

from fakes import Brain, HashingEmbedder

BASE = "http://testserver"
FACTS = {"Whales": "Whales breathe air and feed their young with milk.", "Trains": "Trains run on steel rails between stations.",
         "Bread": "Bread rises because yeast makes gas in the dough."}


class Cites(Brain):
    """Says which passages it was given: one statement for each, with its marker."""

    def stream_text(self, system, user, image=None):
        if "study notes" in system:
            yield from super().stream_text(system, user, image)
            return
        self.calls.append((system, user))
        lines = [line for line in user.splitlines() if line.startswith("[P")]
        yield "Here it is. "
        for line in lines:
            number = line[2:line.index("]")]
            text = user[user.index(line) + len(line) + 1:].split("\n\n")[0]
            yield f"{text.split('.')[0]} [[P{number}]]. "
        yield "\n===FOLLOW-UPS===\n- And then?\n"


class Desk:
    """A server with documents, and clients for it."""

    def __init__(self, tmp_path):
        self.brain, self.folder = Cites({}), tmp_path
        self.system = System(SystemConfig(data_dir=tmp_path / "system"), llm=self.brain, embedder=HashingEmbedder())
        settings = ApiSettings(data_dir=tmp_path / "api")
        self.service = DocumentApiService(self.system, settings)
        self.app = create_app(service=self.service, settings=settings)
        self.rest = self.client("rest")

    def client(self, protocol="rest", **kw):
        return sdk.DocExplainerClient(BASE, protocol=protocol, http_client=TestClient(self.app), **kw)

    def add(self, title, text, client=None):
        path = self.folder / f"{title}.md"
        path.write_text(f"# {title}\n\n{text}\n", encoding="utf-8")
        return (client or self.rest).register_document(path, poll_interval=0.02, build_graph=False).doc_id

    def paper(self, title, **more):
        return self.rest.add_paper(title=title, **more)

    def prompt(self):
        return self.brain.calls[-1][1]


@pytest.fixture
def desk(tmp_path):
    d = Desk(tmp_path)
    yield d
    d.service.close()


@pytest.fixture
def three(desk):
    return {title: desk.add(title, text) for title, text in FACTS.items()}


# ----------------------------------------------------------------------------- which passages
class Shelf:
    """A vector index in which the scores are given."""

    def __init__(self, scores, size=100):
        self.scores, self.size, self.asked = scores, size, []

    def search(self, doc_id, vector, k=5, max_ordinal=None):
        self.asked.append((doc_id, k, max_ordinal))
        return [Hit(Chunk(f"{doc_id}{i}", f"{doc_id}{i}".ljust(self.size, "x"), "", "paragraph", i, 1), s)
                for i, s in enumerate(self.scores[doc_id][:k])]


def ids(found):
    return [h.chunk.id for _, h in found]


def test_up_to_six_documents_each_have_a_passage_even_if_one_scores_highest_everywhere():
    scores = {"a": [.9, .89, .88, .87, .86], **{d: [.2, .1] for d in "bcdef"}}
    found = find_passages(Shelf(scores), [], [InScope(d, d) for d in scores])
    assert {d.doc_id for d, _ in found} == set("abcdef") and ids(found)[:4] == ["a0", "a1", "a2", "a3"] and len(found) <= PASSAGES
    scores["g"] = [.05]
    many = {**scores, **{d: [.5, .4, .3] for d in "hij"}}
    assert "g" not in {d.doc_id for d, _ in find_passages(Shelf(many), [], [InScope(d, d) for d in many])}


def test_no_document_gives_more_than_four_and_all_together_stay_within_the_limit():
    shelf = Shelf({d: [.9 - i / 100 for i in range(9)] for d in "abcdefgh"}, size=1500)
    found = find_passages(shelf, [], [InScope(d, d, upto=7) for d in "abcdefgh"])
    assert sum(len(h.chunk.text) for _, h in found) <= MAX_CHARS and len(found) == 8
    assert {k for _, k, _ in shelf.asked} == {PER_DOCUMENT} and {upto for *_, upto in shelf.asked} == {7}
    small = find_passages(Shelf({"a": [.9] * 9, "b": [.1] * 9}, 10), [], [InScope("a", "a"), InScope("b", "b")])
    assert sum(d.doc_id == "a" for d, _ in small) == PER_DOCUMENT


# ----------------------------------------------------------------------------- the answer
@pytest.mark.parametrize("protocol", ["rest", "rpc"])
def test_an_answer_names_the_document_of_each_statement(desk, three, protocol):
    c = desk.client(protocol)
    r = c.ask_library("What do whales breathe, and why does bread rise?")
    assert "Whales breathe air" in desk.prompt() and 'FROM "Bread"' in desk.prompt()
    assert "[[" not in r.text and r.explanation.follow_up_questions == ["And then?"]
    assert {(x.title, x.doc_id) for x in r.citations} == set(three.items())
    for x in r.citations:
        assert x.passage == FACTS[x.title] and x.sentence and FACTS[x.title].startswith(r.text[:x.at].rsplit(". ", 1)[-1])
    assert {(x.title, x.state) for x in r.coverage} == {(t, "used") for t in three}
    stored = c.get_library_session(r.session_id)
    assert [m.role for m in stored.messages] == ["user", "assistant"] and stored.session.doc_id == "library"
    assert stored.messages[1].meta["citations"][0]["doc_id"] in three.values() and len(stored.messages[1].meta["coverage"]) == 3


def test_the_answer_arrives_in_pieces(desk, three):
    events = list(desk.rest.ask_library_stream("What do whales breathe?"))
    kinds = [e.type for e in events]
    assert kinds[0] == "session" and kinds[-1] == "done" and kinds.count("delta") > 1
    assert "Looking through your documents" in [e.data.get("text") for e in events if e.type == "status"]
    assert "".join(e.text for e in events if e.type == "delta").strip() == events[-1].data["text"]
    assert [e.type for e in desk.client("rpc").ask_library_stream("What do whales breathe?")] == ["session", "delta", "done"]


@pytest.mark.asyncio
@pytest.mark.parametrize("protocol", ["rest", "rpc"])
async def test_the_async_client_does_the_same(desk, three, protocol):
    http = httpx.AsyncClient(transport=httpx.ASGITransport(app=desk.app), base_url=BASE)
    async with sdk.AsyncDocExplainerClient(BASE, protocol=protocol, http_client=http) as c:
        events = [e async for e in c.ask_library_stream("What do whales breathe?", doc_ids=[three["Whales"]])]
        sid = events[-1].data["session_id"]
        assert [x["title"] for x in events[-1].data["coverage"]] == ["Whales"]
        assert [s.id for s in await c.list_library_sessions()] == [sid]
        note = await c.add_library_note(sid, "air!")
        await c.edit_library_note(sid, note.id, "air")
        assert [n.text for n in (await c.get_library_session(sid)).notes] == ["air"]
        await c.delete_library_session(sid)
        assert await c.list_library_sessions() == []


def test_a_short_question_is_searched_with_the_one_before_it(desk, three):
    r = desk.rest.ask_library("Why does yeast make bread rise so well?", level="expert", background="I bake.")
    desk.rest.ask_library("Tell me more", session_id=r.session_id)
    before = desk.prompt()
    assert before.index('FROM "Bread"') < before.index('FROM "Whales"') and "READER: Why does yeast" in before
    system = desk.brain.calls[0][0]
    assert "READER LEVEL: expert" in system and "I bake." in system and "READER LEVEL: intermediate" in desk.brain.calls[1][0]


# ----------------------------------------------------------------------------- what belongs to a question
def test_a_collection_says_what_could_not_be_searched(desk, three):
    seen = desk.paper("Whales", doc_id=three["Whales"], authors="A. Hab", year=1851)
    closed = desk.paper("Deep sea squids")
    col = desk.rest.add_collection("Sea")
    desk.rest.update_collection(col.id, paper_ids=[seen.id, closed.id])
    r = desk.rest.ask_library("What do they breathe?", collection_id=col.id)
    assert {(x.title, x.state, x.paper_id) for x in r.coverage} == {("Whales", "used", seen.id), ("Deep sea squids", "not_opened", closed.id)}
    assert "Trains run" not in desk.prompt() and 'have not opened' not in r.text
    assert 'NOT AVAILABLE, the reader has not opened these yet: "Deep sea squids"' in desk.prompt() and "(A. Hab, 1851)" in desk.prompt()
    assert [s.id for s in desk.rest.list_library_sessions(col.id)] == [r.session_id] and desk.rest.list_library_sessions() == []
    with pytest.raises(sdk.InvalidRequestError):
        desk.rest.ask_library("?", collection_id=col.id, doc_ids=[three["Trains"]])


def test_without_anything_to_search_the_model_is_not_asked(desk):
    with pytest.raises(sdk.InvalidRequestError, match="no documents here yet") as e:
        desk.rest.ask_library("Hello?")
    assert e.value.code == "nothing_to_search"
    p = desk.paper("Deep sea squids")
    col = desk.rest.add_collection("Sea")
    desk.rest.update_collection(col.id, paper_ids=[p.id])
    with pytest.raises(sdk.InvalidRequestError, match="Open one of them first: Deep sea squids"):
        desk.rest.ask_library("Hello?", collection_id=col.id)
    assert desk.brain.calls == [] and desk.rest.list_library_sessions(col.id) == []


def test_only_what_was_read_stops_at_the_position_in_each_document(desk):
    long = desk.add("Long", "Early words about otters.\n\n## Two\n\nLate words about otters and badgers.")
    unread = desk.add("Unread", "Otters again.")
    with pytest.raises(sdk.InvalidRequestError, match="have not read in any"):
        desk.rest.ask_library("otters?", only_read=True)
    first = desk.rest.get_structure(long).sections[0].ordinal
    desk.rest.mark_progress(long, first)
    r = desk.rest.ask_library("otters and badgers?", only_read=True)
    assert "Early words" in desk.prompt() and "Late words" not in desk.prompt() and "Otters again" not in desk.prompt()
    assert 'FROM "Long" [SEARCHED ONLY IN PART: as far as the reader has read]' in desk.prompt()
    assert {x.doc_id: x.state for x in r.coverage} == {long: "used", unread: "not_read"}
    desk.rest.ask_library("otters and badgers?")
    assert "Late words" in desk.prompt() and "Otters again" in desk.prompt()


def test_pages_that_are_not_processed_are_reported(desk, three):
    rec = desk.service._registry.get(three["Whales"], "default")
    desk.service._registry.add(three["Whales"], {**rec, "pages": 9, "indexed_pages": 2})
    r = desk.rest.ask_library("whales", doc_ids=[three["Whales"]])
    assert [(x.searched_pages, x.pages) for x in r.coverage] == [(2, 9)]
    assert 'FROM "Whales" [SEARCHED ONLY IN PART: pages 1 to 2 of 9]' in desk.prompt() and "Do not say that the document" in desk.prompt()
    other = next(t for t in three if t != "Whales")
    desk.rest.ask_library("whales", doc_ids=[three["Whales"], three[other]])
    assert desk.prompt().count("pages 1 to") == 1
    desk.rest.ask_library("whales", doc_ids=[three[other]])
    assert "SEARCHED ONLY IN PART:" not in desk.prompt() and "Do not say that the document" not in desk.prompt()


def test_a_document_without_a_passage_also_says_which_part_was_searched():
    _, user = library_prompt(plan_adaptation([], "ask", .5), "Why?", ["FROM A"], ["B"], partly=[("B", "pages 1 to 2 of 9")], in_part=True)
    assert 'no passage was chosen from: "B"' in user and 'SEARCHED ONLY IN PART: "B" (pages 1 to 2 of 9)\n' in user


@pytest.mark.parametrize("protocol", ["rest", "rpc"])
def test_nothing_of_another_reader_can_be_reached(desk, three, protocol):
    bob = desk.client(protocol, user_id="bob")
    secret = desk.add("Secret", "Bob keeps bees.", desk.client("rest", user_id="bob"))
    mine = desk.client(protocol)
    with pytest.raises(sdk.NotFoundError):
        mine.ask_library("bees?", doc_ids=[three["Whales"], secret])
    assert desk.brain.calls == []
    r = mine.ask_library("Who keeps bees?")
    assert "Bob" not in desk.prompt() and "Secret" not in desk.prompt() and secret not in json.dumps(r.model_dump())
    col = mine.add_collection("Mine")
    for call in (lambda: bob.get_library_session(r.session_id), lambda: bob.delete_library_session(r.session_id),
                 lambda: bob.add_library_note(r.session_id, "x"), lambda: bob.ask_library("x", session_id=r.session_id),
                 lambda: bob.list_library_sessions(col.id), lambda: bob.ask_library("x", collection_id=col.id),
                 lambda: bob.export_library_session(r.session_id), lambda: bob.summarize_library_session(r.session_id)):
        with pytest.raises(sdk.NotFoundError):
            call()


# ----------------------------------------------------------------------------- conversations
@pytest.mark.parametrize("protocol", ["rest", "rpc"])
def test_a_conversation_is_kept_like_one_about_a_document(desk, three, protocol):
    c = desk.client(protocol)
    s = c.create_library_session("Animals")
    r = c.ask_library("What do whales breathe?", session_id=s.id)
    assert c.rename_library_session(s.id, "Whales").title == "Whales" and r.session_id == s.id
    note = c.add_library_note(s.id, "air!")
    c.edit_library_note(s.id, note.id, "air")
    assert "1 question(s)" in c.summarize_library_session(s.id).text
    text = c.export_library_session(s.id, "UTC").markdown
    assert text.startswith("# Whales\n\n*Asked about: my library*") and "*Sources: " in text and "Trains" in text and "air" in text
    c.delete_library_note(s.id, note.id)
    assert [n.kind for n in c.get_library_session(s.id).notes] == ["summary"]
    c.delete_library_session(s.id)
    with pytest.raises(sdk.NotFoundError):
        c.get_library_session(s.id)


def test_a_conversation_about_a_document_is_not_one_of_the_library(desk, three):
    s = desk.rest.create_session(three["Whales"])
    for call in (desk.rest.get_library_session, desk.rest.delete_library_session, desk.rest.export_library_session):
        with pytest.raises(sdk.NotFoundError):
            call(s.id)
    library = desk.rest.create_library_session()
    with pytest.raises(sdk.NotFoundError):
        desk.rest.get_session(three["Whales"], library.id)


def test_what_is_deleted_with_a_collection_and_what_stays_without_a_document(desk, three):
    p = desk.paper("Whales", doc_id=three["Whales"])
    col = desk.rest.add_collection("Sea")
    desk.rest.update_collection(col.id, paper_ids=[p.id])
    about = desk.rest.ask_library("What do whales breathe?", collection_id=col.id).session_id
    library = desk.rest.ask_library("What do whales breathe?").session_id
    assert ":" not in three["Whales"] and three["Whales"] != "library"          # an id is never taken for a scope
    desk.rest.delete_document(three["Whales"])
    old = desk.rest.get_library_session(library).messages[1].meta["citations"]
    assert FACTS["Whales"] in [x["passage"] for x in old]
    assert [m.role for m in desk.rest.get_library_session(about).messages] == ["user", "assistant"]
    desk.rest.delete_collection(col.id)
    with pytest.raises(sdk.NotFoundError):
        desk.rest.get_library_session(about)
    assert desk.system.chat_store.list_sessions("default", f"collection:{col.id}") == []
    assert desk.rest.get_library_session(library).messages


def test_the_search_finds_these_conversations_too(desk, three):
    col = desk.rest.add_collection("Sea")
    s = desk.rest.create_library_session(collection_id=col.id)
    desk.rest.add_library_note(s.id, "Remember the narwhal")
    lib = desk.rest.create_library_session()
    desk.rest.add_library_note(lib.id, "A narwhal has a tusk")

    def hits(**more):
        return {(h.title, h.doc_id, h.session_id) for g in desk.service.search.search("default", SearchBody(q="narwhal", kinds="notes", **more)).groups for h in g.hits}
    assert hits() == {("Sea", f"collection:{col.id}", s.id), ("My library", "library", lib.id)}
    assert hits(collection_id=col.id) == {("Sea", f"collection:{col.id}", s.id)} and hits(doc_id=three["Whales"]) == set()
    assert desk.service.search.search("bob", SearchBody(q="narwhal")).groups[2].hits == []


def test_its_cost_is_shown_as_questions_to_the_library(desk, three, monkeypatch):
    from doc_explainer.core.usage import current_charge
    seen = []
    write = Cites.stream_text

    def note(self, *a, **k):
        seen.append(current_charge())
        return write(self, *a, **k)
    monkeypatch.setattr(Cites, "stream_text", note)
    r = desk.rest.ask_library("What do whales breathe?")
    assert [(c.activity, c.doc_id, c.session_id) for c in seen] == [("library", "", r.session_id)]


def test_fifty_documents_are_searched_in_a_moment(tmp_path):
    from doc_explainer.core.indexing import ChromaVectorIndex
    index, rng = ChromaVectorIndex(tmp_path / "v"), random.Random(1)
    for d in range(50):
        chunks = [Chunk(f"{d}-{i}", "words " * 100, str(i), "paragraph", i, 1) for i in range(60)]
        index.add(f"doc{d}", chunks, [[rng.random() for _ in range(384)] for _ in chunks])
    documents, vector = [InScope(f"doc{d}", str(d)) for d in range(50)], [rng.random() for _ in range(384)]
    find_passages(index, vector, documents)
    start = time.perf_counter()
    assert len(find_passages(index, vector, documents)) == PASSAGES
    took = time.perf_counter() - start
    print(f"50 documents: {took * 1000:.0f} ms")
    assert took < 3                                                 # 300 ms is the aim; a busy computer is not a mistake
