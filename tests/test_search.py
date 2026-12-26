"""Search everything (docs/design/d17-search-everything.md): the index, how it follows what it is a copy of, and what a reader gets to see."""
import random
import time
from pathlib import Path

import pytest

from doc_explainer.api import ApiSettings
from doc_explainer.api.errors import ServiceError
from doc_explainer.api.schemas import PaperBody, SearchBody
from doc_explainer.api.service import DocumentApiService
from doc_explainer.core.search import DamagedIndex, Entry, SqliteSearchStore, match_expression
from doc_explainer.orchestrator import System, SystemConfig

from fakes import BOOK, Brain, HashingEmbedder


# ----------------------------------------------------------------------------- the index
@pytest.fixture
def index(tmp_path):
    return SqliteSearchStore(tmp_path / "search.db")


def text(doc, ref, words, **more):
    return Entry(doc, "text", f"{doc}/{ref}", words, **more)


def found(index, query, docs=("a", "b"), kinds=("text",), limit=10, user="me"):
    return [h.entry.ref for h in index.search(user, docs, query, kinds, limit)[0]]


@pytest.mark.parametrize("query", ['"', "*", "(((", "NEAR(", "a AND", "OR", "text:x", "-x", 'x" OR "y', "^", "{a b}", "\x00", "a:*", "''", "\\"])
def test_nothing_the_reader_types_is_taken_for_an_operator(index, query):
    index.put_document("a", "1", [text("a", 1, "plain words")])
    assert found(index, query) == []


def test_every_word_has_to_be_there_and_the_last_may_be_unfinished(index):
    index.put_document("a", "1", [text("a", 1, "The Schrödinger equation describes waves"), text("a", 2, "An equation of motion")])
    assert found(index, "schrod") == ["a/1"] and found(index, "equation schrödinger") == ["a/1"]
    assert found(index, "EQUAT") and not found(index, "equat ") and not found(index, "equat waves")
    assert found(index, '"equation of"') == ["a/2"] and not found(index, '"of equation"')
    assert match_expression("x") == '"x"'                       # one letter: only that word


def test_a_snippet_says_where_the_words_are(index):
    index.put_document("a", "1", [text("a", 1, "before " * 40 + "the hidden\nneedle lies here " + "after " * 40)])
    [hit] = index.search("me", ["a"], "needle", ["text"], 5)[0]
    assert [hit.snippet[s:e] for s, e in hit.marks] == ["needle"] and "\n" not in hit.snippet and len(hit.snippet) < 250


def test_one_document_does_not_fill_the_list_before_the_others_had_a_turn(index):
    index.put_document("a", "1", [text("a", i, "whale") for i in range(9)])
    index.put_document("b", "1", [text("b", 1, "a whale among many other words in one longer line of text")])
    hits = found(index, "whale", limit=5)
    assert hits[3] == "b/1" and len(hits) == 5 and index.search("me", ["a", "b"], "whale", ["text"], 5)[1]
    assert not index.search("me", ["a", "b"], "whale", ["text"], 10)[1]


def test_deleted_text_is_gone_from_the_file_too(index):
    index.put_document("a", "1", [text("a", i, f"Xylophonist number {i}") for i in range(50)])
    assert b"ylophonist" in index.path.read_bytes()
    index.delete_text("a")
    assert b"ylophonist" not in index.path.read_bytes() and index.stamps() == {}


def test_a_damaged_index_is_replaced_and_a_locked_one_is_not(tmp_path):
    path = tmp_path / "search.db"
    path.write_bytes(b"not a database at all" * 300)
    index = SqliteSearchStore(path)
    index.put_document("a", "1", [text("a", 1, "alive")])
    assert found(index, "alive") == ["a/1"]
    index._db.close()
    with pytest.raises(Exception) as e:
        index.stamps()
    assert not isinstance(e.value, DamagedIndex)


def test_two_hundred_documents_are_searched_in_a_moment(index):
    rnd = random.Random(1)
    words = ["".join(rnd.choices("abcdefghijklmnop", k=rnd.randint(3, 9))) for _ in range(3000)]
    weights = [1 / (i + 1) for i in range(len(words))]
    for d in range(200):
        index.put_document(f"d{d}", "1", [text(f"d{d}", i, " ".join(rnd.choices(words, weights, k=40))) for i in range(50)])
    docs = [f"d{d}" for d in range(200)]

    def best(query):
        times = []
        for _ in range(5):
            start = time.perf_counter()
            assert found(index, query, docs, limit=5)
            times.append(time.perf_counter() - start)
        return min(times)
    assert best(words[20]) < 0.1 and best(f"{words[3]} {words[40]}") < 0.1


# ----------------------------------------------------------------------------- the whole service
def build(tmp_path):
    system = System(SystemConfig(data_dir=tmp_path / "system"), llm=Brain(), embedder=HashingEmbedder())
    return DocumentApiService(system, ApiSettings(data_dir=tmp_path / "api"))


@pytest.fixture
def service(tmp_path):
    s = build(tmp_path)
    yield s
    s.close()


def add(s, words, user="me", name="book.md"):
    job = s.register_document(user, name, words.encode(), build_graph=False)
    until(lambda: s.get_job(user, job.job_id).state in ("succeeded", "failed"))
    done = s.get_job(user, job.job_id)
    assert done.state == "succeeded", done
    return done.document.doc_id


def until(cond, timeout=20):
    end = time.time() + timeout
    while not cond():
        assert time.time() < end, "it did not happen in time"
        time.sleep(0.01)


def look(s, q, user="me", **more):
    return {g.kind: g.hits for g in s.search.search(user, SearchBody(q=q, **more)).groups}


def test_a_text_a_note_and_a_conversation_are_found_and_lead_back(service):
    d = add(service, "# Tides\n\nThe moon pulls the zanzibar sea.\n")
    session = service.create_session("me", d).id
    note = service.add_note("me", d, session, "remember zanzibar")
    message = service._sys.chat_store.add_message(session, "user", "why zanzibar?", "ask", {}, 5.0)
    hits = look(service, "zanz")
    [t], [n], [q] = hits["text"], hits["notes"], hits["conversations"]
    assert (t.doc_id, t.section, t.title) == (d, "Tides", "Tides") and t.passage == "The moon pulls the zanzibar sea."
    assert (n.kind, n.ref, n.session_id) == ("note", note.id, session)
    assert (q.kind, q.ref, q.at) == ("question", str(message.id), 5.0)
    assert [h.kind for h in look(service, "tides")["titles"]] == ["title"]
    assert list(look(service, "zanz", kinds="notes,text")) == ["notes", "text"]


def test_what_is_changed_or_deleted_is_not_found_any_more(service):
    d = add(service, "# Tides\n\nThe moon pulls the sea.\n")
    one, two = (service.create_session("me", d).id for _ in range(2))
    a, b = service.add_note("me", d, one, "first apricot"), service.add_note("me", d, two, "second apricot")
    service.edit_note("me", d, one, a.id, "now a plum")
    assert [h.ref for h in look(service, "apricot")["notes"]] == [b.id] and look(service, "plum")["notes"]
    service.delete_note("me", d, one, a.id)
    service.delete_session("me", d, two)
    assert not look(service, "plum")["notes"] and not look(service, "apricot")["notes"]
    service.add_note("me", d, one, "third apricot")
    service.delete_document("me", d)
    index = service._sys.search.index
    assert index.refs() == set() and index.stamps() == {} and b"moon pulls" not in index.path.read_bytes()


def test_a_note_of_another_conversation_is_neither_deleted_nor_forgotten(service):
    d = add(service, "# Tides\n\nThe moon pulls the sea.\n")
    one, two = (service.create_session("me", d).id for _ in range(2))
    note = service.add_note("me", d, one, "an apricot")
    with pytest.raises(ServiceError):
        service.delete_note("me", d, two, note.id)
    assert look(service, "apricot")["notes"]


def test_nobody_finds_what_belongs_to_somebody_else(service):
    mine, theirs = add(service, "# Mine\n\nA walrus.\n"), add(service, "# Walrus\n\nA walrus too.\n", user="you")
    service.add_note("you", theirs, service.create_session("you", theirs).id, "walrus!")
    hits = look(service, "walrus")
    assert [h.doc_id for h in hits["text"]] == [mine] and not hits["notes"] and not hits["titles"]
    with pytest.raises(ServiceError) as e:
        look(service, "walrus", doc_id=theirs)
    assert e.value.code == "document_not_found"


def test_one_document_or_one_collection_and_papers_that_are_not_opened(service):
    a, b = add(service, "# One\n\nA walrus.\n"), add(service, "# Two\n\nAnother walrus.\n")
    paper = service.research.add_paper("me", PaperBody(doc_id=a))
    service.research.add_paper("me", PaperBody(title="Walrus habits", authors="Ada Tusk"))
    c = service._sys.research.add_collection("me", "Sea")
    service._sys.research.update_collection("me", c["id"], paper_ids=[paper.id])
    assert [h.doc_id for h in look(service, "walrus", doc_id=b)["text"]] == [b] and not look(service, "walrus", doc_id=b)["titles"]
    assert [h.doc_id for h in look(service, "walrus", collection_id=c["id"])["text"]] == [a]
    [t] = look(service, "tusk")["titles"]
    assert t.doc_id == "" and t.paper_id and t.snippet == "Walrus habits - Ada Tusk"
    with pytest.raises(ServiceError):
        look(service, "walrus", collection_id="nope")


def test_a_page_that_is_locked_gives_away_neither_text_nor_heading(service):
    d = add(service, "# Tides\n\nThe walrus did it.\n")
    record = dict(service._registry.get(d, "me"), indexed_pages=0, pages=1)
    service._registry.add(d, record)
    [open_], [shut] = look(service, "walrus")["text"], look(service, "walrus", interactive=d)["text"]
    assert open_.passage and not open_.locked
    assert shut.locked and shut.page == 1 and not any((shut.snippet, shut.passage, shut.section, shut.marks, shut.ref))


@pytest.mark.parametrize("more", [{"q": "   "}, {"q": "x", "kinds": "pictures"}])
def test_a_search_that_cannot_work_is_refused(service, more):
    with pytest.raises(ServiceError) as e:
        service.search.search("me", SearchBody(**more))
    assert e.value.code == "invalid_params"


# ----------------------------------------------------------------------------- the index follows, whatever happens
def test_what_was_there_before_the_index_is_added_and_what_is_gone_is_removed(tmp_path):
    s = build(tmp_path)
    d, gone = add(s, "# Tides\n\nThe walrus did it.\n"), add(s, "# Gone\n\nA griffin.\n")
    session = s.create_session("me", d).id
    s.add_note("me", d, session, "an apricot")
    lost = s.add_note("me", d, session, "a griffin")
    s.close()
    s._sys.search.index._db.close()
    (tmp_path / "system" / "search.db").unlink()

    s = build(tmp_path)                                                     # an index that is new
    until(lambda: not s._sys.search.busy)
    assert look(s, "walrus")["text"] and look(s, "apricot")["notes"] and look(s, "griffin")["text"]
    s.close()
    s._sys.chat_store.watcher = s._sys.content_store.watcher = None         # killed in the middle: the index was not told
    s._sys.chat_store.delete_note(session, lost.id)
    s._sys.content_store.delete(gone)
    again = build(tmp_path)
    until(lambda: not again._sys.search.busy)
    assert not look(again, "griffin")["text"] and not look(again, "griffin")["notes"] and look(again, "walrus")["text"]
    again.close()


def test_an_index_that_breaks_while_it_is_used_is_made_again(service, monkeypatch):
    d = add(service, "# Tides\n\nThe walrus did it.\n")
    index, real = service._sys.search.index, SqliteSearchStore.search

    def broken(self, *a):
        monkeypatch.setattr(SqliteSearchStore, "search", real)
        raise DamagedIndex("malformed")
    monkeypatch.setattr(SqliteSearchStore, "search", broken)
    assert look(service, "walrus")["text"] == []
    until(lambda: not service._sys.search.busy)
    assert [h.doc_id for h in look(service, "walrus")["text"]] == [d] and index is service._sys.search.index


def test_a_note_is_kept_when_the_index_cannot_take_it_and_a_deletion_waits_until_it_can(service, monkeypatch):
    d = add(service, "# Tides\n\nThe sea.\n")
    session = service.create_session("me", d).id
    first = service.add_note("me", d, session, "an apricot")
    index = service._sys.search.index

    def full(*a):
        raise OSError("disk full")
    monkeypatch.setattr(index, "put", full)
    monkeypatch.setattr(index, "delete", full)
    service.add_note("me", d, session, "a plum")
    with pytest.raises(Exception):
        service.delete_note("me", d, session, first.id)
    assert [n.text for n in service.get_session("me", d, session).notes] == ["an apricot", "a plum"]


def test_the_words_searched_for_are_in_no_log(service, caplog):
    add(service, BOOK)
    with caplog.at_level(0):
        look(service, "zebraquery")
    assert "zebraquery" not in caplog.text
