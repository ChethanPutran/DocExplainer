"""Search everything in the app (docs/design/d17-search-everything.md, sections 4 to 6)."""
import hashlib
import json
from types import SimpleNamespace

import httpx
import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest

from doc_explainer_ui.config import UIConfig
from doc_explainer_ui.gui.managers.theme_manager import ThemeManager
from doc_explainer_ui.gui.utils.highlight_search import HighlightSearch, matcher, snippet
from doc_explainer_ui.gui.widgets.common.toolbar import MainToolbar
from doc_explainer_ui.gui.widgets.sidebar.chat_panel import ChatPanel
from doc_explainer_ui.gui.widgets.viewers.highlights import HighlightStore
from doc_explainer_ui.gui.windows.search_window import SearchWindow, describe
from test_window_manager_windows import setup


# ----------------------------------------------------------------------------- the words in highlights
@pytest.mark.parametrize("query,text,words", [
    ("schrod", "The Schrödinger equation", ["Schrödinger"]), ("SEA moon", "Moon and sea", ["Moon", "sea"]), ("sea x", "the sea", []),
    ('"pulls the"', "it pulls the sea", ["pulls the"]), ('"the pulls"', "it pulls the sea", []), ("pull ", "it pulls", []),
    ("self-att", "by self attention", ["self attention"]), ("p", "it pulls", []), ("weak", "ﬁne ﬁsh, weak", ["weak"])])
def test_highlights_are_matched_like_the_service_does(query, text, words):
    assert [text[a:b] for a, b in matcher(query)(text)] == words


@pytest.mark.parametrize("query", ['"', "***", "", " ", '""', "-"])
def test_words_without_a_letter_are_no_search(query):
    assert matcher(query) is None


def test_the_piece_of_a_long_highlight_has_the_word_in_it():
    text = "before " * 60 + "needle " + "after " * 60
    piece, marks = snippet(text, matcher("needle")(text))
    assert [piece[a:b] for a, b in marks] == ["needle"] and len(piece) < 210 and piece.startswith("...") and piece.endswith("...")


def highlight(folder, content, *items):
    folder.mkdir(exist_ok=True)
    (folder / (hashlib.sha256(content).hexdigest()[:32] + ".json")).write_text(json.dumps(list(items)))


def test_highlights_and_notes_on_the_page_are_found_with_their_document(tmp_path):
    book, folder = tmp_path / "book.txt", tmp_path / "highlights"
    book.write_bytes(b"one")
    highlight(folder, b"one", {"id": "a", "page": 2, "text": "the walrus", "created_at": 5}, {"id": "b", "text": "", "note": "a Walrus!", "created_at": 9})
    highlight(folder, b"moved away", {"id": "c", "text": "walrus", "created_at": 7})
    (folder / "damaged.json").write_text("{")
    search = HighlightSearch(folder, tmp_path / "hashes.json")
    hits = search.search("walr", [str(book), str(tmp_path / "gone.txt")])
    assert [(h["item"]["id"], h["path"], h["page"]) for h in hits] == [("b", str(book), None), ("c", "", None), ("a", str(book), 3)]
    assert (folder / "damaged.json").exists()                               # searching changes nothing


def test_a_document_is_read_again_only_when_it_changed(tmp_path, monkeypatch):
    book, folder, kept = tmp_path / "book.txt", tmp_path / "highlights", tmp_path / "hashes.json"
    book.write_bytes(b"one")
    highlight(folder, b"one", {"id": "a", "text": "walrus"})
    HighlightSearch(folder, kept).search("walrus", [str(book)])
    read = []
    real = hashlib.file_digest
    monkeypatch.setattr(hashlib, "file_digest", lambda f, name: read.append(f.name) or real(f, name))
    search = HighlightSearch(folder, kept)
    assert search.search("walrus", [str(book)])[0]["path"] == str(book) and read == []
    assert search.search("nothing", [str(book)]) == []
    book.write_bytes(b"other")
    assert search.search("walrus", [str(book)])[0]["path"] == "" and read == [str(book)]


# ----------------------------------------------------------------------------- the box
def hit(n, kind="text", **more):
    return {"kind": kind, "doc_id": "d1", "title": "Book", "snippet": f"a walrus {n}", "marks": [[2, 8]], "page": 3, "section": "Sea", "at": None,
            "session_id": "", "ref": "", "passage": f"a walrus {n}", "locked": False, **more}


def group(kind, *hits, more=False):
    return {"kind": kind, "hits": list(hits), "more": more}


@pytest.fixture
def box(qapp):
    w = SearchWindow()
    w.asked, w.went = [], []
    w.searched.connect(lambda n, wanted: w.asked.append((n, wanted)))
    w.chosen.connect(w.went.append)
    w.show()
    w.activateWindow()
    assert QTest.qWaitForWindowActive(w)
    w.start(True)
    yield w
    w.close()


def type_(w, words, pump):
    before = len(w.asked)
    QTest.keyClicks(w.words, words)
    assert pump(lambda: len(w.asked) > before)
    return w.asked[-1][0]


def rows(w):
    return [w.list.itemWidget(w.list.item(i)).text() for i in range(w.list.count())]


def test_it_searches_once_when_the_reader_stops_typing(box, pump):
    n = type_(box, "walrus", pump)
    assert len(box.asked) == 1 and box.asked[0][1] == {"q": "walrus", "group": "", "collection_id": None, "only_this": False, "limit": 5}
    box.words.setText("  -")
    assert pump(lambda: "Type a word" in box.message.text()) and len(box.asked) == 1
    box.add_results(n, [group("text", hit(1))])                                 # too late
    assert rows(box) == []


def test_an_old_answer_does_not_replace_a_new_one(box, pump):
    old = type_(box, "wal", pump)
    new = type_(box, "rus", pump)
    box.add_results(new, [group("text", hit("new"))])
    box.add_results(old, [group("text", hit("old"))])
    box.set_problem(old, ["text"], "down")
    assert "<b>walrus</b> new" in rows(box)[1] and "down" not in box.message.text()


def test_the_keys_choose_a_hit_and_skip_headings_and_locked_pages(box, pump):
    n = type_(box, "walrus", pump)
    box.add_results(n, [group("titles", hit(0, "title")), group("text", hit(1), {**hit(2), "locked": True, "snippet": ""}, hit(3), more=True)])
    assert [r for r in rows(box) if "not unlocked" in r] and rows(box)[0] == "<b>Documents</b>"
    QTest.keyClick(box.words, Qt.Key.Key_Return)
    for _ in range(2):
        QTest.keyClick(box.words, Qt.Key.Key_Down)
    QTest.keyClick(box.words, Qt.Key.Key_Return)
    assert [h["snippet"] for h in box.went] == ["a walrus 0", "a walrus 3"]
    QTest.keyClick(box.words, Qt.Key.Key_Down)
    QTest.keyClick(box.words, Qt.Key.Key_Return)                                # "Show all in the text"
    assert box.asked[-1][1]["group"] == "text" and box.asked[-1][1]["limit"] == 50
    QTest.keyClick(box, Qt.Key.Key_Escape)
    assert not box.isVisible()


def test_highlights_that_arrive_later_leave_the_choice_where_it_was(box, pump):
    n = type_(box, "walrus", pump)
    box.add_results(n, [group("conversations", hit(1, "question"), hit(2, "answer"))])
    assert "Nothing found" not in box.message.text()
    QTest.keyClick(box.words, Qt.Key.Key_Down)
    box.add_results(n, [group("highlights", hit(3, "highlight"))])
    assert box.current()["snippet"] == "a walrus 2" and rows(box)[0] == "<b>Highlights</b>"


@pytest.mark.parametrize("theme", ["light", "dark"])
def test_every_row_has_room_for_its_text(box, qapp, pump, theme):
    ThemeManager(qapp).set_theme(theme)
    n = type_(box, "walrus", pump)
    box.add_results(n, [group("text", hit("long " * 60), hit(2))])
    for width in (680, 420):
        box.resize(width, 500)
        QTest.qWait(30)
        for i in range(box.list.count()):
            label = box.list.itemWidget(box.list.item(i))
            assert label.height() >= label.heightForWidth(label.width()), (width, i)


def test_it_says_when_nothing_is_found_and_when_something_may_be_missing(box, pump):
    n = type_(box, "walrus", pump)
    box.add_results(n, [group(k) for k in ("titles", "text", "notes", "conversations")], complete=False)
    assert "Nothing found" not in box.message.text()                            # the highlights have not answered
    box.add_results(n, [group("highlights")])
    assert "Nothing found" in box.message.text() and "still being added" in box.message.text()


def test_text_of_a_document_is_never_read_as_markup():
    text = describe({**hit(1), "title": "<img src=x>", "snippet": "<b>walrus</b> & co", "marks": [[3, 9]]})
    assert "<img" not in text and "&lt;b&gt;<b>walrus</b>&lt;/b&gt; &amp; co" in text


# ----------------------------------------------------------------------------- with the service
def searching(tmp_path, monkeypatch, answer=None):
    wm, server = setup(tmp_path)
    monkeypatch.setattr(HighlightStore, "folder", tmp_path / "highlights")
    wm.config, wm.sent = UIConfig(), []

    def service(req):
        if req.url.path == "/v1/search":
            wm.sent.append(dict(req.url.params))
            return answer or httpx.Response(200, json={"groups": [group("text", hit(1))], "complete": True})
        if req.url.path == "/v1/research/collections":
            return httpx.Response(200, json={"collections": []})
        return server(req)
    from doc_explainer_sdk import DocExplainerClient
    wm.client = DocExplainerClient("http://t", http_client=httpx.Client(transport=httpx.MockTransport(service)))
    front = SimpleNamespace(current_path="", doc_id="")
    wm.main_window.tabs, wm.main_window._current_doc_id = SimpleNamespace(currentWidget=lambda: front), lambda: front.doc_id
    wm.front = front
    return wm


def look(wm, words, **more):
    wm.show_search()
    wm.search_window.words.setText(words)
    wm.search_window.search()


def test_the_service_is_told_which_documents_are_read_page_by_page(qapp, tmp_path, pump, monkeypatch):
    wm = searching(tmp_path, monkeypatch)
    for d, name, mode in (("d1", "a.pdf", "interactive"), ("d2", "b.pdf", "all"), ("d3", "c.txt", "interactive")):
        wm.recents.link(d, str(tmp_path / name))
        wm.recents.set_mode(str(tmp_path / name), mode)
    look(wm, "walrus")
    assert pump(lambda: len(rows(wm.search_window)) == 2)
    assert wm.sent == [{"q": "walrus", "kinds": "titles,text,notes,conversations", "interactive": "d1", "limit": "5"}]
    wm.search_window.close()


def test_highlights_are_found_without_the_service_and_never_sent_to_it(qapp, tmp_path, pump, monkeypatch):
    wm = searching(tmp_path, monkeypatch, httpx.Response(503, json={"error": {"code": "not_ready", "message": "The service is starting."}}))
    book, other = tmp_path / "book.txt", tmp_path / "other.txt"
    book.write_bytes(b"one")
    other.write_bytes(b"two")
    highlight(tmp_path / "highlights", b"one", {"id": "a", "text": "the walrus"})
    highlight(tmp_path / "highlights", b"two", {"id": "b", "text": "walrus two"})
    wm.recents.link("d1", str(book))
    wm.recents.link("d2", str(other))
    look(wm, "walrus")
    w = wm.search_window
    assert pump(lambda: len(rows(w)) == 3 and w.message.text())
    assert "starting" in w.message.text() and "book.txt" in "".join(rows(w))
    wm.front.current_path = str(book)                                           # the document in front, which the service does not have
    w.start(True)
    w.only_this.setChecked(True)
    assert pump(lambda: len(rows(w)) == 2) and "book.txt" in rows(w)[1] and "does not have this document" in w.message.text()
    went = []
    wm.main_window.show_highlight = lambda path, item: went.append((path, item["id"]))
    w.list.itemClicked.emit(w.list.item(1))
    assert went == [(str(book), "a")]
    w.close()


def test_a_hit_leads_to_the_passage_the_conversation_or_the_document(qapp, tmp_path, monkeypatch):
    wm = searching(tmp_path, monkeypatch)
    did = []
    is_open = {"d1"}
    book = tmp_path / "two.txt"
    book.write_text("x")
    wm.recents.link("d2", str(book))
    m = wm.main_window
    m.focus_document = lambda d: d in is_open
    m.viewer_for = lambda d: d if d in is_open else None
    m.show_source = lambda d, path, where: did.append(("source", d, where["passage"]))
    m.open_document, m.show_chat = lambda path: did.append(("open", path)), lambda: did.append("chat")
    wm.select_session = lambda d, s: did.append(("session", d, s))
    wm.show_research = lambda: did.append("research")
    wm._open_hit(hit(1))
    wm._open_hit(hit(1, "title", doc_id="d2"))
    wm._open_hit(hit(1, "title", doc_id=""))
    assert did == [("source", "d1", "a walrus 1"), ("open", str(book)), "research"] and wm._going_to == ()
    del did[:]
    wm._open_hit(hit(1, "note", session_id="s1", ref="n1"))
    assert did == ["chat", ("session", "d1", "s1")] and wm._going_to == ("d1", "s1", "n1")
    wm._open_hit(hit(1, "answer", doc_id="d2", session_id="s2", ref="7"))
    assert did[2:] == ["chat", ("open", str(book))] and wm._going_to == ("d2", "s2", "7")


def test_the_conversation_opens_at_the_message_or_the_note(qapp, pump):
    p = ChatPanel()
    p.resize(320, 500)
    p.show()
    said = [{"id": i, "role": "user" if i % 2 else "assistant", "text": f"message {i} " * 30, "created_at": 1.0} for i in range(1, 15)]
    p.show_history(said, [{"id": "n1", "kind": "note", "text": "mine"}])
    p.show_item("6")
    target = p.messages()[5]
    assert target.property("found") and pump(lambda: abs(p.scroll.verticalScrollBar().value() - target.y()) < 5 and target.y() > 0)
    p.show_item("n1")
    assert p.notes_button.isChecked() and p.note_cards()[0].property("found")
    p.show_item("5")
    assert not p.notes_button.isChecked()
    p.close()


def test_ctrl_k_is_the_shortcut(qapp):
    assert MainToolbar().search_action.shortcut().toString() == "Ctrl+K"
