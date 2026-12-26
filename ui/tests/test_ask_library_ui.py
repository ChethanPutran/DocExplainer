"""One question to several documents, in the app (docs/design/d11-ask-across-documents.md, section 7)."""
import json
from types import SimpleNamespace

import httpx
import pytest
from PySide6.QtCore import Qt

from doc_explainer_sdk import DocExplainerClient
from doc_explainer_ui.config import UIConfig
from doc_explainer_ui.gui.managers import library_chat
from doc_explainer_ui.gui.widgets.sidebar.chat_panel import ChatPanel, coverage_text, source_name
from doc_explainer_ui.gui.windows.ask_window import AskWindow, CoverageDialog, DocumentsDialog, PassageDialog
from doc_explainer_ui.gui.windows.search_window import SearchWindow
from test_research_ui import paper, progress
from test_window_manager_windows import setup

TEXT = "Whales breathe air."
CITE = {"at": len(TEXT) - 1, "page": 4, "section": "Sea", "passage": "Whales breathe air and dive.", "sentence": "", "doc_id": "d1", "title": "Whales"}


def seen(state="used", doc="d1", pages=9, done=9, **more):
    return {"doc_id": doc, "paper_id": "", "title": "Whales", "state": state, "pages": pages, "searched_pages": done, **more}


COVER = [seen(), seen("not_opened", "", 0, 0, title="Squids", paper_id="p2")]
RESULT = {"text": TEXT, "explanation": {"explanation": TEXT, "follow_up_questions": ["And fish?"]}, "session_id": "s1", "message_id": 2,
          "citations": [CITE], "coverage": COVER}


class Service:
    """The library routes, with conversations that are kept."""

    def __init__(self):
        self.asked, self.requests, self.sessions, self.notes, self.problem = [], [], {}, [], None

    def session(self, sid, scope="library"):
        self.sessions[sid] = {"id": sid, "doc_id": scope, "title": f"About {sid}", "created_at": 1.0, "updated_at": 1.0}
        return self.sessions[sid]

    def __call__(self, req):
        path, body = req.url.path, json.loads(req.content) if req.content else {}
        self.requests.append((req.method, path))
        if path == "/v1/research/collections":
            return httpx.Response(200, json={"collections": [{"id": "c1", "name": "Sea", "paper_ids": [], "recommended_order": [], "progress": progress()}]})
        if path == "/v1/research/papers":
            return httpx.Response(200, json={"papers": [paper("p1", "Whales", doc_id="d1"), paper("p2", "Squids", arxiv_id="1706.03762")]})
        if path == "/v1/documents":
            return httpx.Response(200, json={"documents": [{"doc_id": d, "title": t, "filename": t, "size_bytes": 1, "uploaded_at": "2026-01-01T00:00:00"}
                                                           for d, t in (("d1", "Whales"), ("d2", "Trains"))]})
        if path == "/v1/library/chat/stream":
            self.asked.append(body)
            if self.problem:
                return self.problem
            scope = f"collection:{body['collection_id']}" if body.get("collection_id") else "library"
            sid = body.get("session_id") or "s1"
            events = [("session", self.session(sid, scope)), ("status", {"stage": "searching", "text": "Looking"}), ("delta", {"text": TEXT}),
                      ("done", {**RESULT, "session_id": sid})]
            return httpx.Response(200, headers={"content-type": "text/event-stream"},
                                  text="".join(f"event: {e}\ndata: {json.dumps(d)}\n\n" for e, d in events))
        if path == "/v1/library/sessions":
            scope = f"collection:{req.url.params['collection_id']}" if "collection_id" in req.url.params else "library"
            if req.method == "POST":
                return httpx.Response(201, json=self.session("new", "collection:" + body["collection_id"] if body.get("collection_id") else "library"))
            return httpx.Response(200, json={"sessions": [s for s in self.sessions.values() if s["doc_id"] == scope]})
        sid = path.split("/")[4]
        if path.endswith("/notes"):
            self.notes.append({"id": "n1", "kind": "note", "text": body["text"], "created_at": 1.0})
            return httpx.Response(201, json=self.notes[-1])
        if path.endswith("/export"):
            return httpx.Response(200, json={"filename": "a.md", "markdown": "# a"})
        if req.method == "DELETE":
            del self.sessions[sid]
            return httpx.Response(204)
        return httpx.Response(200, json={"session": self.sessions[sid], "notes": self.notes, "messages": [
            {"id": 1, "role": "user", "text": "Air?", "kind": "ask", "created_at": 1.0, "meta": {}},
            {"id": 2, "role": "assistant", "text": TEXT, "kind": "ask", "created_at": 1.0, "meta": {"citations": [CITE], "coverage": COVER}}]})


@pytest.fixture
def desk(qapp, tmp_path, monkeypatch):
    wm, _ = setup(tmp_path)
    wm.config, service = UIConfig(), Service()
    wm.client = DocExplainerClient("http://t", http_client=httpx.Client(transport=httpx.MockTransport(service)))
    wm.main_window.viewer_for = lambda d: None
    yield SimpleNamespace(wm=wm, service=service, monkeypatch=monkeypatch, tmp=tmp_path)
    if wm.library_chat is not None:
        wm.library_chat.window.close()


def start(desk, pump, *args, **more):
    desk.wm.show_library_chat(*args, **more)
    chat = desk.wm.library_chat
    assert pump(lambda: chat.window.scope_box.count() == 2)
    return chat


# ----------------------------------------------------------------------------- words
@pytest.mark.parametrize("coverage,text", [
    ([seen()], "Searched 1 document."), ([seen(), seen("searched")], "Searched all 2 documents."),
    ([seen(), seen("not_opened"), seen("not_opened"), seen("not_ready")], "Searched 1 of 4 documents. 2 are not opened yet. 1 is not processed yet."),
    ([seen(done=3), seen("not_read")], "Searched 1 of 2 documents. 1 is only partly processed. 1 you have not begun.")])
def test_one_line_says_what_was_searched(coverage, text):
    assert coverage_text(coverage) == text


def test_a_link_names_the_document_only_if_there_are_several():
    assert source_name({"page": 4}) == "p.&nbsp;4" and source_name({}) == "source"
    assert source_name({**CITE, "title": "A <b> & B"}) == "A &lt;b&gt; &amp; B, p.&nbsp;4"
    long = source_name({"title": "Pre-training of Deep Bidirectional Transformers", "page": None})
    assert long == "Pre-training of Deep..."


# ----------------------------------------------------------------------------- asking
def test_a_question_goes_to_the_library_and_the_answer_names_its_sources(desk, pump):
    desk.wm.config.explanation.background = "I dive."
    chat = start(desk, pump)
    chat.panel.input.setPlainText("Air?")
    chat.panel.send_button.click()
    assert chat.busy and not chat.window.scope_box.isEnabled()
    assert pump(lambda: not chat.busy and len(chat.panel.messages()) == 2)
    assert desk.service.asked == [{"text": "Air?", "background": "I dive."}]
    answer = chat.panel.messages()[1]
    assert "Whales, p." in answer.body.text() and answer.text == TEXT and chat.window.scope_box.isEnabled()
    opened, line = [], answer.findChild(type(answer.body), "coverage")
    chat.panel.coverage_clicked.connect(opened.append)
    desk.monkeypatch.setattr(CoverageDialog, "exec", lambda self: None)
    assert "Searched 1 of 2 documents" in line.text()
    line.linkActivated.emit("coverage")
    assert opened == [COVER]
    chat.ask("And then?")
    assert pump(lambda: len(desk.service.asked) == 2 and not chat.busy) and desk.service.asked[1]["session_id"] == "s1"


def test_a_collection_the_ticked_documents_and_the_switch_go_with_it(desk, pump):
    chat = start(desk, pump, "c1", name="Sea")
    desk.monkeypatch.setattr(DocumentsDialog, "exec", lambda self: (self.list.item(0).setCheckState(Qt.CheckState.Checked), 1)[1])
    chat.window.documents_button.click()
    assert pump(lambda: chat.window.doc_ids()) and chat.window.documents_button.text() == "1 document..."
    chat.window.only_read.setChecked(True)
    chat.panel.choose_level("expert")
    chat.ask("Air?")
    assert pump(lambda: not chat.busy)
    assert desk.service.asked == [{"text": "Air?", "collection_id": "c1", "doc_ids": ["d1"], "only_read": True, "level": "expert"}]
    chat.window.ask_about("")
    assert chat.window.doc_ids() == [] and chat.window.documents_button.text() == "All documents..."
    assert pump(lambda: not chat.panel.messages())                              # the library has no conversation yet


def test_a_problem_is_shown_where_the_answer_would_be(desk, pump):
    chat = start(desk, pump)
    desk.service.problem = httpx.Response(409, json={"error": {"code": "nothing_to_search", "message": "There are no documents here yet."}})
    chat.ask("Air?")
    assert pump(lambda: not chat.busy) and "no documents here yet" in chat.panel.messages()[1].text


def test_one_answer_at_a_time(desk, pump):
    chat, said = start(desk, pump), []
    desk.wm._chatting = True
    chat.ask("Air?")
    assert desk.service.asked == [] and chat.panel.input.toPlainText() == "Air?" and "main window" in chat.panel.status_label.text()
    desk.wm._chatting = False
    chat._stop = object()
    desk.wm._status = lambda text, *_: said.append(text)
    desk.wm._registered.add("d1")
    desk.wm._chat("d1", "ask", "x", lambda: 0)
    assert "Ask my library" in said[0]
    chat._stop = None


def test_stop_keeps_what_was_written_and_frees_the_window(desk, pump):
    chat = start(desk, pump)
    chat.ask("Air?")
    chat.panel.stop_requested.emit()
    assert not chat.busy and chat.window.scope_box.isEnabled() and "stopped" in chat.panel.messages()[1].text
    pump(lambda: False, 0.3)
    assert "stopped" in chat.panel.messages()[1].text                           # what was in flight does not come back


# ----------------------------------------------------------------------------- sources
def test_a_source_opens_its_document_or_shows_the_kept_passage(desk, pump):
    chat, did = start(desk, pump), []
    desk.wm.show_source = lambda d, c, w: did.append((d, c["page"]))
    desk.monkeypatch.setattr(PassageDialog, "exec", lambda self: did.append((self.text.text(), self.reason.text())))
    chat.show_passage(CITE)
    assert "Whales, page 4, Sea\n\nWhales breathe air and dive." == did[0][0] and "moved or deleted" in did[0][1]
    book = desk.tmp / "whales.txt"
    book.write_text("x")
    desk.wm.recents.link("d1", str(book))
    chat.show_passage(CITE)
    assert did[1] == ("d1", 4)


def test_a_paper_that_was_not_searched_can_be_opened(desk, pump):
    chat, did = start(desk, pump), []
    desk.wm.open_from_library, desk.wm.open_paper = did.append, lambda p: did.append((p["id"], p["arxiv_id"], p["doc_id"]))
    dialog = CoverageDialog(COVER)
    dialog.open_requested.connect(chat._open)
    assert not dialog.open_button.isEnabled()
    for row in (0, 1):
        dialog.list.setCurrentRow(row)
        dialog.open_button.click()
    assert pump(lambda: len(did) == 2) and did == ["d1", ("p2", "1706.03762", "")]
    assert "pages 1 to 3 of 9" in CoverageDialog([seen(done=3)]).list.item(0).text() and "(page 1 of 9)" in CoverageDialog([seen(done=1)]).list.item(0).text()


def test_all_pages_become_searchable_without_a_request_to_the_model(desk, pump):
    chat, asked = start(desk, pump), []
    names = {"d1": ("Whales", "none"), "d2": ("Trains", "ready"), "d3": ("Broken", "none"), "d4": ("Whole", "none")}

    def document(d, done=2):
        return {"doc_id": d, "title": names[d][0], "filename": "f", "size_bytes": 1, "uploaded_at": "", "knowledge": names[d][1], "pages": 9, "indexed_pages": done}

    def serve(req):
        if req.method == "GET":
            return httpx.Response(200, json={"documents": [document(d) for d in names]})
        d = req.url.path.split("/")[3]
        asked.append((d, json.loads(req.content)))
        if d == "d3":
            return httpx.Response(500, json={"error": {"code": "processing_failed", "message": "The file is gone."}})
        return httpx.Response(202, json={"job_id": "j", "state": "succeeded", "filename": "f", "created_at": "", "document": document(d, 9)})
    chat.client = DocExplainerClient("http://t", http_client=httpx.Client(transport=httpx.MockTransport(serve)))
    dialog = CoverageDialog([seen(done=2), seen(doc="d2", done=2), seen("searched", "d3", done=2), seen(doc="d4"), seen("not_opened", "", 0, 0)])
    dialog.all_pages_requested.connect(chat.process_all)
    dialog.all_button.click()
    assert pump(lambda: "Ask again" in chat.panel.status_label.text())
    assert asked == [("d1", {"up_to_page": 9}), ("d3", {"up_to_page": 9})]                     # d2 has a knowledge graph: that would cost requests
    text = chat.panel.status_label.text()
    assert "All pages of 1 document can" in text and "Broken: The file is gone." in text and "cost model requests: Trains" in text
    assert desk.wm._pages["d1"] == (9, 9)
    assert CoverageDialog([seen(), seen("not_read", done=2)]).all_button.isHidden()


# ----------------------------------------------------------------------------- conversations
def test_notes_new_conversations_and_export(desk, pump):
    chat = start(desk, pump)
    chat.panel.note_add_requested.emit("air")                                   # the first thing: a conversation is made for it
    assert pump(lambda: chat.panel.notes_button.text() == "Notes (1)") and chat._sessions[""] == "new"
    saved = []
    desk.wm.save_export = lambda export, parent: saved.append(export.filename)
    chat.window.export_button.click()
    assert pump(lambda: saved == ["a.md"])
    chat.panel.delete_session_requested.emit("new")
    assert pump(lambda: desk.service.sessions == {} and not chat._sessions[""])


def test_a_found_message_opens_its_conversation(desk, pump):
    desk.service.session("s7", "collection:c1")
    hit = {"kind": "answer", "doc_id": "collection:c1", "title": "Sea", "session_id": "s7", "ref": "2"}
    desk.wm._open_hit(hit)
    chat = desk.wm.library_chat
    assert chat.window.collection_id() == "c1"
    assert pump(lambda: len(chat.panel.messages()) == 2 and chat.panel.messages()[1].property("found"))


def test_a_deleted_collection_is_not_asked_any_more(qapp):
    w, changed = AskWindow(), []
    w.set_collections([{"id": "c1", "name": "Sea"}])
    w.ask_about("c1")
    w.scope_changed.connect(lambda: changed.append(w.collection_id()))
    w.set_collections([{"id": "c1", "name": "The sea"}])
    assert w.scope_box.currentText() == "The sea" and changed == []
    w.set_collections([])
    assert changed == [""]


# ----------------------------------------------------------------------------- ways in
def test_nothing_found_offers_to_ask(qapp):
    w, asked = SearchWindow(), []
    w.show()
    w.ask_requested.connect(lambda *a: asked.append(a))
    w.words.setText("why whales sing")
    w.search()
    assert not w.ask_button.isVisible()
    w.add_results(w._number, [{"kind": k, "hits": [], "more": False} for k in list(w._groups)])
    assert w.ask_button.isVisible()
    w.ask_button.click()
    assert asked == [("why whales sing", "")]
    w.words.setText("")
    w.search()
    assert not w.ask_button.isVisible()
    w.close()


def test_words_from_the_search_wait_in_the_box(desk, pump):
    chat = start(desk, pump, "", words="why whales sing")
    assert chat.panel.input.toPlainText() == "why whales sing" and desk.service.asked == []


def test_what_belongs_to_one_document_is_not_offered(qapp):
    several, one = ChatPanel(several=True), ChatPanel()
    assert several.context_combo.isHidden() and not one.context_combo.isHidden()


def test_a_slow_first_loading_does_not_undo_what_the_reader_does(desk, pump):
    import threading
    gate, real = threading.Event(), desk.wm.client.list_library_sessions
    first = []

    def slow(scope=None):
        found = real(scope)
        if not first:
            first.append(1)
            gate.wait(5)
        return found
    desk.wm.client.list_library_sessions = slow
    chat = start(desk, pump)
    assert pump(lambda: first)
    chat.panel.note_add_requested.emit("air")
    assert pump(lambda: chat._sessions.get("") == "new")
    chat.ask("Air?")
    chat.stop()
    gate.set()
    pump(lambda: False, 0.4)
    assert chat._sessions[""] == "new" and "stopped" in chat.panel.messages()[-1].text
