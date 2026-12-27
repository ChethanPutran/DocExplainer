"""The Research window: what it shows, what it asks for, and the window manager behind it against a small fake service."""
import json
from types import SimpleNamespace

import httpx
import pytest
from PySide6.QtCore import QMimeData, QPointF, Qt
from PySide6.QtGui import QDropEvent
from PySide6.QtGui import QKeySequence
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QLineEdit

from doc_explainer_ui.gui.utils.reading_clock import ReadingClock
from doc_explainer_ui.gui.utils.url_download import DownloadError
from doc_explainer_ui.gui.utils.paper_suggestions import FOLLOW_UPS, PREREQUISITES
from doc_explainer_ui.gui.widgets.common.rows import BELOW
from doc_explainer_ui.gui.windows.research_window import (MAP, CollectionDialog, GroupsDialog, PaperDialog, PickDialog, ResearchWindow, SuggestionsDialog, duration,
                                                          time_of)
from test_service_actions import make_wm


def paper(i, title, status="not_started", readiness="ready", **more):
    return {"id": i, "title": title, "authors": "", "year": 0, "arxiv_id": "", "doi": "", "url": "", "doc_id": "", "status": status, "depth": "normal",
            "priority": "normal", "deadline": "", "queue_position": 0, "readiness": readiness, "blocked_by": [], "unlocks": 0,
            "estimated_minutes": 90.0, "estimate_is_rough": False, "spent_minutes": 0.0, "collections": [], **more}


def progress(**more):
    return {"total": 3, "completed": 1, "in_progress": 0, "remaining": 2, "blocked": 1, "skipped": 0, "percent": 33.3, "spent_minutes": 60.0,
            "remaining_minutes": 180.0, "weekly_minutes": [0, 0, 0, 0, 0, 10, 20, 30], "projected_date": "2027-01-05", **more}


A = paper("a", "Attention", "read", "completed", spent_minutes=60.0)
B = paper("b", "Mamba", "queued", "ready", queue_position=1, estimate_is_rough=True)
C = paper("c", "Hybrid models", "queued", "blocked", blocked_by=["b"], queue_position=2, spent_minutes=30.0)
DEPENDENCY = {"paper_id": "c", "prerequisite_id": "b", "state": "accepted"}


def shown(papers=(A, B, C), queue=((C, 2, ["b"]), (B, 1, [])), collections=()):
    window = ResearchWindow()
    window.set_data(list(papers), [DEPENDENCY], [{"paper": p, "recommended_rank": r, "read_first": f} for p, r, f in queue], list(collections), progress())
    return window


def texts(table, column):
    column = table.columns.index(column) if isinstance(column, str) else column
    return [table.item(r, column).text() for r in range(table.rowCount())]


def heard(signal):
    got = []
    signal.connect(lambda *a: got.append(a))
    return got


# ---------------------------------------------------------------------------------------------- the view
def test_the_queue_shows_the_order_the_state_and_the_time(qapp):
    window = shown()
    assert texts(window.queue_table, "Paper") == ["Hybrid models", "Mamba"]
    assert texts(window.queue_table, "State") == ["Further down: Mamba", "Ready"]
    assert texts(window.queue_table, "Time left") == ["1 h", "about 1 h 30 min"]
    assert "2 papers, 2 h 30 min" in window.queue_summary.text() and "1 stands before" in window.queue_summary.text()
    assert texts(window.papers_table, "State") == ["Read", "Ready", "Read first: Mamba"] and time_of(A) == "took 1 h" and duration(59.6) == "1 h"


def test_the_order_changes_with_buttons_and_the_recommended_order(qapp):
    window = shown()
    asked = heard(window.reorder_requested)
    window.queue_table.selectRow(0)
    window.down.click()
    window.queue_table.selectRow(1)
    window.up.click()
    window.recommended.click()
    assert asked == [(["b", "c"],)] * 3
    in_order = shown(queue=((B, 1, []), (C, 2, [])))
    assert not in_order.recommended.isEnabled()


def test_a_dragged_row_asks_for_the_new_order_and_stays_until_the_service_answers(qapp):
    window = shown(queue=((A, 1, []), (B, 2, []), (C, 3, [])))
    table = window.queue_table
    window.show()
    asked = heard(window.reorder_requested)

    def drop(source, y):
        table.selectRow(source)
        table.dropEvent(QDropEvent(QPointF(5, y), Qt.DropAction.MoveAction, QMimeData(), Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier))

    def edge(row, share):
        return table.rowViewportPosition(row) + share * table.rowHeight(row)

    drop(0, edge(2, 0.9))
    drop(2, edge(0, 0.1))
    drop(0, table.viewport().height() - 1)
    drop(1, edge(1, 0.2))                               # dropped on itself
    assert asked == [(["b", "c", "a"],), (["c", "a", "b"],), (["b", "c", "a"],)]
    assert texts(table, "Paper") == ["Attention", "Mamba", "Hybrid models"]


def test_each_list_shows_what_is_asked_of_it(qapp):
    placed = paper("d", "Jamba", "in_progress", authors="A One, B Two, C Three, D Four", year=2024, areas=["s"], placed=True, queue_position=1)
    window = ResearchWindow()
    window.set_data([placed, A], [], [{"paper": placed, "recommended_rank": 1, "read_first": []}], [], progress(), (), [{"id": "s", "name": "Sequence models"}])
    assert [texts(window.papers_table, c) for c in ("Authors", "Area", "Queue")] == [["A One and others", ""], ["Sequence models", "Not placed yet"], ["In queue", ""]]
    assert window.queue_table.item(0, 0).data(BELOW) == "A One and others, 2024" and window.papers_count.text() == "2 papers"
    window.search.setText("jam")
    assert window.papers_count.text() == "1 of 2 papers" and window.papers_bar.name.text() == "Jamba"


def test_everything_that_can_be_done_with_a_paper_is_behind_one_button(qapp):
    window = shown()
    more = next(m for m, selected in window._mores if selected() is not None)
    asked = heard(window.suggestions_requested)
    for _ in range(2):                                          # opened twice: the actions of the first time are still good
        more.menu().aboutToShow.emit()
    said = [a.text() for a in more.menu().actions() if a.text()]
    assert len(said) == len(set(said)) and {"Suggest prerequisite papers", "Suggest follow-up papers", "Set status", "Take out of the queue"} <= set(said)
    window.suggest_before.trigger()
    assert asked == [(C, PREREQUISITES)]


def test_papers_are_searched_and_filtered(qapp):
    window = shown()
    window.search.setText("MAM")
    assert texts(window.papers_table, "Paper") == ["Mamba"]
    window.search.clear()
    window.show_only.setCurrentIndex(window.show_only.findData("blocked"))
    assert texts(window.papers_table, "Paper") == ["Hybrid models"]


def test_a_finished_paper_offers_what_it_unlocked(qapp):
    window = shown()
    queued, opened = heard(window.enqueue_requested), heard(window.open_requested)
    assert window.finished_bar.isHidden()
    window.show_finished("Mamba", [paper("c", "Hybrid models"), paper("d", "Jamba", queue_position=4)])
    assert "Hybrid models, Jamba" in window.finished_text.text()
    window.finished_queue.click()
    assert queued == [(["c"],)] and window.finished_bar.isHidden()
    window.finished_open.click()
    assert opened[0][0]["id"] == "c"
    window.show_finished("Mamba", [])
    assert window.finished_queue.isHidden() and window.finished_open.isHidden()


def test_a_collection_lists_its_papers_in_order_and_queues_the_unfinished(qapp):
    d = paper("d", "Jamba")
    c = {"id": "k", "name": "Sequence models", "objective": "Know why.", "target_date": "2027-03-01", "paper_ids": ["d", "a", "b"],
         "recommended_order": ["a", "b", "d"], "read_first": {}, "progress": progress()}
    window = shown((A, B, C, d), collections=[c])
    assert texts(window.collection_table, "Paper") == ["Jamba", "Attention", "Mamba"]
    assert "Know why." in window.collection_text.text() and "01 Mar 2027" in window.collection_text.text()
    queued, changed = heard(window.enqueue_requested), heard(window.collection_papers_changed)
    window.queue_all.click()
    window.collection_table.move(0, 3)
    assert queued == [(["d"],)] and changed == [("k", ["a", "b", "d"])]             # finished and queued ones are left out


def collection(i, name, ids, recommended=None, read_first=None):
    return {"id": i, "name": name, "objective": "", "target_date": "", "paper_ids": ids, "recommended_order": recommended or ids,
            "read_first": read_first or {}, "progress": progress()}


def test_a_collection_warns_and_can_be_put_in_the_recommended_order(qapp):
    window = shown(collections=[collection("k", "SSM", ["c", "a", "b"], ["a", "b", "c"], {"c": ["b"]}), collection("m", "Other", ["a"])])
    assert texts(window.collection_table, "State")[0] == "Further down: Mamba" and "1 stands before" in window.collection_text.text()
    changed = heard(window.collection_papers_changed)
    window.collection_order.click()
    assert changed == [("k", ["a", "b", "c"])]
    window.collection_list.setCurrentRow(1)
    assert not window.collection_order.isEnabled()


def test_the_queue_of_one_collection_leaves_the_other_papers_where_they_are(qapp):
    d, e = paper("d", "Vision", queue_position=2), paper("e", "Speech", queue_position=4)
    queue = ((C, 2, ["b"]), (d, 3, []), (B, 1, []), (e, 4, []))
    topics = [collection("k", "SSM", ["b", "c"]), collection("v", "Senses", ["d", "e"]), collection("n", "New", ["a"])]
    window = shown((A, B, C, d, e), queue, topics)
    asked = heard(window.reorder_requested)
    window.topic.setCurrentIndex(window.topic.findData("k"))
    assert texts(window.queue_table, "Paper") == ["Hybrid models", "Mamba"] and window.queue_summary.text().startswith("2 papers")
    window.recommended.click()
    window.queue_table.move(1, 0)
    assert asked == [(["b", "d", "c", "e"],)] * 2
    window.set_data([A, B, C, d, e], [], [{"paper": p, "recommended_rank": r, "read_first": f} for p, r, f in queue], topics, progress())
    assert window.topic.currentData() == "k" and window.queue_table.rowCount() == 2             # the choice survives a change
    window.topic.setCurrentIndex(window.topic.findData("v"))
    assert not window.recommended.isEnabled()
    window.topic.setCurrentIndex(window.topic.findData("n"))
    assert "No paper of New" in window.queue_summary.text() and not window.up.isEnabled()
    window.set_data([A, B, C, d, e], [], [], [], progress())
    assert window.topic.currentData() == ""                                                     # its collection was deleted


def test_progress_is_what_the_service_says(qapp):
    window = shown()
    assert window.headline.text() == "1 of 3 papers finished" and window.progress_bar.read == (1, 3)
    assert "05 Jan 2027" in window.projection.text() and "about 3 h left" in window.progress_text.text()
    window.chart.resize(600, 200)
    bars = [window.chart.bar(i).height() for i in range(8)]
    assert bars[0] == 0 and round(bars[5] / bars[7], 2) == 0.33 and window.chart.label(7) == "This week"
    assert not window.chart.grab().isNull()


def test_the_paper_form_checks_and_returns_what_changed(qapp):
    form = PaperDialog([A, B, C], {**C, "arxiv_id": "2403.19887"}, needs=["b"])
    assert form.fields()["title"] == "Hybrid models" and form.needs() == ([], [])
    for i in range(form.picker.list.count()):
        item = form.picker.list.item(i)
        item.setCheckState(Qt.CheckState.Checked if item.text() == "Attention" else Qt.CheckState.Unchecked)
    assert form.needs() == (["a"], ["b"])
    form.arxiv.setText("https://arxiv.org/abs/1706.03762v5")
    assert form.fields()["arxiv_id"] == "1706.03762" and not form.wrong()
    form.deadline.setText("soon")
    assert "2027-01-31" in form.wrong()
    empty = PaperDialog([A])
    assert "title" in empty.wrong() and empty.queue.isChecked()
    assert "name" in CollectionDialog().wrong()


FOUND = {"title": "Attention Is All You Need", "authors": "Ashish Vaswani, Noam Shazeer", "year": 2017, "arxiv_id": "1706.03762", "doi": "",
         "url": "https://arxiv.org/abs/1706.03762"}


def test_a_pasted_link_fills_in_the_form(qapp):
    form = PaperDialog([A])
    asked = heard(form.details_wanted)
    QTest.keyClicks(form.link, "https://arx")
    assert not asked                                            # still typing
    form.link.clear()
    form.link._edited("")
    qapp.clipboard().setText("https://arxiv.org/pdf/1706.03762v5")
    form.link.paste()
    assert asked == [("https://arxiv.org/pdf/1706.03762v5",)]
    form.set_details("https://older.example/", dict(FOUND, title="Another paper"))
    assert not form.title.text()
    form.set_details(asked[0][0], FOUND)
    assert not form.wrong() and {k: form.fields()[k] for k in FOUND} == FOUND
    form.link.setText(FOUND["url"] + "/a-longer-one")
    QTest.keyClick(form.link, Qt.Key.Key_Backspace)
    assert len(asked) == 1                                      # correcting the filled-in link is not a paste
    form.link.setText(FOUND["url"])
    QTest.keyClick(form.link, Qt.Key.Key_Return)
    assert len(asked) == 2 and form.result() == 0               # Enter looks the link up, it does not save
    form.no_details(asked[1][0], "The site answered 404.")
    assert "404" in form.link_note.text() and form.title.text()


def test_pasting_over_a_link_looks_the_new_one_up(qapp):
    form = PaperDialog([], {**A, "url": "https://arxiv.org/abs/1706.03762"})
    asked = heard(form.details_wanted)
    qapp.clipboard().setText("https://arxiv.org/abs/2403.19887")            # just as long as the old one
    form.link.selectAll()
    QTest.keySequence(form.link, QKeySequence.StandardKey.Paste)
    assert asked == [("https://arxiv.org/abs/2403.19887",)]


def test_a_new_paper_does_not_take_the_doi_of_the_link_before(qapp):
    form = PaperDialog([])
    for link in ("https://site.example/a", "https://site.example/b"):
        qapp.clipboard().setText(link)
        form.link.selectAll()
        form.link.paste()
        if link.endswith("a"):
            form.set_details(link, dict(FOUND, doi="10.1000/a", url=link))
    form.no_details(link, "The site answered 403.")
    assert form.fields()["url"] == link and form.fields()["doi"] == ""


def test_a_doi_can_be_saved_when_its_details_cannot_be_had(qapp):
    form = PaperDialog([])
    form.title.setText("By hand")
    form.link.setText("10.1145/3292500.3330701")
    assert not form.wrong()
    assert form.fields()["url"] == "https://doi.org/10.1145/3292500.3330701" and form.fields()["doi"] == "10.1145/3292500.3330701"


def test_a_paper_known_by_its_doi_asks_for_the_file(monkeypatch):
    """The DOI leads to a page about the paper, which must not become its document."""
    from doc_explainer_ui.gui.managers.window_manager import WindowManager
    wm, opened = object.__new__(WindowManager), []
    wm.research_window, wm._paper_files = None, {}
    wm.main_window = SimpleNamespace(open_link=lambda l: opened.append(("link", l)), open_document=lambda p: opened.append(("file", p)))
    monkeypatch.setattr("PySide6.QtWidgets.QFileDialog.getOpenFileName", staticmethod(lambda *a: ("/tmp/x.pdf", "")))
    for url in ("https://doi.org/10.1/x", "https://aclanthology.org/N19-1423/", "https://openreview.net/forum?id=abc", "https://x.org/p.pdf"):
        wm.open_paper(dict(A, arxiv_id="", doc_id="", url=url))
    assert opened == [("file", "/tmp/x.pdf"), ("link", "https://aclanthology.org/N19-1423.pdf"), ("link", "https://openreview.net/pdf?id=abc"),
                      ("link", "https://x.org/p.pdf")]


def test_details_of_a_known_paper_do_not_erase_what_the_page_leaves_out(qapp):
    form = PaperDialog([A], {**B, "authors": "Gu, Dao", "year": 2023, "doi": "10.1/x"})
    form.link.setText("https://site.example/p")
    form.look_up.click()
    form.set_details("https://site.example/p", {"title": "Mamba", "authors": "", "year": 0, "arxiv_id": "", "doi": "", "url": "https://site.example/p"})
    assert form.fields()["authors"] == "Gu, Dao" and form.fields()["year"] == 2023 and form.fields()["doi"] == "10.1/x"


def test_only_documents_that_are_not_papers_are_offered(qapp, monkeypatch):
    window = shown((dict(A, doc_id="d1"), B, C))
    offered, chosen = [], heard(window.documents_chosen)

    def accept(dialog):
        offered.extend(dialog.picker.list.item(i).text() for i in range(dialog.picker.list.count()))
        dialog.picker.list.item(0).setCheckState(Qt.CheckState.Checked)
        return PickDialog.DialogCode.Accepted

    monkeypatch.setattr(PickDialog, "exec", accept)
    window.choose_documents([{"doc_id": "d1", "title": "Attention"}, {"doc_id": "d2", "title": "", "filename": "new.pdf"}])
    assert offered == ["new.pdf"] and chosen == [(["d2"],)]


# ---------------------------------------------------------------------------------------------- reading time
def test_only_real_reading_is_counted():
    now = [0.0]
    clock = ReadingClock(clock=lambda: now[0])

    def look(doc, seen, after=3.0):
        now[0] += after
        return clock.look(doc, seen)

    look("d", 0)
    saved = [r for n in range(1, 21) if (r := look("d", n))]
    assert saved == [("d", 60.0)]
    look("d", 99, after=3600)                                       # the computer slept
    assert sum(r[1] for n in range(100) if (r := look("d", 99))) == 120         # went away: two minutes, then nothing
    look("d", 100)
    assert look("", None) == ("d", 3.0)                             # another window came to the front
    assert all(look("", None) is None for _ in range(50))


# ---------------------------------------------------------------------------------------------- with the window manager
class Service:
    """Two papers; finishing the first makes the second ready."""

    def __init__(self):
        self.papers = {"b": dict(B), "c": dict(C)}
        self.calls = []

    def __call__(self, request):
        path, body = request.url.path.removeprefix("/v1/research/"), json.loads(request.content or b"{}")
        if request.method != "GET":
            self.calls.append((request.method, path, body))
        if request.method == "PATCH":
            self.papers["b"].update(body, readiness="completed")
            self.papers["c"].update(readiness="ready", blocked_by=[])
            return httpx.Response(200, json=self.papers["b"])
        if path == "papers" and request.method == "POST":
            return httpx.Response(201, json={**B, **body})
        if request.method == "PUT":
            return httpx.Response(422, json={"error": {"code": "dependency_cycle", "message": "This would go round in a circle."}})
        if path.endswith("/time"):
            return httpx.Response(200, json=self.papers["b"])
        papers = list(self.papers.values())
        return httpx.Response(200, json={"papers": {"papers": papers}, "graph": {"papers": papers, "dependencies": []}, "queue": {"items": []},
                                         "collections": {"collections": []}, "areas": {"areas": []}, "progress": progress()}[path])


@pytest.fixture
def research(tmp_path):
    service = Service()
    wm, file = make_wm(service, tmp_path)
    wm._reading_clock, wm._paper_files, wm.open_documents = ReadingClock(), {}, {}
    wm.recents = SimpleNamespace(add=lambda p: None, link=lambda d, p: None, links=dict, read_to=lambda p: (0, 0))
    wm.show_research()
    return wm, service, file


def test_finishing_a_paper_offers_the_one_it_made_ready(research, pump):
    wm, service, _ = research
    window = wm.research_window
    assert pump(lambda: window.papers)
    window.status_requested.emit("b", "read")
    assert pump(lambda: not window.finished_bar.isHidden())
    assert "You finished “Mamba”. Now you can read: Hybrid models." == window.finished_text.text()
    assert service.calls == [("PATCH", "papers/b", {"status": "read"})]


def test_a_refused_change_is_explained_and_the_rest_is_shown(research, pump):
    wm, service, _ = research
    window = wm.research_window
    window.paper_saved.emit("c", {"title": "New title"}, ["b"], [], False)
    assert pump(lambda: "circle" in window.status.text())
    assert window.papers and window.finished_bar.isHidden()


def test_the_details_of_a_link_reach_the_open_form(research, pump, monkeypatch):
    wm, _, _ = research
    window = wm.research_window

    def look(link):
        if "bad" in link:
            raise DownloadError("The site answered 404.")
        return FOUND

    monkeypatch.setattr("doc_explainer_ui.gui.managers.window_manager.paper_details", look)
    form = window.paper_form = PaperDialog([])
    form.details_wanted.connect(window.details_requested.emit)
    form.link.given.emit("1706.03762")
    assert pump(lambda: form.title.text() == "Attention Is All You Need")
    form.link.given.emit("https://bad.example/")
    assert pump(lambda: "404" in form.link_note.text())
    window.paper_form = None
    window.set_details("1706.03762", FOUND)                     # closed meanwhile: nothing happens


def test_a_file_opened_for_a_paper_becomes_its_document(research, pump):
    wm, service, file = research
    wm.main_window.open_link = lambda link: wm._on_document_opened("d9", file)
    wm._paper_files[file] = dict(C, arxiv_id="2403.19887")
    wm._on_document_opened("d9", file)
    assert pump(lambda: service.calls)
    assert service.calls == [("POST", "papers", {"doc_id": "d9", "title": "Hybrid models", "arxiv_id": "2403.19887"})]
    wm._on_document_opened("d10", file)                             # an ordinary document is not added
    assert not wm._paper_files


def test_reading_time_goes_to_the_paper_of_the_document(research, pump):
    wm, service, _ = research
    assert pump(lambda: wm._paper_of is not None)
    wm._paper_of = {"d1": "b"}
    wm._reading_clock.look = lambda doc, seen: (doc, 60.0)
    wm.track_reading("not a paper", 1)
    wm.track_reading("d1", 1)
    assert pump(lambda: service.calls)
    assert service.calls == [("POST", "papers/b/time", {"seconds": 60.0})]


# ---------------------------------------------------------------------------------------------- suggested papers
def suggestion(title, arxiv="", key=False):
    return {"title": title, "authors": "", "year": 2020, "arxiv_id": arxiv, "doi": "", "url": "", "citations": 1200, "key": key}


def test_the_suggestion_buttons_ask_for_the_selected_paper_once(qapp):
    empty = shown(papers=(), queue=())
    assert not empty.suggest_before.isEnabled() and not empty.suggest_after.isEnabled()
    window = shown()
    asked = heard(window.suggestions_requested)
    window.queue_table.selectRow(1)
    window.suggest_before.trigger()
    assert not window.suggest_before.isEnabled()
    window.suggest_after.trigger()                                # still asking
    window.no_suggestions("No suggestions: busy.")
    assert window.status.text() == "No suggestions: busy."
    window.tabs.setCurrentIndex(1)                              # another list, with its own selection
    window.papers_table.selectRow(0)
    window.suggest_after.trigger()
    assert asked == [(B, PREREQUISITES), (A, FOLLOW_UPS)]
    window.tabs.setCurrentIndex(MAP + 1)
    assert not window.suggest_before.isEnabled() and not window.suggest_after.isEnabled()        # no paper is selected there


def test_ticked_suggestions_are_added_and_linked_ones_left_out(qapp, monkeypatch):
    window = shown()
    window.show()
    chosen, seen = heard(window.suggestions_chosen), []

    def use(dialog):
        seen.append(texts(dialog.table, 0) + texts(dialog.table, 4))
        assert dialog.ticked() == [] and dialog.wrong()         # nothing is chosen for the reader
        dialog.table.item(1, 0).setCheckState(Qt.CheckState.Checked)
        dialog.queue.setChecked(True)
        assert not dialog.wrong()
        return 1
    monkeypatch.setattr(SuggestionsDialog, "exec", use)
    new = suggestion("New", "2020.00001", True)
    window.show_suggestions(C, PREREQUISITES, "OpenAlex", [suggestion("Mamba"), suggestion("Attention"), new])      # C builds on Mamba already
    assert seen == [["Attention", "New", "in your list", "key reference"]] and chosen == [("c", PREREQUISITES, [new], True)]
    window.show_suggestions(C, PREREQUISITES, "OpenAlex", [suggestion("Mamba")])
    assert len(seen) == 1 and "already linked" in window.status.text()
    window.show_suggestions(B, FOLLOW_UPS, "OpenAlex", [suggestion("Hybrid models"), suggestion("X"), suggestion("Y")])
    assert seen[1][:2] == ["X", "Y"]
    window.close()
    window.show_suggestions(C, PREREQUISITES, "OpenAlex", [new])                                                   # an answer after closing
    assert len(seen) == 2


@pytest.mark.parametrize("kind, link", [("prerequisites", ("c", "new")), ("follow_ups", ("new", "c"))])
def test_chosen_suggestions_are_added_and_linked_in_the_right_direction(research, pump, kind, link):
    wm, service, _ = research
    links, refuse = [], []

    def answer(request):
        path = request.url.path.removeprefix("/v1/research/")
        if request.method == "POST" and path == "papers":
            body = json.loads(request.content)
            service.calls.append(("POST", path, body))
            return httpx.Response(201, json=paper("new" if body["title"] == "New" else "old", body["title"], "not_started" if body["title"] == "New" else "read"))
        if request.method == "PUT":
            links.append(path)
            if refuse:
                return service(request)
            return httpx.Response(200, json={"paper_id": "x", "prerequisite_id": "y", "strength": "required"})
        if request.method == "POST":
            service.calls.append(("POST", path, json.loads(request.content)))
            return httpx.Response(200, json={"items": []})
        return service(request)
    wm.client = type(wm.client)("http://srv", http_client=httpx.Client(transport=httpx.MockTransport(answer)))
    wm.add_suggestions("c", kind, [suggestion("New", "2020.00001"), suggestion("Old")], True)
    assert pump(lambda: wm.research_window.status.text() == "Added 2 papers.")
    assert service.calls[0] == ("POST", "papers", {"title": "New", "year": 2020, "arxiv_id": "2020.00001"})
    assert service.calls[-1][2] == {"paper_ids": ["new"]}                                 # a paper that was read is not queued
    assert links[0] == "papers/{}/prerequisites/{}".format(*link)
    refuse.append(1)
    wm.add_suggestions("c", kind, [suggestion("New")], False)
    assert pump(lambda: "Not linked" in wm.research_window.status.text() and "“New”" in wm.research_window.status.text())


def test_the_answer_of_the_index_reaches_the_window(research, pump, monkeypatch):
    wm, _, _ = research
    window, got = wm.research_window, []
    assert pump(lambda: window.papers)
    window.show_suggestions = lambda *a: got.append(a)
    monkeypatch.setattr("doc_explainer_ui.gui.managers.window_manager.suggest", lambda p, kind: ("OpenAlex", [p["title"], kind]))
    window.tabs.setCurrentIndex(1)
    window.papers_table.selectRow(0)
    window.suggest_after.trigger()
    assert pump(lambda: got) and got[0][1:] == (FOLLOW_UPS, "OpenAlex", ["Mamba", FOLLOW_UPS])

    def fail(p, kind):
        raise DownloadError("No suggestions: both are busy.")
    monkeypatch.setattr("doc_explainer_ui.gui.managers.window_manager.suggest", fail)
    window.no_suggestions("")
    window.suggest_before.trigger()
    assert pump(lambda: "both are busy" in window.status.text()) and window.suggest_before.isEnabled()


# ---------------------------------------------------------------------------------------------- groups
def group(name, ids, into=""):
    return {"collection_id": into, "name": name, "paper_ids": list(ids)}


def test_only_what_the_reader_leaves_ticked_becomes_a_collection(qapp, monkeypatch):
    window = shown(collections=[collection("k", "Old", ["a"])])
    window.show()
    asked, chosen, seen = heard(window.groups_requested), heard(window.groups_chosen), []
    window.group_papers.click()
    window.group_papers.click()
    assert len(asked) == 1 and not window.group_papers.isEnabled()

    def use(dialog):
        seen.append(dialog)
        first, second = dialog.tree.topLevelItem(0), dialog.tree.topLevelItem(1)
        assert first.checkState(0) == Qt.CheckState.Checked and not dialog.wrong() and len(dialog.chosen()) == 2
        assert not second.flags() & Qt.ItemFlag.ItemIsEditable and "Old" in second.text(0)
        second.setCheckState(0, Qt.CheckState.Unchecked)            # a whole group
        first.setText(0, " ")
        assert "name" in dialog.wrong()
        first.setText(0, "SSM")
        return 1
    monkeypatch.setattr(GroupsDialog, "exec", use)
    window.show_groups({"groups": [group("State space", "b"), group("Old", "c", "k")], "ungrouped": [], "title_only": 2})
    assert chosen == [([group("SSM", "b")],)] and window.group_papers.isEnabled()
    seen[0].tree.topLevelItem(0).child(0).setCheckState(0, Qt.CheckState.Unchecked)
    assert seen[0].chosen() == [] and "Tick" in seen[0].wrong()

    window.show_groups({"groups": [group("X", "a")], "ungrouped": [], "title_only": 0})     # put into a collection meanwhile
    window.show_groups({"groups": [], "ungrouped": ["b"], "title_only": 0})
    assert len(seen) == 1 and "too different" in window.status.text()


def test_a_half_ticked_group_does_not_look_like_one_that_is_dropped(qapp):
    from PySide6.QtWidgets import QApplication
    from doc_explainer_ui.gui.managers import ThemeManager
    manager, before = ThemeManager(QApplication.instance()), qapp.styleSheet()
    try:
        for theme in ("light", "dark"):
            manager.set_theme(theme)
            dialog = GroupsDialog([group("State space", "bc")], [], 0, {"b": B, "c": C})
            dialog.show()
            top, looks = dialog.tree.topLevelItem(0), []
            for ticked in ("bc", "c", ""):
                for n, i in enumerate("bc"):
                    top.child(n).setCheckState(0, Qt.CheckState.Checked if i in ticked else Qt.CheckState.Unchecked)
                qapp.processEvents()
                looks.append(dialog.tree.viewport().grab(dialog.tree.visualItemRect(top)).toImage())
            assert looks[0] != looks[1] and looks[1] != looks[2] and looks[0] != looks[2], theme
            dialog.close()
    finally:
        qapp.setStyleSheet(before)


def test_enter_ends_the_renaming_and_does_not_save(qapp):
    dialog = GroupsDialog([group("State space", "bc")], [], 0, {"b": B, "c": C})
    dialog.show()
    saved = heard(dialog.accepted)
    dialog.tree.editItem(dialog.tree.topLevelItem(0), 0)
    field = dialog.tree.findChild(QLineEdit)
    field.setText("SSM")
    QTest.keyClick(field, Qt.Key.Key_Return)
    qapp.processEvents()
    assert dialog.chosen()[0]["name"] == "SSM" and saved == [] and dialog.isVisible()


def test_a_collection_is_offered_for_a_new_paper_until_it_is_in_one(qapp):
    window = shown(collections=[collection("k", "Old", ["a"])])
    chosen = heard(window.groups_chosen)
    window.offer_collections([group("Old", "b", "k")])
    assert not window.fits_bar.isHidden() and "Mamba seems to belong to the collection “Old”" in window.fits_text.text()
    window.fits_add.click()
    assert chosen == [([group("Old", "b", "k")],)] and window.fits_bar.isHidden()
    window.offer_collections([group("Old", "b", "k")])
    window.set_data([A, B, C], [], [], [collection("k", "Old", ["a", "b"])], progress())
    assert window.fits_bar.isHidden()


class Collections(Service):
    """Remembers its collections and always suggests the first for every paper."""

    def __init__(self):
        super().__init__()
        self.kept = {"k": ["c"]}

    def __call__(self, request):
        path, body = request.url.path.removeprefix("/v1/research/"), json.loads(request.content or b"{}")
        if path == "groups":
            return httpx.Response(200, json={"groups": [group("K", ["b", "n"], "k")]})
        if path == "papers" and request.method == "POST":
            self.papers["n"] = {**B, "id": "n", **body}
            return httpx.Response(201, json=self.papers["n"])
        if path.startswith("collections"):
            if request.method == "POST":
                self.kept[body["name"]] = []
            if request.method == "PATCH":
                self.kept[path.split("/")[1]] = body["paper_ids"]
            all_ = [{"id": i, "name": i, "paper_ids": ids, "progress": progress()} for i, ids in self.kept.items()]
            return httpx.Response(200, json={"collections": all_} if request.method == "GET" else all_[-1])
        return super().__call__(request)


def test_groups_are_saved_behind_what_is_there_and_new_papers_are_offered_one(tmp_path, pump):
    service = Collections()
    wm, _ = make_wm(service, tmp_path)
    wm.show_research()
    window = wm.research_window
    pump(lambda: window.papers)
    offered = []
    window.offer_collections = offered.append
    wm.refresh_research()
    wm.save_paper("", {"title": "New"})
    pump(lambda: offered)
    assert offered == [[group("K", ["n"], "k")]]                        # only the paper that was added, not the older one
    wm.save_groups([group("K", ["b", "c"], "k"), group("SSM", ["n"])])
    pump(lambda: "Put 3 papers into 2 collections" in window.status.text())
    assert service.kept == {"k": ["c", "b"], "SSM": ["n"]}
    window.close()
