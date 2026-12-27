"""Papers side by side, in the app (docs/design/d15-compare-papers.md, section 5)."""
import json
import threading
from types import SimpleNamespace

import httpx
import pytest
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QFileDialog, QInputDialog, QLabel, QMessageBox, QPushButton, QStyleOptionViewItem

from doc_explainer_sdk import DocExplainerClient
from doc_explainer_ui.config import UIConfig
from doc_explainer_ui.gui.widgets.common.rows import BELOW, X, Y
from doc_explainer_ui.gui.windows.compare_window import COLUMNS, CompareWindow, SetupDialog, cell_parts, cell_text, cost_text
from test_research_ui import collection, heard, paper, shown
from test_window_manager_windows import setup


def entry(value, state="stated", page=4, quote="words of it"):
    found = state == "stated"
    return {"value": value, "state": state, "quote": quote if found else "", "page": page if found else 0, "section": "Method" if found else "",
            "passage": f"The {quote} here" if found else ""}


def cell(state="stated", *entries, **more):
    return {"state": state, "entries": list(entries), "outdated": False, "model": "m", "at": 1.0, **more}


class Service:
    """Cards and comparisons, kept like the real service does."""

    def __init__(self):
        self.papers = [paper("p1", "Alpha", doc_id="d1"), paper("p2", "Beta", doc_id="d2"), paper("p3", "Gamma", doc_id="d3"),
                       paper("p4", "Closed", arxiv_id="1706.03762")]
        self.cards, self.comparisons, self.read, self.fail, self.gate, self.cost = {}, {}, [], {}, None, None

    def view(self, c):
        rows, missing = [], []
        for ref in c["papers"]:
            p = next(p for p in self.papers if p["id"] == ref["paper_id"])
            card = self.cards.get(p["doc_id"], {})
            rows.append({"doc_id": p["doc_id"], "paper_id": p["id"], "title": p["title"], "state": "ready" if p["doc_id"] else "not_opened",
                         "cells": {n: card.get(n, cell("unread")) for n in c["columns"]} if p["doc_id"] else {}})
            absent = [n for n in c["columns"] if n not in card]
            if p["doc_id"] and absent:
                missing.append({"doc_id": p["doc_id"], "columns": absent})
        return {**c, "papers": len(rows), "rows": rows, "missing": missing, "request_cost": self.cost}

    def __call__(self, req):
        path, body = req.url.path, json.loads(req.content) if req.content else {}
        if path == "/v1/research/papers":
            return httpx.Response(200, json={"papers": self.papers})
        if path == "/v1/comparisons" and req.method == "POST":
            cid = f"c{len(self.comparisons) + 1}"
            self.comparisons[cid] = {"collection_id": "", **{k: v for k, v in body.items() if v is not None}, "id": cid, "created_at": 1.0, "updated_at": 1.0}
            return httpx.Response(201, json=self.view(self.comparisons[cid]))
        if path == "/v1/comparisons":
            return httpx.Response(200, json={"comparisons": [{k: v for k, v in self.view(c).items() if k not in ("rows", "missing")}
                                                             for c in reversed(self.comparisons.values())]})
        if path.endswith("/export"):
            return httpx.Response(200, json={"filename": "x", "text": f"as {req.url.params['format']}, é\r\n"})
        if path.startswith("/v1/comparisons/"):
            cid = path.split("/")[3]
            if req.method == "DELETE":
                del self.comparisons[cid]
                return httpx.Response(204)
            self.comparisons[cid].update({k: v for k, v in body.items() if v is not None})
            return httpx.Response(200, json=self.view(self.comparisons[cid]))
        doc = path.split("/")[3]
        card = self.cards.setdefault(doc, {})
        if req.method == "PATCH":
            for name, text in body["changes"].items():
                card.pop(name, None)
                if text:
                    card[name] = cell("by_reader", entry(text, "by_reader"))
        else:
            self.read.append((doc, body["columns"], body.get("again", False)))
            if self.gate:
                self.gate.wait(5)
            if doc in self.fail:
                return httpx.Response(self.fail[doc], json={"error": {"code": "processing_failed", "message": "the model is down"}})
            card.update({n: cell("stated", entry(f"{n} of {doc}")) for n in body["columns"] if card.get(n, {}).get("state") != "by_reader"})
        return httpx.Response(200, json={"doc_id": doc, "cells": card})


@pytest.fixture
def desk(qapp, tmp_path, monkeypatch):
    wm, _ = setup(tmp_path)
    wm.config, service = UIConfig(), Service()
    wm.client = DocExplainerClient("http://t", http_client=httpx.Client(transport=httpx.MockTransport(service)))
    yield SimpleNamespace(wm=wm, service=service, monkeypatch=monkeypatch, tmp=tmp_path)
    if service.gate:
        service.gate.set()
    if wm.comparisons is not None:
        wm.comparisons.window.close()


def opened(desk, pump, *papers, columns=("method", "data"), dialog=lambda d: None):
    """The window on a new comparison of these papers."""
    def fill(self):
        dialog(self)
        return 1
    desk.monkeypatch.setattr(SetupDialog, "exec", fill)
    group = {"id": "k", "name": "Models", "paper_ids": list(papers)}
    before = SetupDialog.__init__

    def init(self, papers, ticked, name="", cols=columns, new=True, parent=None):
        before(self, papers, ticked, name, columns if new else cols, new, parent)
    desk.monkeypatch.setattr(SetupDialog, "__init__", init)
    desk.wm.show_comparisons(group)
    made = desk.wm.comparisons
    assert pump(lambda: made.window.comparison is not None)
    return made


def grid(window):
    t = window.table
    return [[t.item(r, c).text() for c in range(t.columnCount())] for r in range(t.rowCount())]


def button(widget, text):
    return next(b for b in widget.findChildren(QPushButton) if b.text() == text)


# ----------------------------------------------------------------------------- words
def test_not_stated_and_not_read_never_look_alike():
    assert cell_text(cell("unread")) == "" and cell_text(None) == "" and cell_text(cell("not_stated")) == "Not stated"
    assert cell_text(cell("unconfirmed", entry("A"), entry("B", "unconfirmed"))) == "A (p. 4)\nB (not confirmed)"
    assert cell_text(cell("by_reader", entry("Mine", "by_reader"))) == "Mine\n(my text)"
    assert len(cell_text(cell("stated", entry("word " * 200)))) < 270


@pytest.mark.parametrize("missing,cost,text", [(0, None, ""), (1, None, "1 paper to read, 1 request"), (5, None, "5 papers to read, 5 requests"),
                                               (5, 0.02, "5 papers to read, 5 requests, about $0.1000")])
def test_the_cost_is_said_before_it_starts(missing, cost, text):
    assert cost_text({"missing": [{}] * missing, "request_cost": cost}) == text


# ----------------------------------------------------------------------------- choosing
def test_the_form_keeps_the_order_and_takes_questions(qapp):
    papers = [{"id": i, "title": t} for i, t in (("a", "Zeta"), ("b", "Alpha"), ("c", "Mid"))]
    form = SetupDialog(papers, ["a", "c"], "Mine", ["method", "Which optimiser?"], False)
    assert form.papers() == ["a", "c"] and form.chosen_columns() == ["method", "Which optimiser?"]
    items = {form.picker.list.item(i).text(): form.picker.list.item(i) for i in range(3)}
    items["Alpha"].setCheckState(Qt.CheckState.Checked)
    form.question.setText("  On real   robots? ")
    form._check()                                                           # typed, but "Add" was not pressed
    assert form.result() and form.papers() == ["a", "c", "b"] and form.chosen_columns() == ["method", "Which optimiser?", "On real robots?"]
    for item in items.values():
        item.setCheckState(Qt.CheckState.Unchecked)
    assert "one paper" in form.wrong()


def test_a_collection_offers_to_compare_its_papers(qapp):
    window = shown(collections=[collection("k", "Models", ["a", "b"])])
    asked = heard(window.compare_requested)
    window.compare_collection.click()
    assert asked[0][0]["id"] == "k" and asked[0][0]["paper_ids"] == ["a", "b"]
    assert not shown().compare_collection.isEnabled()


# ----------------------------------------------------------------------------- reading
def test_nothing_is_read_before_the_reader_says_so_then_one_paper_after_the_other(desk, pump):
    made = opened(desk, pump, "p1", "p2", "p4")
    window = made.window
    assert grid(window) == [["Alpha", "", ""], ["Beta", "", ""]] and desk.service.read == []
    assert window.cost.text() == "2 papers to read, 2 requests" and "“Closed”" in window.closed.text() and not window.closed.isHidden()
    window.read_button.click()
    assert made.busy and not window.box.isEnabled() and not window.stop_button.isHidden()
    assert pump(lambda: not made.busy)
    assert desk.service.read == [("d1", ["method", "data"], False), ("d2", ["method", "data"], False)]
    assert grid(window)[1] == ["Beta", "method of d2 (p. 4)", "data of d2 (p. 4)"] and window.cost.text() == "" and not window.read_button.isEnabled()


def test_a_paper_that_fails_says_why_in_its_row_and_is_read_alone_again(desk, pump):
    made = opened(desk, pump, "p1", "p2", "p3")
    desk.service.fail = {"d2": 422}
    made.read()
    assert pump(lambda: not made.busy)
    table = made.window.table
    assert [d for d, _, _ in desk.service.read] == ["d1", "d2", "d3"] and grid(made.window)[2][1] == "method of d3 (p. 4)"
    failed = table.cellWidget(1, 1)
    assert "the model is down" in failed.findChild(QLabel).text() and "1 could not be read" in made.window.status.text()
    desk.service.fail = {}
    button(failed, "Try again").click()
    assert pump(lambda: not made.busy) and [d for d, _, _ in desk.service.read[3:]] == ["d2"]
    assert table.cellWidget(1, 1) is None and grid(made.window)[1][1] == "method of d2 (p. 4)"


def test_stop_keeps_what_was_read_and_the_rest_can_follow(desk, pump):
    made = opened(desk, pump, "p1", "p2")
    desk.service.gate = threading.Event()
    made.read()
    assert pump(lambda: desk.service.read) and grid(made.window)[0][1] == "Reading this paper now"
    made.window.stop_button.click()
    desk.service.gate.set()
    assert pump(lambda: not made.busy) and len(desk.service.read) == 1
    assert "1 not read" in made.window.status.text() and made.window.cost.text() == "1 paper to read, 1 request" and grid(made.window)[0][1]
    made.window.read_button.click()
    assert pump(lambda: not made.busy) and [d for d, _, _ in desk.service.read] == ["d1", "d2"]


def test_a_service_that_is_gone_is_not_asked_for_every_paper(desk, pump):
    made = opened(desk, pump, "p1", "p2", "p3")
    calls = []

    def gone(*a, **k):
        from doc_explainer_sdk.errors import ServerUnavailableError
        calls.append(a)
        raise ServerUnavailableError("The service does not answer.")
    made.client.read_card = gone
    made.read()
    assert pump(lambda: not made.busy) and len(calls) == 1 and "3 not read" in made.window.status.text()


def test_a_new_column_asks_for_that_column_only(desk, pump):
    made = opened(desk, pump, "p1", "p2")
    made.read()
    assert pump(lambda: not made.busy)
    desk.monkeypatch.setattr(SetupDialog, "exec", lambda self: (self.question.setText("Which optimiser?"), self._add_question(), 1)[-1])
    made.window.change_button.click()
    assert pump(lambda: made.window.cost.text() == "2 papers to read, 2 requests")
    made.read()
    assert pump(lambda: not made.busy) and desk.service.read[2:] == [("d1", ["Which optimiser?"], False), ("d2", ["Which optimiser?"], False)]


# ----------------------------------------------------------------------------- cells
def test_a_cell_shows_its_quote_and_leads_to_the_paper(desk, pump):
    made = opened(desk, pump, "p1", "p2")
    made.read()
    assert pump(lambda: not made.busy)
    window, gone = made.window, []
    desk.wm.show_source = lambda *a: gone.append(a)
    made.window.source_requested.connect(lambda *a: None)
    window.table.setCurrentCell(1, 2)
    said = " ".join(w.text() for w in window.details.widget().findChildren(QLabel))
    assert "Beta: Data" in said and "words of it" in said and "page 4, Method" in said
    button(window.details.widget(), "Show in paper").click()
    assert gone == [("d2", {"page": 4, "passage": "The words of it here", "sentence": "words of it", "section": "Method", "title": "Beta"}, window)]
    button(window.details.widget(), "Read again").click()
    assert pump(lambda: not made.busy) and desk.service.read[-1] == ("d2", ["data"], True)


def test_an_unconfirmed_value_has_no_link(qapp):
    window = CompareWindow()
    rows = [{"doc_id": "d1", "paper_id": "p1", "title": "Alpha", "state": "ready", "cells": {"method": cell("unconfirmed", entry("Magic", "unconfirmed"), outdated=True)}},
            {"doc_id": "", "paper_id": "p2", "title": "Old", "state": "deleted", "cells": {}}]
    window.set_comparison({"id": "c", "name": "x", "columns": ["method"], "rows": rows, "missing": []})
    assert grid(window) == [["Alpha", "Magic (not confirmed)"], ["Old", "Document deleted"]]
    window.table.setCurrentCell(0, 1)
    page = window.details.widget()
    said = " ".join(w.text() for w in page.findChildren(QLabel))
    assert "Not confirmed" in said and "older version" in said and "Show in paper" not in [b.text() for b in page.findChildren(QPushButton)]


def test_the_reader_writes_a_cell_and_takes_it_away(desk, pump):
    made = opened(desk, pump, "p1", "p2")
    made.read()
    assert pump(lambda: not made.busy)
    window, given = made.window, []
    desk.monkeypatch.setattr(QInputDialog, "getMultiLineText", lambda parent, title, label, text: (given.append(text), ("My own words", True))[1])
    window.table.setCurrentCell(0, 1)
    window.table.itemDoubleClicked.emit(window.table.item(0, 1))
    assert pump(lambda: grid(window)[0][1] == "My own words\n(my text)") and given == ["method of d1"]
    assert "Read again" not in [b.text() for b in window.details.widget().findChildren(QPushButton)]     # still the chosen cell
    button(window.details.widget(), "Remove my text").click()
    assert pump(lambda: grid(window)[0][1] == "") and window.cost.text() == "1 paper to read, 1 request"


def test_papers_can_be_the_columns(desk, pump):
    made = opened(desk, pump, "p1", "p2")
    made.read()
    assert pump(lambda: not made.busy)
    made.window.turned.setChecked(True)
    assert grid(made.window) == [["Method", "method of d1 (p. 4)", "method of d2 (p. 4)"], ["Data", "data of d1 (p. 4)", "data of d2 (p. 4)"]]
    assert [made.window.table.horizontalHeaderItem(i).text() for i in range(3)] == ["", "Alpha", "Beta"]
    made.window.table.setCurrentCell(0, 2)
    assert made.window._chosen == ("d2", "method")


# ----------------------------------------------------------------------------- the window
def test_a_collection_that_was_compared_shows_its_table_again(desk, pump):
    made = opened(desk, pump, "p1", "p2")
    assert desk.service.comparisons["c1"]["collection_id"] == "k" and list(COLUMNS)[1] == "method"
    desk.monkeypatch.setattr(SetupDialog, "exec", lambda self: pytest.fail("asked again"))
    made.window.set_comparison(None)
    desk.wm.show_comparisons({"id": "k", "name": "Models", "paper_ids": ["p1"]})
    assert pump(lambda: made.window.comparison is not None) and made.window.comparison["id"] == "c1"


def test_deleting_the_last_one_leaves_an_empty_window(desk, pump):
    made = opened(desk, pump, "p1")
    desk.monkeypatch.setattr(QMessageBox, "question", lambda *a: QMessageBox.StandardButton.Yes)
    made.window.delete_button.click()
    assert pump(lambda: made.window.comparison is None) and desk.service.comparisons == {}
    assert not made.window.read_button.isEnabled() and not made.window.export_button.isEnabled() and made.window.new_button.isEnabled()


def test_a_paper_that_was_never_opened_can_be_opened(desk, pump):
    made, got = opened(desk, pump, "p1", "p4"), []
    desk.wm.open_paper = got.append
    made.window.closed.linkActivated.emit("p4")
    assert pump(lambda: got) and got[0]["id"] == "p4" and got[0]["arxiv_id"]


@pytest.mark.parametrize("name,kind,written,data", [("a.md", "Markdown (*.md)", "a.md", "as md, é\r\n".encode()), ("a", "CSV (*.csv)", "a.csv", "as csv, é\r\n".encode("utf-8-sig")),
                                                     ("a.md", "CSV (*.csv)", "a.csv", "as csv, é\r\n".encode("utf-8-sig"))])
def test_export_writes_what_was_chosen(desk, pump, name, kind, written, data):
    made = opened(desk, pump, "p1")
    desk.monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a: (str(desk.tmp / name), kind))
    made.window.export_button.click()
    assert pump(lambda: "Saved" in made.window.status.text()) and (desk.tmp / written).read_bytes() == data


def test_a_page_in_the_table_leads_to_its_place(desk, pump):
    made = opened(desk, pump, "p1", "p2", "p4")
    made.read()
    assert pump(lambda: not made.busy)
    window, asked = made.window, heard(made.window.source_requested)
    table, index = window.table, window.table.model().index(1, 2)
    option = QStyleOptionViewItem()
    option.rect, option.font = table.visualRect(index), table.font()
    words, place = (r for _, _, r, _ in window._words._laid_out(option.font, index, option.rect.width() - 2 * X))
    corner = option.rect.topLeft() + QPoint(X, Y)
    QTest.mouseClick(table.viewport(), Qt.MouseButton.LeftButton, pos=corner + words.center())
    assert asked == []                                                      # the words choose the cell, only the page is a link
    QTest.mouseClick(table.viewport(), Qt.MouseButton.LeftButton, pos=corner + place.center())
    assert len(asked) == 1 and asked[0][0] == "d2" and asked[0][1]["page"] == 4 and asked[0][1]["title"] == "Beta"


def test_the_table_says_who_wrote_a_paper_and_hides_what_is_not_needed(desk, pump):
    desk.service.papers[0].update(authors="A One, B Two, C Three, D Four", year=2020)
    made = opened(desk, pump, "p1", "p2")
    window = made.window
    assert window.table.item(0, 0).data(BELOW) == "A One and others, 2020" and window.details.isHidden() and window.closed.isHidden()
    assert not window.reading_part.isHidden() and window.progress.isHidden()
    desk.service.gate = threading.Event()
    made.read()
    assert pump(lambda: desk.service.read) and window.doing.text() == "Reading “Alpha”, paper 1 of 2" and not window.progress.isHidden()
    desk.service.gate.set()
    assert pump(lambda: not made.busy) and window.reading_part.isHidden()


def test_a_long_cell_is_cut_and_says_how_much_is_left():
    parts = cell_parts(cell("stated", entry("word " * 80), entry("B"), entry("C")))
    assert parts[0][0].endswith("...") and [p[0] for p in parts[1:]] == ["page 4", "and 2 more"]
    assert cell_parts(cell("unread")) == [] and cell_parts(cell("by_reader", entry("Mine", "by_reader", page=0)))[-1][0] == "You wrote this"


def test_a_review_can_be_written_from_the_table_of_a_collection(desk, pump):
    made, asked = opened(desk, pump, "p1", "p2"), []
    desk.wm.show_review_drafts = asked.append
    assert not made.window.review_button.isHidden()
    made.window.review_button.click()
    assert asked == [{"id": "k", "name": "Models", "paper_ids": ["p1", "p2"]}]
    made.window.set_comparison({**made.window.comparison, "id": "x", "collection_id": ""})
    assert made.window.review_button.isHidden()                             # it belongs to no collection a review could be found by


def test_the_columns_share_the_width_of_the_window(desk, pump, qapp):
    window = opened(desk, pump, "p1").window
    for width in (1240, 1600):
        window.resize(width, 760)
        qapp.processEvents()
        assert 0 <= window.table.viewport().width() - window.table.horizontalHeader().length() < window.table.columnCount()
