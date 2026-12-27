"""Quick pass (docs/design/d23-quick-pass.md): look once, decide, take it back."""
import base64
import json
from types import SimpleNamespace

import httpx
import pytest
from PySide6.QtCore import QBuffer
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import QLabel, QPushButton

from doc_explainer_ui.gui.managers.quick_pass import QuickPass
from doc_explainer_ui.gui.utils.arxiv_abstract import arxiv_abstract
from doc_explainer_ui.gui.utils.reading_clock import ReadingClock
from doc_explainer_ui.gui.utils.url_download import DownloadError
from doc_explainer_ui.gui.windows.research_window import ResearchWindow
from test_research_ui import heard, paper, progress
from test_service_actions import make_wm

FEED = '<feed xmlns="http://www.w3.org/2005/Atom"><title>q</title><entry><title>T</title><summary> About\n robots. </summary></entry></feed>'
ENTRY = {"value": "Too slow", "state": "stated", "quote": "it is slow", "page": 4, "section": "", "passage": ""}


class Service:
    """Keeps status, depth and queue as the real one does."""

    def __init__(self):
        self.papers = {i: paper(i, f"Paper {i}", "queued", depth="quick", **more) for i, more in (("a", {"doc_id": "d"}), ("b", {"arxiv_id": "2401.00001"}), ("c", {}))}
        self.order, self.calls, self.fail, self.cells = ["a", "b", "c"], [], False, {}

    def state(self):
        return {i: (p["status"], p["depth"]) for i, p in self.papers.items()}, list(self.order)

    def __call__(self, request):
        path, body, method = request.url.path.removeprefix("/v1/"), json.loads(request.content or b"{}"), request.method
        if method != "GET":
            self.calls.append((method, path))
            if self.fail:
                return httpx.Response(500, json={"error": {"code": "internal_error", "message": "Broken."}})
        if path.endswith("/glance"):
            return httpx.Response(200, json={"abstract": "Of the file.", "conclusion": "It works.", "conclusion_page": 9, "figure": {"page": 2, "caption": "Figure 1", "picture": "bm8="}})
        if path.endswith("/card"):
            if method == "POST":
                self.cells = {c: {"state": "stated", "entries": [ENTRY]} for c in body["columns"]}
            return httpx.Response(200, json={"doc_id": "d", "cells": self.cells})
        path = path.removeprefix("research/")
        i = path.split("/")[1] if "/" in path else ""
        if method == "PATCH":
            self.papers[i].update(body)
            if self.papers[i]["status"] == "skipped" and i in self.order:
                self.order.remove(i)
            return httpx.Response(200, json=self.papers[i])
        if path.startswith("queue"):
            if method == "POST":
                self.order += [x for x in body["paper_ids"] if x not in self.order]
            elif method == "PUT":
                self.order = body["paper_ids"]
            elif method == "DELETE":
                self.order.remove(i)
            return httpx.Response(200, json={"items": [{"paper": self.papers[x], "recommended_rank": 1, "read_first": []} for x in self.order]})
        papers = list(self.papers.values())
        return httpx.Response(200, json={"papers": {"papers": papers}, "graph": {"papers": papers, "dependencies": []}, "collections": {"collections": []},
                                         "areas": {"areas": []}, "progress": progress()}[path])


@pytest.fixture
def quick(tmp_path, pump):
    service, asked = Service(), []
    wm, _ = make_wm(service, tmp_path)
    wm._reading_clock, wm._paper_of, wm._papers_before = ReadingClock(), None, None
    wm._status, wm.show_source = lambda *a: None, lambda *a: None
    q = QuickPass(wm, httpx.MockTransport(lambda r: asked.append(dict(r.url.params)) or httpx.Response(200, text=FEED)))
    q.asked = asked
    q.start(list(service.papers.values()))
    q.ready = lambda i: pump(lambda: q.window.paper.get("id") == i and q.window.let_go.isEnabled())
    assert q.ready("a")
    return q, service


def shown(q):
    return " | ".join(label.text() for label in q.window.page.widget().findChildren(QLabel))


def press(q, text):
    next(b for b in q.window.page.widget().findChildren(QPushButton) if b.text().startswith(text)).click()


def test_an_opened_paper_shows_itself_and_is_read_only_on_request(quick, pump):
    q, service = quick
    assert "Of the file." in shown(q) and "It works." in shown(q) and q.window.left.text() == "2 more in this pass" and service.calls == [] and q.asked == []
    press(q, "Read the main points")
    assert pump(lambda: "Too slow" in shown(q)) and service.calls == [("POST", "documents/d/card")]
    assert not any(b.text().startswith("Read the main") for b in q.window.page.widget().findChildren(QPushButton))
    went = heard(q.window.source_requested)
    press(q, "page 4")
    assert went[0]["page"] == 4 if isinstance(went[0], dict) else went[0][0]["page"] == 4


@pytest.mark.parametrize("button, state, queue", [("let_go", ("skipped", "quick"), ["b", "c"]), ("understand", ("queued", "normal"), ["a", "b", "c"]), ("deep", ("queued", "deep"), ["a", "b", "c"]),
                                                  ("later", ("queued", "quick"), ["a", "b", "c"])])
def test_each_button_does_what_it_says_and_goes_on_and_undo_restores_everything(quick, pump, button, state, queue):
    q, service = quick
    before = service.state()
    getattr(q.window, button).click()
    assert q.ready("b") and service.papers["a"]["status"] == state[0] and service.papers["a"]["depth"] == state[1] and service.order == queue
    if button != "later":
        bar, row = q.window.undo, q.window.let_go
        assert bar.mapTo(q.window, bar.rect().bottomLeft()).y() < row.mapTo(q.window, row.rect().topLeft()).y()       # the next decision is not covered
        q.window.undo.button.click()
        assert q.ready("a") and service.state() == before
    else:
        assert service.calls == []


def test_a_paper_that_was_let_go_before_comes_back_and_undo_takes_it_out_again(quick, pump):
    q, service = quick
    service.papers["a"]["status"], service.order = "skipped", ["b", "c"]
    q.start([service.papers["a"]])
    assert q.ready("a")
    before = service.state()
    q.window.deep.click()
    assert pump(lambda: "last one" in q.window.title.text()) and service.papers["a"]["status"] == "not_started" and service.order == ["b", "c", "a"]
    q.window.undo.button.click()
    assert q.ready("a") and service.state() == before


def test_abstracts_come_from_arxiv_only_after_the_reader_said_so(quick, pump):
    q, service = quick
    q.window.later.click()
    assert q.ready("b") and "not opened this paper" in shown(q) and q.asked == []
    press(q, "Get abstracts")
    assert pump(lambda: "About robots." in shown(q)) and q.asked == [{"id_list": "2401.00001", "max_results": "1"}]
    q.window.later.click()
    assert q.ready("c") and len(q.asked) == 1                              # it has no arXiv id
    q.window.later.click()
    assert not q.window.isVisible()                                         # nothing was decided: nothing to say


def test_a_failure_changes_nothing_on_the_screen(quick, pump):
    q, service = quick
    service.fail = True
    q.window.let_go.click()
    assert pump(lambda: "Not saved: Broken." in q.window.status.text()) and q.window.paper["id"] == "a" and q.window.let_go.isEnabled()


def test_a_finished_paper_cannot_be_let_go(quick, pump):
    q, service = quick
    service.papers["a"]["status"] = "read"
    q.start([service.papers["a"]])
    assert pump(lambda: q.window.deep.isEnabled()) and not q.window.let_go.isEnabled()


def test_what_arxiv_says_can_be_missing_or_broken():
    say = lambda text, code=200: httpx.MockTransport(lambda r: httpx.Response(code, text=text))  # noqa: E731
    for transport in (say("<feed/>"), say("no xml"), say("", 503), say('<!DOCTYPE x [<!ENTITY a "b">]><feed/>')):
        with pytest.raises(DownloadError):
            arxiv_abstract("2401.00001", transport)


def test_a_pass_begins_at_the_selected_paper(qapp):
    w, papers = ResearchWindow(), [paper("a", "A"), paper("b", "B"), paper("c", "C")]
    w.set_data(papers, [], [{"paper": p, "recommended_rank": 1, "read_first": []} for p in papers], [], progress())
    asked = []
    w.quick_pass_requested.connect(lambda ids: asked.append([p["id"] for p in ids]))
    w.queue_table.selectRow(1)
    w.quick.click()
    assert asked == [["b", "c"]]


@pytest.mark.parametrize("size, beside", [((300, 280), True), ((900, 300), False)])
def test_a_figure_stands_beside_the_points_unless_it_is_too_wide(quick, qapp, pump, size, beside):
    q, _ = quick
    picture, data = QPixmap(*size), QBuffer()
    picture.fill()
    data.open(QBuffer.OpenModeFlag.WriteOnly)
    picture.save(data, "PNG")
    q.window.resize(1240, 780)
    q.window.show()
    q.window.set_page({"abstract": "A.", "conclusion": "C.", "figure": {"picture": base64.b64encode(bytes(data.data())).decode(), "caption": "The parts", "page": 2}}, None)
    qapp.processEvents()

    def place(text):
        label = next(x for x in q.window.page.widget().findChildren(QLabel) if x.text() == text)
        return label.mapTo(q.window, label.rect().topLeft())
    assert (place("The parts (page 2)").x() > place("A.").x() + 300) == beside and "The parts" in shown(q)
