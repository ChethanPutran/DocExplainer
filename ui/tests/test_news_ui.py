"""The bell in the app (docs/design/d22-news.md): what is asked of whom, and what the reader sees."""
import json
from types import SimpleNamespace

import httpx
import pytest
from PySide6.QtWidgets import QLabel, QPushButton

from doc_explainer_ui.config import UIConfig
from doc_explainer_ui.gui.managers import news as desk_module
from doc_explainer_ui.gui.managers.news import NewsDesk
from doc_explainer_ui.gui.utils.news_feed import NothingFound, fetch
from doc_explainer_ui.gui.widgets.common.toolbar import MainToolbar
from doc_explainer_ui.gui.windows.news_window import NewsWindow, days_text, growth_text, week_text
from test_service_actions import make_wm

DUE = {"start": "2026-12-14", "end": "2026-12-20", "days": ["2026-12-14", "2026-12-15"], "before": [{"start": "2026-12-07", "end": "2026-12-13"}, {"start": "2026-11-30", "end": "2026-12-06"}],
       "areas": [{"id": "arch", "name": "Architectures", "search": '"state space" OR mamba'}, {"id": "phys", "name": "Physical AI", "search": "robot"}]}
PAPER = {"arxiv_id": "2612.00001", "title": "Agent <b>teams</b>", "abstract": "", "votes": 9, "comments": 1, "why": "Teams without a leader.", "paper_id": "", "near_title": ""}
ISSUE = {"id": "i", "start": "2026-12-14", "end": "2026-12-20", "read": False, "created_at": 1.0, "missing": [], "discussed": {**PAPER, "abstract": "In their words."},
         "close": [{**PAPER, "arxiv_id": "2612.00002", "title": "Mine", "paper_id": "p", "near_title": "Mamba"}], "summary": [{"text": "Agents <work>.", "papers": ["2612.00001"]}],
         "summary_state": "written", "titles": {"2612.00001": "Agent teams"}, "week": {"minutes": 75, "finished": ["S4"], "placed": 2},
         "growth": [{"area_id": "arch", "name": "Architectures", "new": 60, "usual": 25, "trend": "more"}, {"area_id": "phys", "name": "Physical AI", "new": None, "usual": None, "trend": ""}]}


class Public:
    """Hugging Face and arXiv."""

    def __init__(self, papers=200, counts=200):
        self.asked, self.papers, self.counts = [], papers, counts

    def __call__(self, request):
        self.asked.append(request)
        if request.url.host == "huggingface.co":
            return httpx.Response(self.papers, json=[{"numComments": 3, "paper": {"id": "2612.00001", "title": "Agent\n teams", "summary": "About\nteams", "upvotes": 9}}])
        return httpx.Response(self.counts, text='<opensearch:totalResults xmlns:x="y">42</opensearch:totalResults>')

    def hosts(self):
        return [r.url.host for r in self.asked]


def test_only_days_and_search_words_leave_the_computer(qapp):
    public, waits = Public(), []
    papers, counts = fetch(DUE, waits.append, httpx.MockTransport(public))
    assert papers[0] == {"arxiv_id": "2612.00001", "title": "Agent teams", "abstract": "About teams", "votes": 9, "comments": 3} and len(papers) == 2
    assert counts == [{"area_id": "arch", "new": 42, "before": 42}, {"area_id": "phys", "new": 42, "before": 42}]
    assert public.hosts() == ["huggingface.co"] * 2 + ["export.arxiv.org"] * 4 and waits == [3.0] * 4                  # three seconds, as arXiv asks
    assert [dict(r.url.params) for r in public.asked[:2]] == [{"date": "2026-12-14", "limit": "100"}, {"date": "2026-12-15", "limit": "100"}]
    query = public.asked[3].url.params["search_query"]
    assert query.startswith('("state space" OR mamba) AND (cat:cs.*') and "[202612070000 TO 202612132359] OR submittedDate:[202611300000" in query


def test_a_service_that_does_not_answer_is_named_and_not_asked_on_and_on(qapp):
    public = Public(counts=503)
    papers, counts = fetch(DUE, lambda s: None, httpx.MockTransport(public))
    assert papers and counts == [] and public.hosts().count("export.arxiv.org") == 3                                   # one request, asked three times
    papers, counts = fetch(DUE, lambda s: None, httpx.MockTransport(Public(papers=500)))
    assert papers is None and counts[0]["new"] == 42
    with pytest.raises(NothingFound):
        fetch(DUE, lambda s: None, httpx.MockTransport(Public(500, 500)))


# ----------------------------------------------------------------------------- the window
def shown(w):
    return " | ".join(label.text() for label in w.page.widget().findChildren(QLabel))


def test_an_issue_in_words(qapp):
    w, seen = NewsWindow(), []
    assert "Nothing yet" in shown(w)
    w.shown.connect(seen.append)
    w.set_news({"issues": [ISSUE], "unread": 1, "due": None, "next_paper": {"id": "n", "title": "Next one"}})
    text = shown(w)
    for part in ("14 to 20 December 2026", "Agents &lt;work&gt;.", "Agent <b>teams</b>", "Teams without a leader.", "Close to “Mamba”", "60 new papers, more than usual (25)", "arXiv did not answer",
                 "1 h 15 min of reading, finished “S4”, 2 placed", "Next one", "attention, not quality"):
        assert part in text, part
    assert seen == []                                       # it is not on the screen
    w.show()
    assert seen == ["i"] and w.make.isHidden() and w.write.isHidden()
    adds = [b for b in w.page.widget().findChildren(QPushButton) if b.text() in ("Add to my papers", "In your papers")]
    assert [b.isEnabled() for b in adds] == [True, False]
    own = [b for b in w.page.widget().findChildren(QPushButton) if b.text() == "Abstract" and not b.isHidden()]
    words = next(label for label in w.page.widget().findChildren(QLabel) if label.text() == "In their words.")
    assert len(own) == 1 and words.isHidden()               # the second paper has none
    own[0].click()
    assert words.isVisible()
    w.set_news({"issues": [{**ISSUE, "read": True, "summary_state": "missing", "missing": ["papers"], "discussed": None}], "unread": 0, "due": DUE, "next_paper": None})
    assert seen == ["i"] and not w.write.isHidden() and not w.make.isHidden() and "Hugging Face did not answer" in shown(w)


def test_the_issue_stands_beside_the_numbers_of_the_field(qapp):
    w = NewsWindow()
    w.set_news({"issues": [ISSUE, {**ISSUE, "id": "j", "read": True}], "unread": 1, "due": None, "next_paper": None})
    w.resize(1200, 700)
    w.show()
    qapp.processEvents()
    assert [w.list.item(i).text().split("\n")[1] for i in range(2)] == ["New", "Read"]

    def left(text):
        label = next(x for x in w.page.widget().findChildren(QLabel) if x.text() == text)
        return label.mapTo(w, label.rect().topLeft()).x()
    assert left("Your days") == left("New papers in your areas") > left("Most discussed") + 300
    w.set_status("Asking arXiv...", True)
    assert w.status.isVisible() and not w.delete.isEnabled()
    w.set_status("")
    assert w.status.isHidden()


def test_words_for_days_growth_and_the_week():
    assert days_text("2026-11-30", "2026-12-06") == "30 November to 6 December 2026" and days_text("2026-12-28", "2027-01-03") == "28 December 2026 to 3 January 2027"
    assert growth_text({"new": 1, "usual": 1, "trend": "same"}) == "1 new paper, about as many as usual (1)" and growth_text({"new": 5, "usual": None, "trend": ""}) == "5 new papers"
    assert week_text({"minutes": 5, "finished": [], "placed": 0}) == "5 min of reading, no paper finished, 0 placed on the map."


# ----------------------------------------------------------------------------- the desk
class Service:
    def __init__(self, due=DUE):
        self.due, self.issues, self.calls, self.fail = due, [], [], False

    def __call__(self, request):
        path, body = request.url.path.removeprefix("/v1/"), json.loads(request.content or b"{}")
        self.calls.append((request.method, path, body))
        if path == "news" and request.method == "GET":
            return httpx.Response(200, json={"issues": self.issues, "unread": sum(not i["read"] for i in self.issues), "due": self.due, "next_paper": None})
        if path == "news":
            if self.fail:
                return httpx.Response(502, json={"error": {"code": "internal_error", "message": "Broken."}})
            self.issues, self.due = [dict(ISSUE)], None
        if request.method == "PATCH":
            self.issues[0]["read"] = body["read"]
        if request.method == "DELETE":
            self.issues = []
            return httpx.Response(204)
        return httpx.Response(200, json=ISSUE)

    def did(self, method):
        return [c for c in self.calls if c[0] == method]


@pytest.fixture
def desk(tmp_path, qapp, monkeypatch):
    service, public = Service(), Public()
    wm, _ = make_wm(service, tmp_path)
    counts = []
    wm.main_window = SimpleNamespace(toolbar=SimpleNamespace(set_news_count=counts.append), open_link=lambda link: counts.append(link))
    real = desk_module.fetch
    monkeypatch.setattr(desk_module, "fetch", lambda due, wait, transport: real(due, lambda s: wait(0), transport))
    d = NewsDesk(wm, httpx.MockTransport(public))
    d.numbers = counts
    return d, wm, service, public


def test_what_is_due_is_made_quietly_and_reading_it_clears_the_bell(desk, pump):
    d, wm, service, public = desk
    d.check()
    d.check()                                               # the timer, while the first is still working
    assert pump(lambda: d.numbers and d.numbers[-1] == 1)
    assert len(service.did("POST")) == 1 and service.did("POST")[0][2]["papers"][0]["title"] == "Agent teams" and d.window is None
    asked = len(public.asked)
    d.show()
    assert pump(lambda: d.numbers[-1] == 0) and len(public.asked) == asked and len(service.did("PATCH")) == 1
    d.window.delete.click()
    assert pump(lambda: d.window.issue() is None) and service.did("DELETE")


def test_switched_off_nothing_is_asked_unless_the_reader_says_so(desk, pump):
    d, wm, service, public = desk
    for off in ("off", False, None):                        # YAML reads a bare off as False
        wm.config.news.every = off
        d.check()
        assert pump(lambda: not wm._bg.active)
    d.show()
    assert pump(lambda: not d.window.make.isHidden()) and public.asked == [] and not service.did("POST")
    d.window.make.click()
    assert pump(lambda: d.window.issue() is not None) and public.asked and "client" not in d.window.status.text()


def test_a_failure_is_a_line_in_the_window_and_can_be_repeated(desk, pump):
    d, wm, service, public = desk
    public.papers = public.counts = 500
    d.show()
    assert pump(lambda: "Neither" in d.window.status.text()) and not service.did("POST") and d.window.make.isEnabled()
    public.papers = public.counts = 200
    d.window.make.click()
    assert pump(lambda: d.window.issue() is not None)


def test_a_paper_that_is_not_in_the_list_is_opened_by_its_link(desk, pump):
    d, wm, service, public = desk
    d._open(PAPER)
    assert d.numbers == ["2612.00001"] and service.calls == []


def test_the_setting_and_the_number_on_the_bell(qapp):
    assert UIConfig().news.every == "week"
    bar = MainToolbar()
    bar.set_news_count(2)
    assert bar.news_action.text() == "News (2)" and "2 new issues" in bar.news_action.toolTip()
    bar.set_news_count(0)
    assert bar.news_action.text() == "News"
