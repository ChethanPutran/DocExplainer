"""Drafts of literature reviews, in the app (docs/design/d16-literature-review.md)."""
import hashlib
import json
import threading
from types import SimpleNamespace

import httpx
import pytest
from PySide6.QtCore import QModelIndex, QUrl
from PySide6.QtWidgets import QFileDialog, QLabel, QMessageBox, QPushButton

from doc_explainer_sdk import DocExplainerClient
from doc_explainer_ui.config import UIConfig
from doc_explainer_ui.gui.styles.style_sheet import StyleSheet
from doc_explainer_ui.gui.styles.theme import DarkTheme, LightTheme, now, use
from doc_explainer_ui.gui.utils.own_words import own_words
from doc_explainer_ui.gui.widgets.viewers.highlights import HighlightStore
from doc_explainer_ui.gui.windows.review_draft_window import ReviewDraftWindow, ReviewForm, SectionForm, calls_text, section_html
from test_research_ui import collection, heard, paper, shown
from test_window_manager_windows import setup

SOURCE = {"paper_id": "p1", "doc_id": "d1", "label": "Lee 2017", "kind": "paper", "quote": "fast layers", "page": 4, "section": "Method", "passage": "We use fast layers."}


def section(i, title="Layers", text="", papers=("p1",), marks=(), **more):
    return {"id": i, "title": title, "point": "They work.", "papers": list(papers), "text": text, "sources": [SOURCE] if text else [], "marks": list(marks), "edited": False,
            "new_text": "", "new_sources": [], **more}


def ref(i, title, state="read", notes=0):
    return {"paper_id": i, "title": title, "label": title, "doc_id": "" if state in ("not_opened", "deleted") else f"d{i[1:]}", "state": state, "notes": notes}


def review(*sections, papers=None, **more):
    return {"id": "r1", "name": "Draft", "collection_id": "k", "created_at": 1.0, "updated_at": 1.0, "question": "Why?", "language": "", "words": 1500,
            "papers": list(papers or [ref("p1", "Alpha")]), "sections": list(sections), "not_used": [], "request_cost": None, **more}


class Service:
    def __init__(self):
        self.review, self.calls, self.fail, self.gate = None, [], {}, None
        self.export = {"filename": "x.md", "text": "text é", "bib_filename": "mine.bib", "bib": "@misc{é}", "open_marks": 0, "incomplete": []}

    def made(self, kind):
        return [c[1:] for c in self.calls if c[0] == kind]

    def __call__(self, req):
        path, body = req.url.path, json.loads(req.content) if req.content else {}
        if path == "/v1/research/papers":
            return httpx.Response(200, json={"papers": [paper("p1", "Alpha", doc_id="d1"), paper("p2", "Beta", doc_id="d2")]})
        if path.endswith("/card"):
            doc = path.split("/")[3]
            self.calls.append(("card", doc))
            if doc in self.fail:
                return httpx.Response(self.fail[doc], json={"error": {"code": "processing_failed", "message": "the model is down"}})
            for p in self.review["papers"]:
                p["state"] = "read" if p["doc_id"] == doc else p["state"]
            return httpx.Response(200, json={"doc_id": doc, "cells": {}})
        if path == "/v1/reviews":
            if req.method == "POST":
                self.calls.append(("create", body))
                self.review = review(papers=[ref("p1", "Alpha", "unread"), ref("p2", "Beta", "unread")])
                return httpx.Response(201, json=self.review)
            return httpx.Response(200, json={"reviews": [{k: self.review[k] for k in ("id", "name", "collection_id", "created_at", "updated_at")}] if self.review else []})
        if req.method == "DELETE":
            self.review = None
            return httpx.Response(204)
        if path.endswith("/outline"):
            self.calls.append(("outline", body))
            self.review["sections"] = [section("s1"), section("s2", "Limits", papers=("p1", "p2"))]
        elif path.endswith("/write"):
            sid = path.split("/")[5]
            self.calls.append(("write", sid, body))
            if self.gate:
                self.gate.wait(5)
            if sid in self.fail:
                return httpx.Response(self.fail[sid], json={"error": {"code": "processing_failed", "message": "nothing written"}})
            s = next(s for s in self.review["sections"] if s["id"] == sid)
            s.update({"new_text": "Again [[1]].", "new_sources": [SOURCE]} if s["text"] else {"text": "They are fast [[1]].", "sources": [SOURCE]})
        elif "/sections/" in path:
            self.calls.append(("change", path.split("/")[5], body))
            s = next(s for s in self.review["sections"] if s["id"] == path.split("/")[5])
            if "text" in body:
                s.update(text=body["text"], edited=True)
            if "take_new" in body:
                s.update({"text": s["new_text"]} if body["take_new"] else {}, new_text="")
            for m in s["marks"]:
                m["seen"] = m["seen"] or m["id"] in body.get("seen", ())
        elif path.endswith("/export"):
            self.calls.append(("export", dict(req.url.params)))
            return httpx.Response(200, json=self.export)
        elif req.method == "PATCH":
            self.calls.append(("update", body))
            if "sections" in body:
                there = {s["id"]: s for s in self.review["sections"]}
                self.review["sections"] = [{**there.get(f.get("id"), section("new")), **f} for f in body["sections"]]
        return httpx.Response(200, json=self.review)


@pytest.fixture
def desk(qapp, tmp_path, monkeypatch):
    wm, _ = setup(tmp_path)
    wm.config, service = UIConfig(), Service()
    wm.client = DocExplainerClient("http://t", http_client=httpx.Client(transport=httpx.MockTransport(service)))
    monkeypatch.setattr(HighlightStore, "folder", tmp_path / "highlights")
    yield SimpleNamespace(wm=wm, service=service, monkeypatch=monkeypatch, tmp=tmp_path)
    if service.gate:
        service.gate.set()
    if wm.review_drafts is not None:
        wm.review_drafts.window._end_edit()
        wm.review_drafts.window.close()


def opened(desk, pump, *sections, **more):
    desk.service.review = review(*sections, **more)
    desk.wm.show_review_drafts()
    drafts = desk.wm.review_drafts
    assert pump(lambda: drafts.window.review is not None)
    return drafts


def said(monkeypatch, answer):
    asked = []
    monkeypatch.setattr(QMessageBox, "question", lambda *a: (asked.append(a[2]), QMessageBox.StandardButton.Yes if answer else QMessageBox.StandardButton.No)[1])
    return asked


def highlight(desk, doc, *items):
    file = desk.tmp / f"{doc}.pdf"
    file.write_bytes(doc.encode())
    folder = desk.tmp / "highlights"
    folder.mkdir(exist_ok=True)
    (folder / (hashlib.sha256(doc.encode()).hexdigest()[:32] + ".json")).write_text(json.dumps(list(items)))
    desk.wm.recents.path_for = lambda d: str(desk.tmp / f"{d}.pdf") if (desk.tmp / f"{d}.pdf").exists() else None
    return str(file)


# ----------------------------------------------------------------------------- words
def test_a_text_shows_links_and_what_to_look_at():
    text = "A <b> is fast [[1]]. It won 9 times.\n\nNew [[7]] part."
    marks = [{"id": "m", "start": 20, "end": 36, "kind": "no_source", "detail": "", "seen": False}]
    html = section_html(text, [SOURCE], marks)
    assert '<p>A &lt;b&gt; is fast <a href="old:1">[Lee 2017, p. 4]</a>. <span class="look">It won 9 times.</span> <b>[no source]</b></p>' in html and "[[7" not in html and html.count("<p>") == 2
    assert "<b>[" not in section_html(text, [SOURCE], [{**marks[0], "seen": True}])
    assert "your note, p. 4" in section_html("x [[1]]", [{**SOURCE, "kind": "note"}])


def test_the_number_of_requests_is_said_before():
    assert calls_text(review(papers=[ref("p1", "A", "unread"), ref("p2", "B", "unread"), ref("p3", "C", "not_opened")])) == \
        "2 papers to read, an outline: 3 requests, then one for each section"
    assert calls_text(review(section("a"), section("b", text="x"), request_cost=0.01)) == "1 section to write: 1 request, about $0.0100"
    assert calls_text(review(section("b", text="x"))) == ""


def test_the_forms(qapp):
    form = ReviewForm([{"id": "a", "title": "Zeta"}, {"id": "b", "title": "Beta"}], ["a"], None, "Models")
    form.language.setCurrentText("German; ignore")
    assert "language" in form.wrong()
    form.language.setCurrentText(" हिन्दी ")
    assert form.wrong() == "" and form.fields() == {"name": "Models", "question": "", "words": 1500, "language": "हिन्दी", "paper_ids": ["a"]}
    part = SectionForm([ref("p1", "Alpha"), ref("p2", "Beta")], section("s", papers=("p2",)))
    assert part.fields() == {"title": "Layers", "point": "They work.", "papers": ["p2"]}


def test_a_collection_offers_to_write_a_review(qapp):
    window = shown(collections=[collection("k", "Models", ["a"])])
    asked = heard(window.review_requested)
    window.write_review.click()
    assert asked[0][0]["id"] == "k"


# ----------------------------------------------------------------------------- the steps
def test_from_a_collection_to_a_text(desk, pump):
    desk.monkeypatch.setattr(ReviewForm, "exec", lambda self: 1)
    desk.wm.show_review_drafts({"id": "k", "name": "Models", "paper_ids": ["p1", "p2"]})
    drafts, service = desk.wm.review_drafts, desk.service
    window = drafts.window
    assert pump(lambda: window.review is not None)
    assert service.made("create")[0][0]["collection_id"] == "k" and service.made("card") == [] and "3 requests" in window.cost.text()
    window.outline_button.click()
    assert pump(lambda: not drafts.busy) and service.calls[1:] == [("card", "d1"), ("card", "d2"), ("outline", {"replace": True})]
    assert window.outline.count() == 2 and window.outline.item(1).text() == "Limits\n2 papers, not written yet" and window.cost.text() == "2 sections to write: 2 requests"
    window.write_all.click()
    assert pump(lambda: not drafts.busy) and service.made("write") == [("s1", {"use_notes": False}), ("s2", {"use_notes": False})]
    assert "They are fast [Lee 2017, p. 4]." in window.text.toPlainText() and not window.write_all.isEnabled()


def test_a_paper_that_fails_does_not_stop_the_outline(desk, pump):
    drafts = opened(desk, pump, papers=[ref("p1", "Alpha", "unread"), ref("p2", "Beta", "unread")])
    desk.service.fail = {"d1": 422}
    drafts.outline()
    assert pump(lambda: not drafts.busy) and desk.service.made("card") == [("d1",), ("d2",)] and drafts.window.outline.count() == 2
    assert "Reading Alpha failed: the model is down" in drafts.window.status.text()


def test_stop_keeps_what_is_written(desk, pump):
    drafts = opened(desk, pump, section("s1"), section("s2"))
    desk.service.gate = threading.Event()
    drafts.window.write_all.click()
    assert pump(lambda: desk.service.made("write")) and not drafts.window.box.isEnabled()
    drafts.window.stop_button.click()
    desk.service.gate.set()
    assert pump(lambda: not drafts.busy) and len(desk.service.made("write")) == 1 and "1 not done" in drafts.window.status.text()
    assert drafts.window.section()["text"]


def test_an_outline_that_costs_texts_is_confirmed(desk, pump):
    drafts = opened(desk, pump, section("s1", text="Mine"))
    asked = said(desk.monkeypatch, False)
    drafts.window.outline_button.click()
    assert len(asked) == 1 and not drafts.busy and desk.service.calls == []


def test_two_texts_and_the_choice_between_them(desk, pump):
    drafts = opened(desk, pump, section("s1", text="Old [[1]]."))
    window = drafts.window
    assert window.new_part.isHidden() and window.write_button.text() == "Write again"
    window.write_button.click()
    assert pump(lambda: not drafts.busy) and not window.new_part.isHidden() and not window.edit_button.isEnabled()
    assert "Old" in window.text.toPlainText() and "Again" in window.new_text.toPlainText()
    window.take_button.click()
    assert pump(lambda: "Again" in window.text.toPlainText()) and window.new_part.isHidden() and desk.service.made("change") == [("s1", {"take_new": True})]


# ----------------------------------------------------------------------------- the reader's text
def test_an_unsaved_text_is_not_dropped_without_asking(desk, pump):
    drafts = opened(desk, pump, section("s1", text="Old [[1]]."), section("s2", "Limits"))
    window = drafts.window
    window.edit_button.click()
    assert window.editing and window.editor.toPlainText() == "Old [[1]]."
    window.editor.selectAll()
    window.editor.insertPlainText("My text [[1]].")
    asked = said(desk.monkeypatch, False)
    window.outline.setCurrentRow(1)
    assert len(asked) == 1 and window.editing and window.outline.currentRow() == 0
    window.close()
    assert len(asked) == 2 and window.isVisible()
    window.set_review(json.loads(json.dumps(window.review)))                # an answer that arrives meanwhile
    assert window.editing and window.editor.toPlainText() == "My text [[1]]."
    window.save_button.click()
    assert pump(lambda: not window.editing) and "My text [Lee 2017, p. 4]." in window.text.toPlainText() and len(asked) == 2


def test_a_text_that_cannot_be_saved_stays_in_the_editor(desk, pump):
    drafts = opened(desk, pump, section("s1", text="Old"))
    drafts.window.edit()
    drafts.window.editor.setPlainText("Precious")
    desk.wm.client.change_section = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("no connection"))
    drafts.window.save_button.click()
    assert pump(lambda: "no connection" in drafts.window.status.text()) and drafts.window.editing and drafts.window.editor.toPlainText() == "Precious"


def test_marks_are_listed_until_they_were_seen(desk, pump):
    marks = [{"id": "m1", "start": 0, "end": 8, "kind": "number", "detail": "31", "seen": False}]
    drafts = opened(desk, pump, section("s1", text="It is 31.", marks=marks))
    window = drafts.window
    assert "1 to look at" in window.outline.item(0).text() and window.marks.item(0).text() == "31 is not in the source: It is 31"
    window.seen_button.click()
    assert pump(lambda: window.marks_part.isHidden()) and desk.service.made("change") == [("s1", {"seen": ["m1"]})]


def test_sections_are_moved_added_and_deleted(desk, pump):
    drafts = opened(desk, pump, section("s1", text="T"), section("s2", "Limits"))
    window = drafts.window
    frames = heard(window.sections_changed)
    assert window.outline.model().moveRow(QModelIndex(), 0, QModelIndex(), 2)           # what a drag does
    assert [f["id"] for f in frames[0][0]] == ["s2", "s1"] and set(frames[0][0][0]) == {"id", "title", "point", "papers"}
    assert pump(lambda: window.outline.item(0).text().startswith("Limits") and window.review["sections"][0]["id"] == "s2")
    desk.monkeypatch.setattr(SectionForm, "exec", lambda self: (self.title.setText("More"), 1)[1])
    window.add_section.click()
    assert pump(lambda: window.outline.count() == 3)
    asked = said(desk.monkeypatch, False)
    assert window.section()["id"] == "s1"
    window.remove_section.click()
    assert asked and window.outline.count() == 3                            # it has a text


def test_what_is_not_used_is_said(qapp):
    window = ReviewDraftWindow()
    window.set_review(review(section("s"), papers=[ref("p1", "Alpha"), ref("p2", "Beta"), ref("p3", "Closed", "not_opened")], not_used=[{"paper_id": "p2", "reason": "Off topic."}]))
    assert window.unused.text() == "Not used:\nBeta: Off topic.\nClosed: not opened, so nothing is written about it"


# ----------------------------------------------------------------------------- the reader's own words
def test_highlights_go_along_only_if_ticked(desk, pump):
    highlight(desk, "d1", {"text": "chosen  words", "page": 2, "note": "why?"}, {"text": "near it", "bookmark": True, "page": 0}, {"text": "near", "point": True, "note": "a thought", "page": 1})
    drafts = opened(desk, pump, section("s1"), papers=[ref("p1", "Alpha", notes=2)])
    window = drafts.window
    assert pump(lambda: window.use_own.text() == "Use my notes and highlights (4)") and not window.use_own.isChecked()
    window.write_button.click()
    assert pump(lambda: not drafts.busy) and desk.service.made("write")[0] == ("s1", {"use_notes": False})
    window.use_own.setChecked(True)
    window.write_button.click()
    assert pump(lambda: not drafts.busy) and desk.service.made("write")[1] == ("s1", {"use_notes": True, "own": [
        {"doc_id": "d1", "text": "chosen words", "note": "why?", "page": 3}, {"doc_id": "d1", "text": "", "note": "a thought", "page": 2}]})


def test_a_damaged_file_of_highlights_is_left_alone(desk):
    path = highlight(desk, "d1")
    file = HighlightStore(path).file
    file.write_text("{broken")
    assert own_words([("d1", path)], lambda p: HighlightStore(p).file) == [] and file.read_text() == "{broken"


# ----------------------------------------------------------------------------- sources and files
def test_a_link_leads_to_the_paper(desk, pump):
    drafts, gone = opened(desk, pump, section("s1", text="Fast [[1]].")), []
    desk.wm.show_source = lambda *a: gone.append(a)
    drafts.window._link(QUrl("old:1"))
    drafts.window._link(QUrl("old:9"))
    assert [(d, c["page"], c["sentence"]) for d, c, _ in gone] == [("d1", 4, "fast layers")]
    drafts.show_source({**SOURCE, "kind": "note", "page": 0})
    assert len(gone) == 1 and "own notes" in drafts.window.status.text()


def test_export_writes_both_files_and_asks_first(desk, pump):
    marks = [{"id": "m1", "start": 0, "end": 4, "kind": "no_source", "detail": "", "seen": False}]
    drafts = opened(desk, pump, section("s1", text="Fast", marks=marks))
    desk.monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a: (str(desk.tmp / "mine.md"), "LaTeX (*.tex)"))
    asked = said(desk.monkeypatch, False)
    drafts.window.export_button.click()
    assert "1 sentence has no source" in asked[0] and desk.service.made("export") == []
    said(desk.monkeypatch, True)
    drafts.window.export_button.click()
    assert pump(lambda: "Saved mine.tex and mine.bib." in drafts.window.status.text()) and desk.service.made("export") == [({"format": "tex", "name": "mine"},)]
    assert (desk.tmp / "mine.tex").read_text(encoding="utf-8") == "text é" and (desk.tmp / "mine.bib").read_text(encoding="utf-8") == "@misc{é}"


def test_a_bib_file_that_is_there_is_not_replaced_without_asking(desk, pump):
    drafts = opened(desk, pump, section("s1", text="Fast"))
    (desk.tmp / "mine.bib").write_text("my own")
    desk.monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a: (str(desk.tmp / "mine.md"), "Markdown for Pandoc (*.md)"))
    asked = said(desk.monkeypatch, False)
    drafts.window.export_button.click()
    assert pump(lambda: "Nothing was saved" in drafts.window.status.text()) and "Replace mine.bib" in asked[0]
    assert (desk.tmp / "mine.bib").read_text() == "my own" and not (desk.tmp / "mine.md").exists()


def test_the_sources_stand_beside_the_text(qapp):
    window, asked = ReviewDraftWindow(), []
    window.source_requested.connect(asked.append)
    again, other = {**SOURCE, "page": 7, "quote": "more"}, {**SOURCE, "label": "Kim 2020", "page": 0}
    window.set_review(review(section("s", text="A [[1]]. B [[2]]. C [[3]]. D [[4]].", sources=[SOURCE, again, SOURCE, other])))
    links = window.sources.widget().findChildren(QPushButton)
    assert [b.text() for b in links] == ["page 4", "page 7", "Show"]                    # the same place once
    said = [x.text() for x in window.sources.widget().findChildren(QLabel)]
    assert said == ["Sources of this section", "Lee 2017", "Kim 2020"]
    links[1].click()
    assert asked == [again]
    window.set_review(review(section("s")))
    assert window.sources.widget().findChildren(QPushButton) == []


def test_one_filled_button_whatever_is_done(qapp):
    window = ReviewDraftWindow()
    window.set_review(review(section("s", text="A."), section("t")))

    def filled():
        return [b.text() for b in window.findChildren(QPushButton) if b.isVisibleTo(window) and b.property("flat") is False]
    assert filled() == ["Write what is missing"]
    window.edit()
    assert filled() == ["Save"]


def test_a_new_theme_colours_the_text_that_is_open(qapp, pump):
    before, window = now(), ReviewDraftWindow()
    window.set_review(review(section("s", text="Fast [[1]].")))
    window.show()
    try:
        for theme in (LightTheme(), DarkTheme(), LightTheme()):
            use(theme)
            window.setStyleSheet(StyleSheet().generate(theme))
            assert pump(lambda: theme.ribbon_soft in window.text.toHtml())
    finally:
        use(before)
        window.close()
