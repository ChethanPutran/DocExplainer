"""Definitions on hover (docs/design/d18-hover-definitions.md)."""
import math
from types import SimpleNamespace

import fitz
import httpx
import pytest
from PySide6.QtCore import QPoint, QRect, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QMainWindow

from doc_explainer_ui.gui.factories.viewer_factory import ViewerFactory
from doc_explainer_ui.gui.managers.viewer_lifecycle import TabHandle
from doc_explainer_ui.gui.managers.window_manager import NO_GRAPH
from doc_explainer_ui.gui.models.signals import UISignals
from doc_explainer_ui.gui.utils.terms import Match, Terms, seen_to, words_around
from doc_explainer_ui.gui.widgets.viewers.term_hover import ShowTermsKey, TermHover, describe, standing
from test_service_actions import make_wm


def term(name, *aliases, **more):
    return {"name": name, "aliases": list(aliases), "definition": f"What {name} is.", "introduced": None, "defined": None, "p_known": 0.2,
            "evidence": 0, "carried_from": None, **more}


TERMS = Terms([term("gradient"), term("stochastic gradient descent", "SGD"), term("AI"), term("attention mask", "mask"), term("self-attention"),
               term("query"), term("batch normalization (BN)")])


@pytest.mark.parametrize("text,word,expected", [
    ("We use stochastic gradient descent here", "gradient", "stochastic gradient descent"),
    ("The gradient is large", "gradient", "gradient"), ("The gradients' size", "gradients'", "gradient"), ("two queries at once", "queries", "query"),
    ("with SGD.", "SGD.", "stochastic gradient descent"), ("an (attention mask),", "mask),", "attention mask"),
    ("the mask's size", "mask's", "attention mask"), ("Self-attention is", "Self-attention", "self-attention"), ("self attention is", "self", "self-attention"),
    ("a sto- chastic gradient descent step", "sto-", "stochastic gradient descent"), ("a sto- chastic gradient descent step", "descent", "stochastic gradient descent"),
    ("by self- attention of", "attention", "self-attention"), ("batch normalization", "batch", "batch normalization (BN)"),
    ("of AI.", "AI.", "AI"), ("the ai", "ai", None), ("a descent", "descent", None), ("Attention. Masks are", "Attention.", None),
    ("the attention (mask", "(mask", "attention mask"), ("nothing here", "here", None)])
def test_the_longest_term_around_the_word_is_found(text, word, expected):
    words = text.split()
    match = TERMS.at(words, words.index(word))
    assert (match.term["name"] if match else None) == expected


def test_it_says_which_words_the_term_is():
    words = "We use stochastic gradient de- scent and a mask".split()
    assert TERMS.at(words, 3)[1:] == (2, 5) and [m[1:] for m in TERMS.all_in(words)] == [(2, 5), (8, 8)]
    assert isinstance(TERMS.all_in(words)[0], Match) and Terms([]).at(words, 0) is None and not Terms([])


def test_a_name_wins_over_an_alias_and_a_selection_has_to_be_the_term():
    assert Terms([term("network", "model"), term("model")]).at(["model"], 0).term["name"] == "model"
    assert TERMS.named(" Attention  Masks ")["name"] == "attention mask" and TERMS.named("an attention mask here") is None and TERMS.named("") is None


@pytest.mark.parametrize("before,word,after,expected", [("an ", "attention", " mask", "attention"), ("", "attention", "", "attention"), ("a self-", "att", "ention x", "self-attention")])
def test_a_text_cut_around_a_word_is_put_together(before, word, after, expected):
    words, index = words_around(before, word, after)
    assert words[index] == expected


# ----------------------------------------------------------------------------- the window
PLACED = Terms([term("attention mask", introduced={"page": 1, "section": "One", "passage": "An attention mask first."},
                     defined={"page": 2, "section": "Two", "passage": "It hides words."}), term("gradient")])


def pdf(path, *pages):
    document = fitz.open()
    for lines in pages:
        page = document.new_page()
        for n, line in enumerate(lines):
            page.insert_text((72, 100 + 14 * n), line, fontsize=11)
    document.save(str(path))
    return str(path)


@pytest.fixture
def opened(qapp, pump, tmp_path, request):
    made = []

    def make(kind="pdf"):
        if kind == "pdf":
            path = pdf(tmp_path / "a.pdf", ["We use an attention mask here and a gradi-", "ent, too."], ["Second page with a gradient."])
        else:
            path = tmp_path / f"a.{kind}"
            text = "We use an attention mask here \U0001d465 and a gradient, too."
            path.write_text(text if kind == "txt" else f"<h1>One</h1><p>{text.replace('mask', '<b>mask</b>')}</p>", encoding="utf-8")
        v = ViewerFactory.create_viewer(str(path), signals=UISignals())
        v.resize(800, 600)
        v.show()
        assert v.load(str(path))
        v.set_doc_id("d1")
        v.set_terms(PLACED)
        qapp.processEvents()
        made.append(v)
        return v
    yield make
    for v in made:
        v.clear()
        v.deleteLater()


def places(v, y=None):
    """word -> its rectangle on the screen, found by asking for every point of the page."""
    out = {}
    area = v.scroll_area.viewport() if hasattr(v, "scroll_area") else v._text_widget().viewport()
    for y in range(2, area.height(), 5):
        for x in range(2, area.width(), 4):
            v.words_at(area.mapToGlobal(QPoint(x, y)), lambda words, index=0, rect=None: words and out.setdefault(words[index], rect))
    return out


@pytest.mark.parametrize("kind", ["pdf", "txt", "html"])
def test_a_viewer_knows_the_word_that_is_exactly_under_the_pointer(opened, kind):
    v = opened(kind)
    found = places(v)
    assert "mask" in found and found["mask"].left() > found["attention"].right() - 2 and found["mask"].width() < 80
    got = []
    v.words_at(found["mask"].center(), lambda *a: got.append(a))
    assert PLACED.at(*got[0][:2]).term["name"] == "attention mask"
    v.words_at(QPoint(found["We"].left() - 12, found["We"].center().y()), lambda *a: got.append(a))       # beside the text
    assert got[1] == (None,)


def test_a_word_broken_at_the_end_of_a_line_is_found_in_a_pdf(opened):
    v = opened()
    got = []
    v.words_at(places(v)["ent,"].center(), lambda *a: got.append(a))
    assert PLACED.at(*got[0][:2]).term["name"] == "gradient"


def test_the_words_of_a_locked_page_say_nothing(opened):
    v = opened()
    v.set_unlocked(1)
    v.go_to_page(1)
    v.scroll_area.verticalScrollBar().setValue(v.scroll_area.verticalScrollBar().maximum())
    assert "Second" not in places(v)


def rest(v, at):
    area = v.scroll_area.viewport() if hasattr(v, "scroll_area") else v._text_widget().viewport()
    surface = v._label(0) if hasattr(v, "scroll_area") else area
    QTest.mouseMove(surface, surface.mapFromGlobal(at))


def test_resting_on_a_term_opens_a_window_that_goes_away_with_the_pointer(opened, pump, monkeypatch):
    v = opened()
    found = places(v)
    pointer = [found["mask"].center()]
    monkeypatch.setattr(TermHover, "pointer", lambda self: pointer[0])
    rest(v, found["here"].center())
    rest(v, found["mask"].center())
    assert v.hover.window is None and pump(lambda: v.hover.window is not None, 3)
    window = v.hover.window
    text = window.label.text()
    assert "<b>attention mask</b> &middot; new" in text and "What attention mask is." in text and "Defined on page 2" in text and "Introduced on page 1" in text
    assert window.y() > found["mask"].bottom() and not window.isActiveWindow()
    pointer[0] = found["attention"].center()                                # the other word of the same term
    assert not pump(lambda: v.hover.window is not window, 0.5)
    pointer[0] = window.geometry().center()
    assert not pump(lambda: v.hover.window is not window, 0.4)
    pointer[0] = found["here"].center()
    assert pump(lambda: v.hover.window is None, 2)


@pytest.mark.parametrize("how", ["key", "scroll", "press", "hide"])
def test_the_window_is_never_in_the_way(opened, qapp, pump, monkeypatch, how):
    v = opened()
    v.activateWindow()
    v.setFocus()
    at = places(v)["mask"]
    monkeypatch.setattr(TermHover, "pointer", lambda self: at.center())
    v.hover.open(PLACED.named("attention mask"), at)
    if how == "key":
        QTest.keyClick(qapp.focusWidget(), Qt.Key.Key_A)
    elif how == "scroll":
        v.moved.emit()
    elif how == "press":
        QTest.mousePress(v._label(0), Qt.MouseButton.LeftButton, pos=v._label(0).mapFromGlobal(at.center()))
    else:
        v.hide()
        assert pump(lambda: v.hover.window is None, 2)
    assert v.hover.window is None
    QTest.mouseRelease(v._label(0), Qt.MouseButton.LeftButton)


def test_a_viewer_can_be_closed_while_the_window_is_open(opened, qapp, pump):
    v = opened()
    v.hover.open(PLACED.named("gradient"), QRect(10, 10, 20, 10))
    v.close()
    v.clear()
    v.deleteLater()
    del v
    assert not pump(lambda: False, 0.5)


def test_the_links_go_to_the_passage_and_ask_the_tutor(opened):
    v = opened()
    went, asked = [], []
    v.passage_requested.connect(went.append)
    v.signals.ask_requested.connect(lambda *a: asked.append(a))
    for what in ("defined", "introduced", "explain"):
        v.hover.open(PLACED.named("attention mask"), QRect(10, 10, 20, 10))
        v.hover.window.label.linkActivated.emit(what)
    assert [(w["page"], w["passage"]) for w in went] == [(2, "It hides words."), (1, "An attention mask first.")]
    assert asked[0][:2] == ("d1", "Explain attention mask") and v.hover.window is None


def test_nothing_is_made_up_and_carried_knowledge_is_named():
    text = describe(term("<x>", definition="", introduced={"page": None, "section": "One & two"}, p_known=0.9, carried_from={"title": "Other"}))
    assert "Introduced in \u201cOne &amp; two\u201d; the text gives no definition so far." in text and "known from Other" in text and "&lt;x&gt;" in text
    assert "href='defined'" not in text and [standing(term("a", p_known=p, evidence=e)) for p, e in ((0.8, 1), (0.4, 1), (0.4, 0))] == ["known", "learning", "new"]


def test_without_a_graph_the_reader_is_told_once(opened, pump):
    v = opened()
    v.set_terms(Terms([]), no_graph=True)
    hints, found = [], places(v)
    v.hint.connect(hints.append)
    for word in ("mask", "here", "We"):
        rest(v, found[word].center())
        pump(lambda: hints, 0.8)
    assert len(hints) == 1 and "knowledge graph" in hints[0] and v.hover.window is None
    v.set_terms(None)                                                       # switched off, or not known yet
    v.hover._told = False
    rest(v, found["here"].center())
    assert not pump(lambda: len(hints) > 1, 0.8)


@pytest.mark.parametrize("kind", ["pdf", "txt", "html"])
def test_the_terms_on_the_page_are_shown_for_as_long_as_the_key_is_held(opened, kind):
    v = opened(kind)
    v.show_terms(True)
    if kind == "pdf":
        assert len(v._shown_terms[0]) == 3                                  # two terms, one of them on two lines
    else:
        text = v._text_widget().toPlainText().encode("utf-16-le")
        assert [text[2 * t["start"]:2 * t["end"]].decode("utf-16-le") for t in v._shown_terms] == ["attention mask", "gradient,"]
    v.show_terms(False)
    assert not v._shown_terms


def test_alt_shows_the_terms_of_the_document_in_front(opened, pump, monkeypatch):
    alt = []
    monkeypatch.setattr(ShowTermsKey, "held", lambda self: bool(alt))
    window = QMainWindow()
    v = opened("txt")
    v.tab = TabHandle(v)
    window.setCentralWidget(v)
    window.show()
    window.activateWindow()
    assert QTest.qWaitForWindowActive(window)
    ShowTermsKey(window, lambda: v)
    alt.append(1)
    assert pump(lambda: v._shown_terms, 2)
    alt.clear()
    assert pump(lambda: not v._shown_terms, 2)
    window.takeCentralWidget()
    window.close()


def test_a_selected_term_can_be_looked_up_in_the_menu(opened):
    v = opened("txt")
    v.text_edit.find("attention mask")
    menu = v._build_menu(QPoint(5, 5))
    next(a for a in menu.actions() if a.text() == "What is this?").trigger()
    assert v.hover.window.term["name"] == "attention mask"
    v.hover.stop()
    v.text_edit.find("too")
    assert "What is this?" not in [a.text() for a in v._build_menu(QPoint(5, 5)).actions()]


# ----------------------------------------------------------------------------- fetching the terms
def fetching(tmp_path, viewer, knowledge="ready"):
    asked = []

    def service(req):
        asked.append((req.url.path.rsplit("/", 1)[-1], req.url.params.get("upto")))
        if req.url.path.endswith("/structure"):
            return httpx.Response(200, json={"doc_id": "d1", "title": "A", "format": "pdf", "pages": 3, "sections": [
                {"id": f"s{n}", "ordinal": 10 * n, "title": f"Part {n}", "depth": 1, "parent_id": None, "page_start": n, "page_end": n} for n in (1, 2, 3)]})
        if req.url.path.endswith("/terms"):
            return httpx.Response(200, json={"terms": [{"name": "gradient", "p_known": 0.2}]})
        return httpx.Response(404)
    wm, _ = make_wm(service, tmp_path)
    wm.main_window = SimpleNamespace(viewer_for=lambda d: viewer)
    wm._terms["d1"] = None if knowledge == "ready" else NO_GRAPH
    return wm, asked


def fake_viewer(page=1):
    v = SimpleNamespace(terms=None, page=page, page_count=lambda: 3, no_graph=False)
    v.get_current_page = lambda: v.page
    v.set_terms = lambda terms, no_graph=False: (setattr(v, "terms", terms), setattr(v, "no_graph", no_graph))
    return v


def test_terms_are_fetched_once_and_again_only_when_the_reader_comes_further(qapp, pump, tmp_path):
    v = fake_viewer()
    wm, asked = fetching(tmp_path, v)
    for _ in range(3):
        wm.keep_terms("d1")
    assert pump(lambda: v.terms) and asked == [("structure", None), ("terms", "19")]
    v.page = 2
    wm.keep_terms("d1")
    assert pump(lambda: len(asked) == 3 and not wm._fetching_terms) and asked[-1] == ("terms", "29")
    v.page = 1                                                              # back: what was seen stays seen
    wm.keep_terms("d1")
    wm._terms["d1"] = None                                                  # after a quiz
    wm.keep_terms("d1")
    assert pump(lambda: len(asked) == 4 and not wm._fetching_terms) and asked[-1] == ("terms", "29")
    v.page = 3
    wm.keep_terms("d1")
    assert pump(lambda: len(asked) == 5 and not wm._fetching_terms) and asked[-1] == ("terms", None)
    v.terms = None                                                          # the viewer was put away and built again
    wm.keep_terms("d1")
    assert v.terms and len(asked) == 5


def test_after_a_failure_the_service_is_left_alone_for_a_while(qapp, pump, tmp_path):
    v, asked = fake_viewer(), []
    wm, _ = fetching(tmp_path, v)
    wm.client = make_wm(lambda req: asked.append(req.url.path) or httpx.Response(404, json={"detail": "Not Found"}), tmp_path)[0].client   # an older service
    wm.TERMS_RETRY = 0.5
    wm.keep_terms("d1")
    assert pump(lambda: len(asked) == 1)
    assert not pump(lambda: wm.keep_terms("d1") or len(asked) > 1, 0.25)
    assert pump(lambda: wm.keep_terms("d1") or len(asked) == 2)


def test_nothing_is_fetched_without_a_graph_or_when_it_is_switched_off(qapp, tmp_path):
    v = fake_viewer()
    wm, asked = fetching(tmp_path, v, "none")
    wm.keep_terms("d1")
    assert v.no_graph and v.terms is not None and not v.terms
    wm._terms["d1"] = None
    wm.config.reading.hover_definitions = False
    wm.keep_terms("d1")
    assert v.terms is None and not v.no_graph and asked == []


def test_a_document_without_pages_is_seen_up_to_the_last_heading_on_screen():
    sections = [SimpleNamespace(ordinal=n, title=str(n), page_start=1) for n in (1, 5, 9)]
    at = lambda here: SimpleNamespace(page_count=lambda: 0, last_section_in_sight=lambda s: here)  # noqa: E731
    assert [seen_to(sections, at(h)) for h in (None, 1, 5, 9)] == [4, 4, 8, math.inf]
