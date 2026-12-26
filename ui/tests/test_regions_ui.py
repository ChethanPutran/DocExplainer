"""Equations and figures in the app (docs/design/d14-equations-and-figures.md): frames in the PDF viewer, and the card with the explanation."""
from types import SimpleNamespace

import fitz
import pytest
from PySide6.QtCore import QEvent, QPointF, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import QApplication, QToolButton

from doc_explainer_sdk import models as m
from doc_explainer_ui.config import UIConfig
from doc_explainer_ui.gui.factories.viewer_factory import ViewerFactory
from doc_explainer_ui.gui.managers.window_manager import WindowManager
from doc_explainer_ui.gui.models.signals import UISignals
from doc_explainer_ui.gui.utils.background import Background
from doc_explainer_ui.gui.widgets.sidebar.region_card import NOT_STATED, RegionCard, region_name

from test_chat_ui import make_window

EQUATION = {"id": "equation-1-100-100", "kind": "equation", "page": 1, "bbox": [100.0, 100.0, 300.0, 130.0], "label": "3", "text": "E = mc"}
FIGURE = {"id": "figure-2-80-200", "kind": "figure", "page": 2, "bbox": [80.0, 200.0, 400.0, 420.0], "label": "2", "text": "Figure 2: Loss."}
PLACE = {"page": 4, "section": "Method", "passage": "where m is the mass at rest", "sentence": "m is the mass"}
ANSWER = {"id": EQUATION["id"], "kind": "equation", "page": 1, "label": "3", "latex": r"E = \frac{m}{c}", "in_words": "E is m over c.",
          "purpose": "It gives <the> energy.", "symbols": [{"symbol": "m", "meaning": "mass", "place": PLACE}, {"symbol": r"\beta", "meaning": "a rate", "place": None}]}
SHOWN = {"id": FIGURE["id"], "kind": "figure", "page": 2, "label": "2", "shows": "Two curves.", "parts": [{"name": "x axis", "meaning": "steps"}],
         "finding": "It converges.", "place": PLACE, "caution": "The axis starts at 10."}


@pytest.fixture
def viewer(qapp, tmp_path):
    doc = fitz.open()
    for n in range(4):
        doc.new_page().insert_text((72, 80), f"Page {n + 1} with a few words on it", fontsize=11)
    doc.save(str(tmp_path / "a.pdf"))
    v = ViewerFactory.create_viewer(str(tmp_path / "a.pdf"), signals=UISignals())
    v.resize(900, 700)
    v.show()
    assert v.load(str(tmp_path / "a.pdf"))
    for _ in range(5):
        qapp.processEvents()                                               # the pages get their places
    yield v
    v.clear()
    v.deleteLater()


def move(v, page, x, y, kind=QEvent.Type.MouseMove):
    label, size = v._label(page), v._size(page)
    at = QPointF((label.width() - size.width()) / 2 + x * v.zoom, (label.height() - size.height()) / 2 + y * v.zoom)
    v.eventFilter(label, QMouseEvent(kind, at, label.mapToGlobal(at), Qt.MouseButton.NoButton, Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier))
    return label.mapTo(v.scroll_area.viewport(), at.toPoint())


def words(menu):
    return [a.text() for a in menu.actions() if a.text()]


# ----------------------------------------------------------------------------- the viewer
def test_pages_in_sight_are_asked_for_once_and_only_when_the_document_is_ready(viewer, pump):
    asked = []
    viewer.regions_wanted.connect(asked.append)
    viewer._draw_next()
    assert asked == []                                                     # the service does not have it yet
    viewer.set_doc_id("d1")
    assert pump(lambda: 1 in asked, 2) and 4 not in asked
    viewer.set_regions(1, [])
    before = list(asked)
    viewer._draw_next()
    assert asked == before
    viewer._regions, viewer._regions_asked = {}, {0: -100.0}               # nothing came for a while: once more
    viewer._draw_next()
    assert asked[len(before):][0] == 1


def test_a_frame_shows_around_what_the_pointer_is_on(viewer, pump):
    viewer.set_regions(1, [EQUATION])
    assert pump(lambda: 0 in viewer._clean, 2)
    plain = viewer._label(0).pixmap().toImage()
    move(viewer, 0, 200, 115)
    assert viewer._framed == (0, EQUATION) and viewer._label(0).pixmap().toImage() != plain
    move(viewer, 0, 200, 400)
    assert viewer._framed is None and viewer._label(0).pixmap().toImage() == plain
    move(viewer, 0, 200, 115)
    viewer.eventFilter(viewer._label(0), QEvent(QEvent.Type.Leave))
    assert viewer._framed is None


def test_the_menu_offers_it_first_and_only_there(viewer, pump):
    viewer.set_doc_id("d1")
    viewer.set_regions(1, [EQUATION])
    assert pump(lambda: 0 in viewer._clean, 2)
    chosen = []
    viewer.region_requested.connect(chosen.append)
    menu = viewer._build_menu(move(viewer, 0, 200, 115))
    assert words(menu)[0] == "Explain this equation"
    menu.actions()[0].trigger()
    assert chosen == [EQUATION]
    assert "Explain this equation" not in words(viewer._build_menu(move(viewer, 0, 200, 400)))


def test_a_locked_page_has_no_frames(viewer, pump):
    asked = []
    viewer.regions_wanted.connect(asked.append)
    viewer.set_unlocked(1)
    viewer.set_doc_id("d1")
    viewer.set_regions(2, [FIGURE])
    assert pump(lambda: 1 in asked, 2) and asked == [1]
    assert viewer.region_at(move(viewer, 1, 200, 300)) is None and viewer._framed is None


def test_the_picture_of_a_region_is_cut_from_the_page(viewer):
    png = viewer.region_picture(EQUATION)
    assert png.startswith(b"\x89PNG") and viewer.region_picture({**EQUATION, "page": 99}) is None


# ----------------------------------------------------------------------------- the card
@pytest.fixture
def picture(viewer):
    return viewer.region_picture(EQUATION)


def buttons(card):
    return [b.text() for b in card.findChildren(QToolButton) if not b.isHidden()]


def test_the_card_of_an_equation(qapp, picture):
    card, gone = RegionCard(EQUATION, picture), []
    assert card.title.text() == "Equation (3), page 1" and "Looking at" in card.body.text() and buttons(card) == []
    card.place_clicked.connect(gone.append)
    card.show_answer(ANSWER)
    text = card.body.text()
    assert text.count("<img") == 3 and "E is m over c." in text and "&lt;the&gt;" in text        # the equation, and two symbols
    assert text.count("page 4</a>") == 1 and text.count(NOT_STATED) == 1 and card.shown.isHidden()
    card._follow("place:0")
    card._follow("place:7")
    card._describe("place:0")
    assert gone == [PLACE] and "m is the mass" in card.body.toolTip()
    card.copy.click()
    assert QApplication.clipboard().text() == ANSWER["latex"]
    assert buttons(card) == ["Copy LaTeX", "Ask about it", "Explain again", "Wrong frame? Draw it"]


def test_an_equation_that_cannot_be_typeset_shows_the_page_and_its_latex(qapp, picture):
    card = RegionCard(EQUATION, picture)
    card.show_answer({**ANSWER, "latex": r"\begin{cases} a \\ b \end{cases}"})
    assert not card.shown.isHidden() and not card.shown.pixmap().isNull() and r"\begin{cases}" in card.body.text()


def test_the_card_of_a_figure(qapp, picture):
    card = RegionCard(FIGURE, picture)
    card.show_answer(SHOWN)
    text = card.body.text()
    assert region_name(FIGURE) == "Figure 2" and not card.shown.isHidden()
    assert all(w in text for w in ("Two curves.", "x axis", "steps", "It converges.", "page 4</a>", "Take care:")) and "Copy LaTeX" not in buttons(card)
    card.show_answer({**SHOWN, "place": None, "caution": ""})
    assert "not found in the text" in card.body.text() and "Take care" not in card.body.text()


def test_a_failure_is_said_on_the_card_and_can_be_tried_again(qapp, picture):
    card, again = RegionCard(EQUATION, picture), []
    card.again_requested.connect(lambda: again.append(1))
    card.fail("The model <gave> nothing.")
    assert "&lt;gave&gt;" in card.body.text() and "Explain again" in buttons(card) and "Copy LaTeX" not in buttons(card)
    card.again.click()
    assert again == [1]


# ----------------------------------------------------------------------------- the calls
def make_wm(client):
    wm = object.__new__(WindowManager)
    wm.client, wm._bg, wm._registered = client, Background(), {"d1"}
    wm.config = UIConfig()
    wm.logger = SimpleNamespace(info=lambda *a, **k: None, warning=lambda *a, **k: None)
    return wm


def test_the_regions_of_a_page_reach_the_viewer(viewer, pump):
    calls = []
    wm = make_wm(SimpleNamespace(get_regions=lambda d, page: (calls.append((d, page)), [m.Region(**EQUATION)])[1]))
    viewer.set_doc_id("d1")
    wm.load_regions("d1", 1, viewer)
    assert pump(lambda: viewer._regions.get(0) == [EQUATION], 2) and calls == [("d1", 1)]
    wm.load_regions("other", 1, viewer)
    wm._registered.add("old")
    wm.load_regions("old", 2, viewer)                                      # the tab shows another document by now
    assert not pump(lambda: 1 in viewer._regions, 0.3) and calls == [("d1", 1), ("old", 2)]


def test_an_explanation_fills_the_card_and_a_closed_card_is_no_problem(qapp, pump, picture):
    from doc_explainer_sdk import DocExplainerError
    asked = []

    def explain(d, region, again):
        asked.append((d, region, again))
        if again:
            raise DocExplainerError("The model is down.")
        return m.RegionExplanation(**ANSWER)
    wm, card = make_wm(SimpleNamespace(explain_region=explain)), RegionCard(EQUATION, picture)
    wm.explain_region("d1", card)
    assert pump(lambda: card.answer, 2) and "E is m over c." in card.body.text()
    wm.explain_region("d1", card, again=True)
    assert pump(lambda: "The model is down." in card.body.text(), 2) and asked == [("d1", EQUATION["id"], False), ("d1", EQUATION["id"], True)]
    import shiboken6
    wm.explain_region("d1", card)
    shiboken6.delete(card)
    assert pump(lambda: len(asked) == 3, 2)
    pump(lambda: False, 0.1)


def test_from_the_menu_to_the_conversation(qapp, tmp_path, pump):
    w, calls, cap = make_window(qapp)
    doc = fitz.open()
    doc.new_page()
    doc.save(str(tmp_path / "p.pdf"))
    w.config.indexing.mode = "all"
    w.open_document(str(tmp_path / "p.pdf"))
    cap["done"]("d1")
    viewer, chat = w.tabs.currentWidget(), w.sidebar.chat_panel
    viewer.regions_wanted.emit(1)
    assert ("load_regions", "d1", 1, viewer) in calls
    viewer.region_requested.emit(EQUATION)
    card = next(c[2] for c in calls if c[0] == "explain_region")
    assert isinstance(card, RegionCard) and chat.thread.indexOf(card) >= 0 and w.sidebar.tab_widget.currentWidget() is chat
    assert chat.messages() == []                                           # no message of the conversation
    card.show_answer(ANSWER)
    card.ask.click()
    assert chat.image() == card.picture()
    chat.clear()
    assert chat.thread.indexOf(card) < 0
