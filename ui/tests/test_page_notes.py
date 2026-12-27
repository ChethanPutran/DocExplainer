"""Notes on the page: written, shown, opened again and exported (docs/design/d20-notes-on-the-page.md, section 4)."""
import fitz
import pytest
from PySide6.QtCore import QEvent, QPoint, QPointF, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from doc_explainer_ui.gui.managers.viewer_lifecycle import ViewerLifecycle
from doc_explainer_ui.gui.widgets.sidebar.math_render import note_text
from doc_explainer_ui.gui.widgets.viewers import HTMLViewer, PDFViewer, TextViewer
from doc_explainer_ui.gui.widgets.viewers import note_window
from doc_explainer_ui.gui.widgets.viewers.highlights import Highlights, HighlightStore


@pytest.fixture(autouse=True)
def told(monkeypatch):
    messages = []
    monkeypatch.setattr(Highlights, "_tell", lambda self, message: messages.append(message))
    monkeypatch.setattr(Highlights, "last_colour", "yellow")
    return messages


@pytest.fixture
def opened(qapp, tmp_path):
    """Opens a two page PDF (paragraphs on both, the second page turned), or a text or web file."""
    doc = fitz.open()
    for turned in (0, 90):
        page = doc.new_page(width=400, height=500)
        page.insert_text((50, 100), ["alpha beta gamma delta", "second line of it"], fontsize=14)
        page.insert_text((50, 300), "another paragraph here", fontsize=14)
        page.set_rotation(turned)
    doc.save(tmp_path / "a.pdf")
    (tmp_path / "n.txt").write_text("one two three four")
    (tmp_path / "n.html").write_text("<p>one two <a href='x.html'>three</a> four</p>")
    viewers = []

    def make(name="a.pdf", kind=PDFViewer):
        viewer = kind()
        viewer.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
        viewer.resize(700, 600)
        viewer.load(str(tmp_path / name))
        viewer.show()
        QApplication.processEvents()
        viewers.append(viewer)
        return viewer
    yield make
    for v in viewers:
        v.close()
        v.clear()
        v.deleteLater()


def on_page(viewer, page, x, y):
    """A point of a page (PDF points) as a point of its label."""
    label, sheet = viewer._label(page), viewer._size(page)
    return QPoint(round((label.width() - sheet.width()) / 2 + x * viewer.zoom), round((label.height() - sheet.height()) / 2 + y * viewer.zoom))


def in_view(viewer, page, x, y):
    return viewer._label(page).mapTo(viewer.scroll_area.viewport(), on_page(viewer, page, x, y))


def write(viewer, words):
    viewer._note_window.edit.insertPlainText(words)


def mouse(viewer, page, kind, pos, buttons=Qt.MouseButton.LeftButton):
    button = Qt.MouseButton.NoButton if kind == QEvent.Type.MouseMove else Qt.MouseButton.LeftButton
    label = viewer._label(page)
    QApplication.sendEvent(label, QMouseEvent(kind, QPointF(pos), QPointF(label.mapToGlobal(pos)), button, buttons, Qt.KeyboardModifier.NoModifier))


def stored(viewer):
    return HighlightStore(viewer.current_path).load()


# ----------------------------------------------------------------------------- where a note goes
def test_a_note_in_a_pdf_belongs_to_the_paragraph_under_the_pointer(opened):
    v = opened()
    assert v.add_note(in_view(v, 0, 80, 97))
    write(v, "why?")
    assert v.close_note()
    (item,) = stored(v)
    assert (item["note"], item["page"], item["text"]) == ("why?", 0, "alpha beta gamma delta second line of it")
    assert len(item["rects"]) == 2 and item["id"] and item["created_at"] <= item["changed_at"]


def test_on_an_empty_spot_the_note_belongs_to_that_point(opened):
    v = opened()
    v.add_note(in_view(v, 0, 300, 450))
    write(v, "look at the figure")
    v.close_note()
    (item,) = stored(v)
    x0, y0, x1, y1 = item["rects"][0]
    assert item["point"] and "color" not in item and abs((x0 + x1) / 2 - 300) < 2 and abs((y0 + y1) / 2 - 450) < 2
    assert len(v._note_icons(0)) == 1
    v.open_note(0)                                              # nothing is left of a point without words
    v._note_window.edit.clear()
    v.close_note()
    assert stored(v) == []


def test_selected_words_come_first_and_the_colour_is_the_one_used_last(opened):
    v = opened()
    v.select(0, 0, 0)
    v.highlight_selection("pink")
    v.select(0, 1, 2)
    v.add_note(in_view(v, 0, 80, 300))
    write(v, "x")
    v.close_note()
    assert [(h["text"], h["color"]) for h in stored(v)] == [("alpha", "pink"), ("beta gamma", "pink")]


def test_words_inside_a_highlight_get_their_note_on_that_highlight(opened):
    v = opened("n.txt", TextViewer)
    select(v, 0, 13)
    v.highlight_selection("green")
    select(v, 4, 7)
    v.add_note()
    write(v, "all of it")
    v.close_note()
    assert [(h["text"], h["color"], h["note"]) for h in stored(v)] == [("one two three", "green", "all of it")]


def test_without_words_there_is_no_note_in_a_text(opened):
    v = opened("n.txt", TextViewer)
    assert not v.add_note(QPoint(5, 5)) and v._note_window is None


def select(viewer, start, end):
    cursor = viewer._text_widget().textCursor()
    cursor.setPosition(start)
    cursor.setPosition(end, cursor.MoveMode.KeepAnchor)
    viewer._text_widget().setTextCursor(cursor)


# ----------------------------------------------------------------------------- nothing written is lost
def test_an_empty_new_note_is_not_kept_and_changes_nothing(opened):
    v = opened()
    v.select(0, 0, 1)
    v.add_note()
    write(v, "  \n ")
    v.close_note()
    assert v.highlights() == [] and not HighlightStore(v.current_path).file.exists()


def test_a_note_is_saved_a_moment_after_the_last_key_and_the_window_stays(opened, pump, monkeypatch):
    monkeypatch.setattr(note_window, "SAVE_MS", 50)
    v = opened()
    v.select(0, 0, 1)
    v.add_note()
    write(v, "first")
    assert pump(lambda: v.notes())
    write(v, " and more")
    assert pump(lambda: stored(v)[0]["note"] == "first and more")
    assert v._note_window is not None and len(v.highlights()) == 1


def test_closing_right_after_the_last_key_keeps_the_note(opened):
    v = opened()
    v.select(0, 0, 1)
    v.add_note()
    write(v, "just typed")
    v.close()                                                   # what happens to a tab that is closed or put away
    assert stored(v)[0]["note"] == "just typed"


def test_the_way_out_of_a_tab_keeps_the_note(opened):
    v = opened()
    v.select(0, 0, 1)
    v.add_note()
    write(v, "just typed")
    path = v.current_path
    ViewerLifecycle._dispose(type("L", (), {"_release": type("T", (), {"start": lambda self: None})()})(), v)
    assert HighlightStore(path).load()[0]["note"] == "just typed"


def test_escape_saves_and_closes(opened):
    v = opened()
    v.select(0, 0, 1)
    v.add_note()
    QTest.keyClicks(v._note_window.edit, "typed")
    QTest.keyClick(v._note_window.edit, Qt.Key.Key_Escape)
    assert v._note_window is None and stored(v)[0]["note"] == "typed"


def test_a_note_that_cannot_be_saved_stays_in_its_window(opened, told, monkeypatch):
    v = opened()
    v.select(0, 0, 1)
    v.add_note()
    write(v, "precious")
    works = HighlightStore.save

    def full(*_):
        raise OSError("disk full")
    monkeypatch.setattr(HighlightStore, "save", full)
    assert not v.close_note()
    assert v._note_window.edit.toPlainText() == "precious" and "disk full" in told[0]
    v._note_window.keep()                                       # the message took the focus: not told again and again
    assert len(told) == 1
    monkeypatch.setattr(HighlightStore, "save", works)
    assert v.close_note() and [h["note"] for h in stored(v)] == ["precious"]


def test_deleting_a_note_in_its_window_can_be_undone(opened):
    v = opened()
    v.select(0, 0, 1)
    v.add_note()
    write(v, "kept")
    v._note_window.keep()
    write(v, " and not saved yet")
    v._note_window.delete_button.click()
    assert v._note_window is None and stored(v) == []
    v._undo_bar.button.click()
    assert stored(v)[0]["note"] == "kept and not saved yet"


def test_a_note_over_notes_starts_with_their_words(opened):
    v = opened("n.txt", TextViewer)
    for start, end, words in ((0, 3, "A"), (8, 13, "B")):
        select(v, start, end)
        v.add_note()
        write(v, words)
        v.close_note()
    select(v, 0, 18)
    v.add_note()
    assert v._note_window.edit.toPlainText() == "A\n\nB"
    v.close_note()                                              # nothing written: both are as they were
    assert [h["note"] for h in stored(v)] == ["A", "B"]


def test_another_document_in_the_same_viewer_saves_the_note_in_the_right_file(opened, tmp_path):
    v = opened("n.txt", TextViewer)
    first = v.current_path
    select(v, 0, 3)
    v.add_note()
    write(v, "about the first")
    v.load(str(tmp_path / "n.html"))
    assert HighlightStore(first).load()[0]["note"] == "about the first" and v.highlights() == []


# ----------------------------------------------------------------------------- shown and opened again
@pytest.mark.parametrize("page", [0, 1])
@pytest.mark.parametrize("zoom", [0.5, 1.0, 2.0])
def test_a_click_on_the_icon_opens_the_note_and_one_beside_it_selects(opened, zoom, page):
    v = opened()
    v.set_zoom(zoom)
    QApplication.processEvents()
    v.select(page, 0, 1)
    v.add_note()
    write(v, "found")
    v.close_note()
    ((_, box),) = v._note_icons(page)
    label, sheet = v._label(page), v._size(page)
    corner = QPoint(round((label.width() - sheet.width()) / 2), round((label.height() - sheet.height()) / 2))
    icon = corner + box.center().toPoint()
    mouse(v, page, QEvent.Type.MouseButtonPress, icon)
    assert v._note_window.edit.toPlainText() == "found" and v._selection is None
    v.close_note()

    beside = icon - QPoint(round(box.width()) + 4, 0)
    mouse(v, page, QEvent.Type.MouseButtonPress, beside)
    mouse(v, page, QEvent.Type.MouseMove, on_page(v, page, *v._page_words(page)[-1][:2]))
    assert v._note_window is None and v.get_selected_text()


def test_the_icon_is_drawn_and_goes_with_the_note(opened):
    v = opened()
    v._draw(0)
    before = v._label(0).pixmap().toImage()
    v.add_note(in_view(v, 0, 300, 450))
    write(v, "x")
    v.close_note()
    assert v._label(0).pixmap().toImage() != before
    v.remove_highlight(0)
    assert v._label(0).pixmap().toImage() == before


def test_two_notes_at_one_place_have_two_icons(opened):
    v = opened()
    for last in (1, 1):
        v._highlights.append({"id": str(len(v._highlights)), "page": 0, "color": "blue", "rects": [[50, 90, 120, 104]], "text": "", "note": "n"})
    (_, a), (_, b) = v._note_icons(0)
    assert not a.intersects(b)


def test_a_tab_that_was_put_away_has_its_notes_again(opened):
    v = opened()
    v.select(0, 0, 1)
    v.add_note()
    write(v, "still here")
    state = v.state()
    v.close()
    again = PDFViewer()
    assert again.restore(state) and [n["note"] for n in again.notes()] == ["still here"] and again._note_icons(0)


@pytest.mark.parametrize("name, kind", [("n.txt", TextViewer), ("n.html", HTMLViewer)])
def test_in_a_text_a_note_is_underlined_and_opens_with_a_click(opened, name, kind):
    v = opened(name, kind)
    select(v, 0, 7)
    v.add_note()
    write(v, "two words")
    v.close_note()
    widget = v._text_widget()
    (extra,) = widget.extraSelections()
    assert extra.format.underlineStyle() == extra.format.UnderlineStyle.DotLine

    cursor = widget.textCursor()
    cursor.setPosition(2)
    widget.setTextCursor(cursor)
    QTest.mouseClick(widget.viewport(), Qt.MouseButton.LeftButton, pos=widget.cursorRect(cursor).center())
    assert v._note_window.edit.toPlainText() == "two words"
    v.close_note()
    QTest.mouseClick(widget.viewport(), Qt.MouseButton.LeftButton, pos=QPoint(400, 400))       # far from the words
    assert v._note_window is None


def test_the_menu_says_what_it_does_at_this_place(opened):
    v = opened()
    spot = in_view(v, 0, 80, 300)
    names = lambda: [a.text() for a in v._build_menu(spot).actions()]                           # noqa: E731
    assert "Add note here" in names() and "Open this note" not in names()
    v.add_note(spot)
    write(v, "x")
    v.close_note()
    assert "Open this note" in names() and "Delete this note" in names()


def test_what_is_shown_for_a_note_is_what_was_typed():
    shown = note_text("a < b\n- $x^2$\n`$no$`")
    assert "a &lt; b<br>- <img" in shown and "`$no$`" in shown


# ----------------------------------------------------------------------------- in the saved PDF
def test_notes_are_the_comments_of_the_saved_pdf(opened, tmp_path):
    v = opened()
    original = (tmp_path / "a.pdf").read_bytes()
    v.select(0, 0, 1)
    v.add_note()
    write(v, "about two words")
    v.close_note()
    v.add_note(in_view(v, 0, 300, 450))
    write(v, "about a point")
    v.close_note()
    v.export_highlighted(str(tmp_path / "out.pdf"))
    with fitz.open(tmp_path / "out.pdf") as out:
        page = out[0]
        assert {(a.type[1], a.info["content"]) for a in page.annots()} == {("Highlight", "about two words"), ("Text", "about a point")}
    assert (tmp_path / "a.pdf").read_bytes() == original


# ----------------------------------------------------------------------------- bookmarks are notes without words
def choose(viewer, pos, name):
    next(a for a in viewer._build_menu(pos).actions() if a.text() == name).trigger()


def test_a_bookmark_is_a_place_in_the_list_and_needs_no_service(opened):
    v = opened()
    spot = in_view(v, 0, 80, 97)
    choose(v, spot, "Bookmark this place")
    choose(v, spot, "Bookmark this place")                      # twice is once
    (item,) = stored(v)
    assert item["bookmark"] and item["text"].startswith("alpha beta") and "note" not in item and "color" not in item
    assert len(v._note_icons(0)) == 1 and not v.colours()
    v.clear_highlights()
    assert len(stored(v)) == 1
    choose(v, spot, "Remove this bookmark")
    assert stored(v) == []
    v._undo_bar.button.click()
    assert len(stored(v)) == 1


def test_a_note_can_be_written_at_a_bookmark_and_highlighting_leaves_it_there(opened):
    v = opened("n.txt", TextViewer)
    choose(v, QPoint(40, 20), "Bookmark this place")
    assert [(h["text"], h["start"], h["end"]) for h in stored(v)] == [("one two three four", 0, 18)]
    select(v, 4, 7)
    v.highlight_selection("pink")
    assert [bool(h.get("bookmark")) for h in stored(v)] == [True, False]
    v.open_note(0)
    write(v, "here")
    v.close_note()
    v.open_note(0)
    v._note_window.edit.clear()                                 # without words it is a bookmark again
    v.close_note()
    assert stored(v)[0]["bookmark"] and "note" not in stored(v)[0]


def test_a_bookmark_is_in_the_saved_pdf(opened, tmp_path):
    v = opened()
    v.add_bookmark(in_view(v, 0, 80, 97))
    v.export_highlighted(str(tmp_path / "out.pdf"))
    with fitz.open(tmp_path / "out.pdf") as out:
        page = out[0]
        assert [(a.type[1], a.info["content"]) for a in page.annots()] == [("Text", "Bookmark")]


def test_no_note_is_begun_where_it_could_not_be_saved(opened, told):
    v = opened()
    v._store = None
    v.select(0, 0, 1)
    v.add_note()
    assert v._note_window is None and "cannot be saved" in told[0]


def test_equations_in_a_tip_have_the_colour_of_the_theme(opened, qapp, monkeypatch):
    from doc_explainer_ui.gui.managers.theme_manager import ThemeManager
    from doc_explainer_ui.gui.widgets.viewers import highlights
    used, before = [], qapp.styleSheet()
    monkeypatch.setattr(highlights, "note_text", lambda text, size, colour: used.append(colour) or text)
    themes = ThemeManager(qapp)
    try:
        v = opened()
        v._highlights = [{"id": "1", "page": 0, "color": "blue", "rects": [[50, 90, 120, 104]], "text": "", "note": "$x$"}]
        for name in ("light", "dark"):
            themes.set_theme(name)
            QApplication.processEvents()
            v.note_tip(v._highlights[0])
            assert used[-1].lower() == themes.get_current_theme().text_primary.lower()
    finally:
        qapp.setStyleSheet(before)


def test_the_keys_open_a_note_and_closing_the_app_keeps_it(opened, qapp):
    from unittest.mock import MagicMock

    from doc_explainer_ui.config import UIConfig
    from doc_explainer_ui.gui.managers import ShortcutManager
    from doc_explainer_ui.gui.models.signals import UISignals
    from doc_explainer_ui.gui.windows.main_window import MainWindow
    path, config = opened().current_path, UIConfig()
    config.voice.output_enabled, config.indexing.mode = False, "all"
    w = MainWindow(MagicMock(read_to=lambda path: 0), MagicMock(), ShortcutManager(), MagicMock(), UISignals(), config)
    w.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
    w.show()
    keys = next(a for a in w.actions() if a.shortcut().toString() == "Ctrl+Shift+N")
    keys.trigger()                                              # no document: nothing happens
    w.open_document(path)
    viewer = w.tabs.currentWidget()
    viewer.select(0, 0, 1)
    keys.trigger()
    write(viewer, "typed as the app was closed")
    w.close()
    assert HighlightStore(path).load()[0]["note"] == "typed as the app was closed"
