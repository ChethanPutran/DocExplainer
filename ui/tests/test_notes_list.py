"""The list of notes in the panel on the left, and what it exports (docs/design/d20-notes-on-the-page.md, sections 5 to 7)."""
from unittest.mock import MagicMock

import fitz
import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QFileDialog

from doc_explainer_ui.config import UIConfig
from doc_explainer_ui.gui.managers import ShortcutManager
from doc_explainer_ui.gui.models.signals import UISignals
from doc_explainer_ui.gui.widgets.common.contents_panel import LIST, NOTES, PAGES, ContentsPanel
from doc_explainer_ui.gui.widgets.viewers import HTMLViewer, PDFViewer, TextViewer
from doc_explainer_ui.gui.windows.main_window import MainWindow


@pytest.fixture
def paper(tmp_path):
    """Two columns on each of three pages."""
    doc = fitz.open()
    for p in range(3):
        page = doc.new_page(width=400, height=900)
        for c, x in enumerate((30, 220)):
            for i in range(4):
                page.insert_text((x, 100 + 200 * i), f"p{p + 1} c{c + 1} part{i + 1}", fontsize=10)
    doc.save(tmp_path / "paper.pdf")
    return tmp_path / "paper.pdf"


@pytest.fixture
def opened(qapp):
    made = []

    def make(path, kind=PDFViewer):
        viewer, panel = kind(signals=UISignals()), ContentsPanel()
        for w in (viewer, panel):
            w.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
            w.resize(500, 500)
            w.show()
            made.append(w)
        viewer.load(str(path))
        panel.set_viewer(viewer)
        panel.show_view(NOTES)
        for _ in range(5):
            QApplication.processEvents()
        return viewer, panel.notes
    yield make
    for w in made:
        w.close()


def mark(viewer, page, words, note="", colour="yellow"):
    """Highlight the words of a page, and write a note on them."""
    all_words = [w[4] for w in viewer._page_words(page)]
    first = next(i for i in range(len(all_words)) if all_words[i:i + len(words.split())] == words.split())
    viewer.select(page, first, first + len(words.split()) - 1)
    viewer.highlight_selection(colour)
    if note:
        viewer.set_note(len(viewer.highlights()) - 1, note)


def lines(notes):
    return [notes.list.item(i).text() for i in range(notes.list.count())]


def names(menu):
    return [a.text() for a in menu.actions() if a.text()]


def test_the_list_is_in_reading_order_down_one_column_and_then_the_next(opened, paper):
    v, notes = opened(paper)
    for page, words in ((1, "p2 c1 part1"), (0, "p1 c2 part1"), (0, "p1 c1 part4"), (0, "p1 c1 part2")):
        mark(v, page, words)
    assert [h["text"] for h in notes.shown()] == ["p1 c1 part2", "p1 c1 part4", "p1 c2 part1", "p2 c1 part1"]
    assert lines(notes)[0].startswith("Page 1") and "\u201cp1 c1 part2\u201d" in lines(notes)[0]


def test_the_list_follows_every_change_and_the_filters(opened, paper):
    v, notes = opened(paper)
    assert notes.list.isHidden() and "No highlights or notes yet" in notes.empty.text() and not notes.copy_button.isEnabled()
    mark(v, 0, "p1 c1 part1", "ask about Attention", "green")
    mark(v, 2, "p3 c1 part1", colour="pink")
    assert notes.list.count() == 2 and "ask about Attention" in lines(notes)[0]
    notes.only_notes.setChecked(True)
    assert notes.list.count() == 1
    notes.only_notes.setChecked(False)
    notes.colour.setCurrentIndex(notes.colour.findData("pink"))
    assert [h["text"] for h in notes.shown()] == ["p3 c1 part1"]
    notes.colour.setCurrentIndex(0)
    notes.words.setText("attention p1")                         # words of the note and of the marked text
    assert notes.list.count() == 1
    notes.words.setText("nowhere")
    assert "Nothing here matches" in notes.empty.text() and not notes.empty.isHidden()
    notes.words.clear()
    v.remove_highlight(0)
    assert notes.list.count() == 1


def test_a_click_goes_to_the_place_and_marks_it_for_a_moment(opened, paper, pump, monkeypatch):
    from doc_explainer_ui.gui.widgets.viewers import highlights
    monkeypatch.setattr(highlights, "CITED_MS", 200)
    v, notes = opened(paper)
    mark(v, 2, "p3 c2 part3", "n")
    v.go_to_page(1)
    notes.list.itemClicked.emit(notes.list.item(0))
    assert v.current_page == 3 and v.place()[1] == pytest.approx(490, abs=12)
    assert len(v._marks()[2]) == 2                              # the highlight, and the mark over it
    assert pump(lambda: len(v._marks()[2]) == 1)


def test_in_a_text_a_click_goes_to_the_words(opened, tmp_path):
    path = tmp_path / "long.txt"
    path.write_text("line\n" * 300 + "here it is\n" + "line\n" * 300)
    v, notes = opened(path, TextViewer)
    cursor = v.text_edit.document().find("here it is")
    v.text_edit.setTextCursor(cursor)
    v.highlight_selection()
    v.text_edit.verticalScrollBar().setValue(0)
    notes.list.itemClicked.emit(notes.list.item(0))
    assert v._cited and v.text_edit.viewport().rect().contains(v.text_edit.cursorRect(v._cursor_for(v.text_edit.document(), v._cited[0])))


def test_notes_on_locked_pages_wait_until_they_are_unlocked(opened, paper):
    v, notes = opened(paper)
    mark(v, 0, "p1 c1 part1")
    mark(v, 2, "p3 c1 part1")
    v.set_unlocked(1)
    assert [h["page"] for h in notes.shown()] == [0]
    v.set_unlocked(None)
    assert notes.list.count() == 2


def test_the_view_is_kept_when_another_document_comes_to_the_front(opened, paper, tmp_path):
    v, notes = opened(paper)
    mark(v, 0, "p1 c1 part1")
    (tmp_path / "n.txt").write_text("one two")
    other, _ = opened(tmp_path / "n.txt", TextViewer)
    panel = notes.parent().parent()
    panel.set_viewer(other)
    assert panel.stack.currentWidget() is notes and notes.list.count() == 0
    mark(v, 1, "p2 c1 part1")                                   # not the document in front any more
    assert notes.list.count() == 0
    panel.set_viewer(v)
    assert notes.list.count() == 2
    panel.show_view(PAGES)
    panel.show_view(LIST)
    assert panel.stack.currentWidget() is not notes


def test_the_menu_of_a_line_opens_and_deletes(opened, paper):
    v, notes = opened(paper)
    mark(v, 0, "p1 c1 part1", "mine")
    menu = notes.build_menu(notes.shown()[0])
    assert names(menu) == ["Open this note", "Ask about this note", "Delete this note"]
    assert not menu.actions()[1].isEnabled()                    # the document is not on the server yet
    menu.actions()[0].trigger()
    assert v._note_window.edit.toPlainText() == "mine"
    v.close_note()
    menu.actions()[-1].trigger()
    assert v.highlights() == [] and v._undo_bar.isVisible()


# ----------------------------------------------------------------------------- what leaves the app
def test_markdown_has_the_words_the_note_and_the_page_of_what_is_listed(opened, paper, tmp_path, monkeypatch):
    v, notes = opened(paper)
    mark(v, 1, "p2 c1 part1", "first line\nsecond line", "green")
    mark(v, 0, "p1 c1 part1", colour="pink")
    monkeypatch.setattr(QFileDialog, "getSaveFileName", staticmethod(lambda *a: (str(tmp_path / "out.md"), "")))
    notes._export()
    text = (tmp_path / "out.md").read_text()
    assert text.startswith("# Notes: paper\n") and text.index("> p1 c1 part1") < text.index("> p2 c1 part1")
    assert "> p2 c1 part1\n\nfirst line\nsecond line\n\n*page 2, " in text
    notes.only_notes.setChecked(True)
    notes._copy()
    assert "p1 c1" not in QApplication.clipboard().text() and "second line" in QApplication.clipboard().text()


@pytest.mark.parametrize("name, kind, source", [("n.txt", TextViewer, "one two three four five"),
                                                ("n.html", HTMLViewer, "<h1>one</h1><p>two three <b>four</b> five</p>")])
def test_other_formats_get_numbered_notes_at_the_end_of_the_pdf(opened, tmp_path, name, kind, source):
    (tmp_path / name).write_text(source)
    v, _ = opened(tmp_path / name, kind)
    document = v._text_widget().document()
    for words, note in (("three", "about three\nand more"), ("two", "about two"), ("five", "")):
        v._text_widget().setTextCursor(document.find(words))
        v.highlight_selection()
        if note:
            v.set_note(len(v.highlights()) - 1, note)
    before = document.toPlainText()
    v.export_highlighted(str(tmp_path / "out.pdf"))
    with fitz.open(tmp_path / "out.pdf") as out:
        assert len(out) == 2
        body, notes = (" ".join(p.get_text().split()) for p in out)
    assert "two[1] three[2]" in body and "Notes" not in body
    assert notes.startswith("Notes [1] \u201ctwo\u201d about two [2] \u201cthree\u201d about three and more") and "five" not in notes
    assert document.toPlainText() == before and (tmp_path / name).read_text() == source


# ----------------------------------------------------------------------------- asking about a note
def test_asking_about_a_note_fills_the_question_box_and_sends_nothing(qapp, paper):
    config = UIConfig()
    config.voice.output_enabled, config.indexing.mode = False, "all"
    w = MainWindow(MagicMock(read_to=lambda path: 0), MagicMock(), ShortcutManager(), MagicMock(), UISignals(), config)
    w.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
    w.show()
    w.open_document(str(paper))
    v, chat, sent = w.tabs.currentWidget(), w.sidebar.chat_panel, []
    chat.send_requested.connect(lambda *a: sent.append(a))
    mark(v, 1, "p2 c1 part1", "why?")
    v.set_doc_id("d1")
    chat.input.setPlainText("hello")
    w.contents.notes.build_menu(v.highlights()[0]).actions()[1].trigger()
    assert chat.input.toPlainText() == "hello\nAbout this passage (page 2): \u201cp2 c1 part1\u201d\nMy note: why?\n" and sent == []
    v.signals.question_prepared.emit("another document", "x")
    assert "x" not in chat.input.toPlainText()
    w.close()
