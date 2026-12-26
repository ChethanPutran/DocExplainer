"""The sources of an answer: links in the chat, and the passage marked in the document (docs/design/d08-citations.md)."""
from types import SimpleNamespace

import fitz
import pytest
from PySide6.QtGui import QTextDocument

from doc_explainer_ui.config import UIConfig
from doc_explainer_ui.gui.models.signals import UISignals
from doc_explainer_ui.gui.widgets.sidebar.chat_panel import ChatPanel
from doc_explainer_ui.gui.widgets.sidebar.math_render import mark_links
from doc_explainer_ui.gui.widgets.viewers import HTMLViewer, PDFViewer, TextViewer, highlights
from doc_explainer_ui.gui.widgets.viewers.passage import find_passage
from doc_explainer_ui.gui.windows.main_window import MainWindow

PASSAGE = ("Plants are green. Chlorophyll absorbs red light and splits water. Without it a leaf would be pale and could not make "
           "any sugar at all.")
SENTENCE = "Chlorophyll absorbs red light and splits water."
SOURCE = {"at": 16, "page": 2, "section": "Plants > Leaves", "passage": PASSAGE, "sentence": SENTENCE}
TEXT = "It absorbs light. Then more."


def words_of(label):
    page = QTextDocument()
    page.setHtml(label.text())
    return page.toPlainText().replace("\xa0", " ").strip()


# ----------------------------------------------------------------------------- the chat
@pytest.fixture
def panel(qapp):
    return ChatPanel()


def test_a_finished_answer_has_a_link_for_each_source_and_a_clean_text(panel, qapp):
    clicked = []
    panel.citation_clicked.connect(clicked.append)
    panel.begin_reply()
    panel.append_delta(TEXT)
    panel.finish_reply({"text": TEXT, "citations": [SOURCE, {**SOURCE, "at": len(TEXT), "page": None}], "explanation": {}})
    bubble = panel.messages()[-1]
    assert words_of(bubble.body) == "It absorbs light p. 2. Then more. source"
    assert bubble.text == TEXT
    bubble.copy_button.click()
    assert qapp.clipboard().text() == TEXT
    bubble.body.linkActivated.emit("cite:0")
    for link in ("cite:9", "cite:x", "https://example.org"):
        bubble.body.linkActivated.emit(link)
    assert clicked == [SOURCE]
    bubble.body.linkHovered.emit("cite:0")
    assert SENTENCE in bubble.body.toolTip()
    bubble.body.linkHovered.emit("")
    assert bubble.body.toolTip() == ""


def test_a_stored_conversation_has_its_links_again(panel):
    panel.show_history([{"role": "user", "text": "Q", "created_at": 1.0, "meta": {}},
                        {"role": "assistant", "text": TEXT, "created_at": 2.0, "meta": {"citations": [SOURCE]}},
                        {"role": "assistant", "text": TEXT, "created_at": 3.0, "meta": {}}], [])
    _, new, old = panel.messages()
    assert "p. 2" in words_of(new.body) and words_of(old.body) != words_of(new.body) and "cite:" not in old.body.text()


def test_a_link_never_lands_inside_an_equation_or_a_diagram(panel):
    text = "So $E = mc^2$ holds."
    marked = mark_links(text, [text.index("mc"), len(text)])
    assert marked.startswith("So $E = mc^2$\u20640\u2064 holds.") and marked.endswith("\u20641\u2064")
    panel.show_history([{"role": "assistant", "text": text, "created_at": 1.0, "meta": {"citations": [{**SOURCE, "at": 8}]}}], [])
    shown = panel.messages()[0].body.text()
    assert "<img" in shown and "cite:0" in shown and "\u2064" not in shown


# ----------------------------------------------------------------------------- finding the passage
def cut(text, part):
    return text[part[0]:part[1]] if part else None


def test_a_passage_is_found_in_spite_of_spaces_hyphens_and_markup():
    text = "Intro.\n**Plants** are   green. Chloro-\nphyll absorbs red light and\nsplits water. Without it a leaf would be pale and could not make any sugar at all. End."
    there = find_passage(text, PASSAGE, SENTENCE)
    assert cut(text, there.passage).startswith("Plants") and cut(text, there.passage).endswith("at all")
    assert cut(text, there.sentence) == "Chloro-\nphyll absorbs red light and\nsplits water"


def test_a_passage_with_something_else_in_the_middle_is_found_by_its_ends():
    text = "Before it. " + PASSAGE.replace(" Without it", " Page 3 of a journal. Without it") + " After it."
    there = find_passage(text, PASSAGE, SENTENCE)
    assert cut(text, there.passage).startswith("Plants are") and cut(text, there.passage).endswith("at all")
    assert cut(text, there.sentence) == SENTENCE[:-1]


def test_what_is_not_there_is_not_found():
    assert find_passage("Something else altogether.", PASSAGE, SENTENCE) is None
    assert find_passage("Yes, it does.", "Yes.", "Yes.") is None


# ----------------------------------------------------------------------------- the viewers
@pytest.fixture
def pdf(tmp_path):
    doc = fitz.open()
    doc.new_page().insert_text((72, 72), "First page")
    page = doc.new_page()
    page.insert_textbox((72, 500, 300, 700), PASSAGE, fontsize=11)
    page.insert_text((72, 72), "Heading")
    doc.new_page().insert_textbox((72, 700, 540, 760), "A long paragraph starts at the bottom of this page and it goes on", fontsize=11)
    doc.new_page().insert_textbox((72, 72, 540, 120), "over the page break until it ends with a last remark here.", fontsize=11)
    doc.save(tmp_path / "a.pdf")
    return tmp_path / "a.pdf"


def show(viewer, path):
    viewer.resize(700, 500)
    viewer.show()
    assert viewer.load(str(path))
    return viewer


def test_a_pdf_marks_the_paragraph_and_the_sentence_for_a_while(qapp, pump, pdf, monkeypatch):
    v, answers = show(PDFViewer(), pdf), []
    assert pump(lambda: v.scroll_area.verticalScrollBar().maximum() > 2000)       # laid out
    monkeypatch.setattr(highlights, "CITED_MS", 300)
    v.show_passage(2, PASSAGE, SENTENCE, answers.append)
    assert answers == [True] and v.current_page == 2
    words = v._page_words(1)
    paragraph, sentence = v._cited
    assert not paragraph[3] and " ".join(w[4] for w in words[paragraph[1]:paragraph[2] + 1]) == PASSAGE
    assert sentence[3] and " ".join(w[4] for w in words[sentence[1]:sentence[2] + 1]) == SENTENCE
    y = words[paragraph[1]][1]
    top = v.pages_layout.itemAt(1).widget().y() + v._label(1).y() + y * v.zoom - v.scroll_area.verticalScrollBar().value()
    assert 0 <= top <= v.scroll_area.viewport().height() / 2                          # on screen
    assert 1 in v._marked and v.highlights() == [] and v.get_selected_text() == ""
    assert pump(lambda: not v._cited) and 1 not in v._marked


def test_a_passage_over_a_page_break_is_marked_on_both_pages(qapp, pdf):
    v, answers = show(PDFViewer(), pdf), []
    text = ("A long paragraph starts at the bottom of this page and it goes on over the page break until it ends with a last remark here.")
    v.show_passage(3, text, text, answers.append)
    assert answers == [True] and {m[0] for m in v._cited} == {2, 3}


def test_a_locked_page_is_not_shown(qapp, pdf):
    v, answers = show(PDFViewer(), pdf), []
    v.set_unlocked(1)
    v.show_passage(2, PASSAGE, SENTENCE, answers.append)
    assert answers == [False] and not v._cited


@pytest.mark.parametrize("kind, name", [(TextViewer, "a.txt"), (HTMLViewer, "a.html")])
def test_text_and_pages_mark_it_without_moving_the_readers_cursor(qapp, tmp_path, kind, name):
    filler = "".join(f"<p>Nothing here {i}. \U0001d465</p>\n" for i in range(80))
    (tmp_path / name).write_text(filler + f"<p>{PASSAGE}</p>" + filler, encoding="utf-8")
    v, answers = show(kind(), tmp_path / name), []
    widget = v._text_widget()
    v.show_passage(1, PASSAGE, SENTENCE, answers.append)
    paragraph, sentence = widget.extraSelections()
    assert answers == [True] and sentence.cursor.selectedText() == SENTENCE[:-1]
    assert paragraph.cursor.selectedText().startswith("Plants") and sentence.format.background() != paragraph.format.background()
    assert widget.viewport().rect().contains(widget.cursorRect(sentence.cursor).center()) and widget.textCursor().position() == 0
    v.clear_cited()
    assert widget.extraSelections() == [] and v.highlights() == []


# ----------------------------------------------------------------------------- the window
def test_a_click_in_the_chat_goes_to_the_passage_or_says_where_it_is(qapp, pdf, tmp_path):
    w = MainWindow(SimpleNamespace(get_recent_documents=lambda: []), SimpleNamespace(toggle_theme=lambda: None),
                   SimpleNamespace(register_action=lambda *a, **k: None), None, UISignals(), UIConfig())
    v = PDFViewer()
    v.load(str(pdf))
    w.tabs.addTab(v, "a")
    w.tabs.setCurrentWidget(v)
    w.sidebar.chat_panel.citation_clicked.emit(SOURCE)
    assert v._cited and w.statusBar().currentMessage() == "Source: page 2, Plants > Leaves"
    v.clear_cited()
    w.sidebar.chat_panel.citation_clicked.emit({**SOURCE, "page": 3, "passage": "This was in a scanned picture only.", "sentence": ""})
    assert not v._cited and v.current_page == 3 and "could not be marked" in w.statusBar().currentMessage()
