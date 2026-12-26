"""Highlights in colours: kept with the file, removable, and written into a copy as real PDF annotations."""
import fitz
import pytest

from doc_explainer_ui.gui.widgets.viewers import PDFViewer, TextViewer
from doc_explainer_ui.gui.widgets.viewers.highlights import Highlights


@pytest.fixture
def pdf(tmp_path):
    doc = fitz.open()
    doc.new_page().insert_text((72, 100), "alpha beta gamma delta", fontsize=14)
    doc.new_page().set_rotation(90)
    doc.save(tmp_path / "a.pdf")
    return tmp_path / "a.pdf"


def test_a_pdf_keeps_its_highlights_and_exports_them_without_touching_the_original(qapp, pdf, tmp_path):
    original = pdf.read_bytes()
    viewer = PDFViewer()
    viewer.load(str(pdf))
    viewer.select(0, 1, 2)
    viewer.highlight_selection("green")
    assert [(h["color"], h["text"], len(h["rects"])) for h in viewer.highlights()] == [("green", "beta gamma", 1)]

    again = PDFViewer()
    again.load(str(pdf))
    assert again.highlights() == viewer.highlights()
    with pytest.raises(ValueError):
        again.export_highlighted(str(pdf))
    again.export_highlighted(str(tmp_path / "out.pdf"))
    with fitz.open(tmp_path / "out.pdf") as out:
        page = out[0]                       # the annotation needs its page to stay alive
        annot = next(page.annots())
        assert annot.type[1] == "Highlight" and annot.colors["stroke"][1] > 0.8 and annot.info["content"] == "beta gamma"
        assert "beta" in page.get_textbox(annot.rect)
    assert pdf.read_bytes() == original

    again.clear_highlights()
    third = PDFViewer()
    third.load(str(pdf))
    assert third.highlights() == []


def test_text_files_highlight_in_colour_and_export_to_pdf(qapp, tmp_path):
    path = tmp_path / "n.txt"
    path.write_text("one two three four")
    viewer = TextViewer()
    viewer.load(str(path))
    cursor = viewer.text_edit.textCursor()
    cursor.setPosition(4)
    cursor.setPosition(7, cursor.MoveMode.KeepAnchor)
    viewer.text_edit.setTextCursor(cursor)
    viewer.highlight_selection("pink")
    again = TextViewer()
    again.load(str(path))
    assert [(h["color"], h["text"]) for h in again.highlights()] == [("pink", "two")]
    assert len(again.text_edit.extraSelections()) == 1
    again.export_highlighted(str(tmp_path / "n.pdf"))
    assert (tmp_path / "n.pdf").read_bytes().startswith(b"%PDF")


# ----------------------------------------------------------------------------- what the reader wrote is never lost (D20 section 3)
def _select(viewer, start, end):
    cursor = viewer.text_edit.textCursor()
    cursor.setPosition(start)
    cursor.setPosition(end, cursor.MoveMode.KeepAnchor)
    viewer.text_edit.setTextCursor(cursor)


@pytest.fixture
def told(monkeypatch):
    messages = []
    monkeypatch.setattr(Highlights, "_tell", lambda self, message: messages.append(message))
    return messages


@pytest.fixture
def text(qapp, tmp_path, told):
    path = tmp_path / "n.txt"
    path.write_text("one two three four")

    def opened():
        viewer = TextViewer()
        viewer.load(str(path))
        return viewer
    return opened


def _noted(viewer, *places):
    for start, end, note in places:
        _select(viewer, start, end)
        viewer.highlight_selection("yellow")
        assert viewer.set_note(len(viewer.highlights()) - 1, note)


def test_a_note_is_kept_with_its_highlight_and_files_from_before_still_load(text):
    viewer = text()
    viewer._store.save([{"start": 0, "end": 3, "color": "pink", "text": "one"}])         # as written before there were notes
    viewer = text()
    assert viewer.notes() == [] and viewer.highlights()[0]["color"] == "pink"
    viewer.set_note(0, "first\nsecond")
    assert [(h["text"], h["note"], h["color"]) for h in text().notes()] == [("one", "first\nsecond", "pink")]
    viewer.set_note(0, "  ")
    assert text().notes() == [] and len(text().highlights()) == 1                          # the colour stays


def test_highlighting_over_notes_keeps_every_text(text):
    viewer = text()
    _noted(viewer, (0, 3, "A"), (4, 7, "B"))
    first = viewer.highlights()[0]["id"]
    _select(viewer, 0, 13)
    viewer.highlight_selection("green")
    (only,) = text().highlights()
    assert (only["note"], only["color"], only["id"]) == ("A\n\nB", "green", first)


def test_highlighting_the_same_words_of_a_pdf_again_keeps_the_note(qapp, pdf):
    viewer = PDFViewer()
    viewer.load(str(pdf))
    for colour in ("green", "pink"):
        viewer.select(0, 1, 2)
        viewer.highlight_selection(colour)
        if colour == "green":
            viewer.set_note(0, "mine")
    assert [(h["color"], h["note"]) for h in viewer.highlights()] == [("pink", "mine")]


def test_clearing_asks_and_leaves_notes_alone(text, monkeypatch):
    viewer, asked = text(), []
    _noted(viewer, (0, 3, "A"))
    _select(viewer, 4, 7)
    viewer.highlight_selection("pink")
    answer = [False]
    monkeypatch.setattr(viewer, "_sure", lambda title, question: asked.append(question) or answer[0])
    viewer.ask_clear()
    viewer.ask_delete_notes()
    assert len(text().highlights()) == 2 and "1 highlight " in asked[0] and "1 with a note stays" in asked[0]
    answer[0] = True
    viewer.ask_clear()
    assert [h["note"] for h in text().highlights()] == ["A"]
    viewer.ask_delete_notes()
    assert text().highlights() == []


def test_a_deleted_note_can_be_brought_back(text):
    viewer = text()
    _noted(viewer, (0, 3, "A"), (4, 7, "B"))
    before = viewer.highlights()
    viewer.remove_highlight(0)
    assert [h["note"] for h in text().highlights()] == ["B"] and not viewer._undo_bar.isHidden()
    viewer._undo_bar.button.click()
    assert text().highlights() == before and viewer._undo_bar.isHidden()


def test_undo_does_nothing_once_another_document_is_shown(text, tmp_path):
    viewer = text()
    _noted(viewer, (0, 3, "A"))
    viewer.remove_highlight(0)
    other = tmp_path / "other.txt"
    other.write_text("something else")
    viewer.load(str(other))
    viewer._undo_bar.button.click()
    assert viewer.highlights() == []


@pytest.mark.parametrize("damaged", [b'[{"start": 0, "no', b'{"a": 1}', b'[1, 2]', b"\xff\xfe\x00"])
def test_a_damaged_file_is_kept_aside_and_not_written_over(text, told, damaged):
    file = text()._store.file
    file.parent.mkdir(parents=True, exist_ok=True)
    for _ in range(2):                                       # the second damaged file does not replace the first
        file.write_bytes(damaged)
        viewer = text()
        _select(viewer, 0, 3)
        viewer.highlight_selection()
    aside = sorted(file.parent.glob("*.corrupt*"))
    assert [f.read_bytes() for f in aside] == [damaged, damaged] and len(text().highlights()) == 1
    assert len(told) == 2 and str(aside[0]) in told[0]


def test_a_file_that_cannot_be_opened_is_left_as_it_is(text, told):
    file = text()._store.file
    file.mkdir(parents=True)                                 # reading it is an OSError, for root too
    viewer = text()
    _select(viewer, 0, 3)
    viewer.highlight_selection()
    assert file.is_dir() and "will not be saved" in told[0] and len(viewer.highlights()) == 1


def test_a_failed_save_is_told_and_leaves_the_old_file(text, told, monkeypatch):
    viewer = text()
    _noted(viewer, (0, 3, "old"))
    with monkeypatch.context() as m:
        def full(*_):
            raise OSError(28, "No space left on device")
        m.setattr("doc_explainer_ui.gui.widgets.viewers.highlights.os.replace", full)
        assert viewer.set_note(0, "new") is False
    assert "No space left" in told[0] and viewer.notes()[0]["note"] == "new"
    assert text().notes()[0]["note"] == "old" and list(viewer._store.file.parent.glob("*.tmp")) == []
    assert viewer.set_note(0, "new") and text().notes()[0]["note"] == "new"
