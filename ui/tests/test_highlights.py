"""Highlights in colours: kept with the file, removable, and written into a copy as real PDF annotations."""
import fitz
import pytest

from doc_explainer_ui.gui.widgets.viewers import PDFViewer, TextViewer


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
