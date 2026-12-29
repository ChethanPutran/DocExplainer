"""Scanned pages read online (D27, Y3) in the app: the reader sees how many pages a document has scanned, and what that costs, before it is
processed; nothing is sent without a yes; the Settings row asks before switching."""
from types import SimpleNamespace

import pymupdf
import pytest

from doc_explainer_ui.gui.utils.scanned_pages import scanned_pages

ONLINE = SimpleNamespace(where="online", provider="airouter", vision_model="tencent/hy4-flash", price_per_page=0.0006)


def pdf(path, scanned=2, text=1):
    picture = pymupdf.open()
    p = picture.new_page(width=200, height=100)
    p.insert_text((20, 50), "A scanned line.")
    png = p.get_pixmap().tobytes("png")
    doc = pymupdf.open()
    for _ in range(text):
        doc.new_page().insert_text((72, 72), "A page with a text layer.")
    for _ in range(scanned):
        doc.new_page().insert_image(pymupdf.Rect(0, 0, 300, 300), stream=png)
    doc.save(str(path))
    return str(path)


def test_scanned_pages_are_counted_on_this_computer(tmp_path):
    assert scanned_pages(pdf(tmp_path / "a.pdf", scanned=2, text=1)) == (2, 3)
    assert scanned_pages(pdf(tmp_path / "b.pdf", scanned=0, text=2)) == (0, 2)
    (tmp_path / "broken.pdf").write_bytes(b"not a pdf")
    assert scanned_pages(str(tmp_path / "broken.pdf")) == (0, 0) and scanned_pages(str(tmp_path / "a.md")) == (0, 0)


def ask(monkeypatch, path, info=ONLINE, linked=(), quiet=False, answer="No"):
    from doc_explainer_ui.gui.windows import main_window as mw
    asked = []

    def question(parent, title, text):
        asked.append(text)
        return getattr(mw.QMessageBox.StandardButton, answer)
    monkeypatch.setattr(mw.QMessageBox, "question", staticmethod(question))
    me = SimpleNamespace(window_manager=SimpleNamespace(ocr_info=info, recents=SimpleNamespace(linked_paths=lambda: list(linked))))
    return mw.scanned_pages_declined(me, path, quiet), asked


def test_before_a_scanned_document_is_processed_online_the_reader_sees_how_many_pages_and_the_cost(qapp, tmp_path, monkeypatch):
    path = pdf(tmp_path / "scan.pdf", scanned=4, text=1)
    why, asked = ask(monkeypatch, path)
    assert len(asked) == 1 and "4 of the 5 pages of scan.pdf are scanned" in asked[0] and "4 requests, about 0.002 $" in asked[0]
    assert "airouter (tencent/hy4-flash)" in asked[0] and "4 of its 5 pages are scanned" in why          # a no: nothing is sent
    assert ask(monkeypatch, path, answer="Yes") == ("", [asked[0]])


def test_nothing_is_asked_when_pages_are_read_here_the_file_was_processed_before_or_has_no_scanned_page(qapp, tmp_path, monkeypatch):
    path = pdf(tmp_path / "scan.pdf")
    assert ask(monkeypatch, path, info=SimpleNamespace(**{**vars(ONLINE), "where": "local"})) == ("", [])
    assert ask(monkeypatch, path, info=None) == ("", [])                                           # not known (no service yet)
    assert ask(monkeypatch, path, linked=[path]) == ("", [])
    assert ask(monkeypatch, pdf(tmp_path / "text.pdf", scanned=0)) == ("", [])
    why, asked = ask(monkeypatch, path, quiet=True)                                                # reopened at start: no dialog
    assert asked == [] and "Open it again to be asked" in why


def test_the_settings_row_asks_before_scanned_pages_go_online_and_switches_the_service(qapp, pump):
    from doc_explainer_ui.gui.widgets.voice.where_box import WhereBox, ocr_question
    asked, applied = [], []
    box = WhereBox("ocr", "local", "On this computer", lambda: ONLINE, title="Text of scanned pages", question=ocr_question,
                   apply=lambda target: applied.append(target), ask=lambda t, text: asked.append(text) or True)
    box.setCurrentIndex(box.findData("online"))
    box.activated.emit(box.currentIndex())
    assert pump(lambda: box.where() == "online", timeout=5) and applied == ["online"]
    assert "picture of every scanned page" in asked[0] and "about 0.0006 $ a page" in asked[0]
    assert ocr_question("online", SimpleNamespace(**{**vars(ONLINE), "vision_model": None})) == ""


def test_without_local_ocr_the_reader_chooses_before_pages_without_text_are_processed(tmp_path, monkeypatch):
    """D26 X8: the program without Python before its OCR pack is downloaded."""
    path = pdf(tmp_path / "scan.pdf", scanned=2, text=1)
    no_local = SimpleNamespace(where="local", local_ready=False)
    why, asked = ask(monkeypatch, path, info=no_local)
    assert "download local OCR" in why and "2 of the 3 pages" in asked[0]
    assert ask(monkeypatch, path, info=no_local, answer="Yes")[0] == ""
    assert "download local OCR" in ask(monkeypatch, path, info=no_local, quiet=True)[0]
    assert ask(monkeypatch, path, info=SimpleNamespace(where="local", local_ready=True)) == ("", [])
