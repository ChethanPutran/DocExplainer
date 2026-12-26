"""Cutting a rectangle out of the page and asking about it."""
import base64

import fitz
from PySide6.QtCore import QPoint, QRect, Qt
from PySide6.QtGui import QImage
from PySide6.QtTest import QTest

from doc_explainer_ui.gui.models.signals import UISignals
from doc_explainer_ui.gui.widgets.common.snip import SnipOverlay
from doc_explainer_ui.gui.widgets.sidebar.chat_panel import ChatPanel
from doc_explainer_ui.gui.widgets.viewers import PDFViewer, TextViewer


def _png(data):
    image = QImage()
    assert image.loadFromData(data)
    return image


def _drag(overlay, start, end):
    QTest.mousePress(overlay, Qt.MouseButton.LeftButton, pos=start)
    QTest.mouseMove(overlay, end)
    QTest.mouseRelease(overlay, Qt.MouseButton.LeftButton, pos=end)


def test_dragging_a_rectangle_over_a_pdf_sends_that_part_as_a_sharp_picture(qapp, tmp_path):
    doc = fitz.open()
    doc.new_page().draw_rect(fitz.Rect(0, 0, 595, 842), color=(1, 0, 0), fill=(1, 0, 0))
    doc.save(tmp_path / "a.pdf")
    signals, got = UISignals(), []
    signals.image_snipped.connect(lambda *a: got.append(a))
    viewer = PDFViewer(signals=signals)
    viewer.resize(800, 600)
    viewer.show()
    viewer.load(str(tmp_path / "a.pdf"))
    viewer.doc_id = "d1"
    qapp.processEvents()

    viewer.start_snip()
    overlay = viewer.scroll_area.viewport().findChild(SnipOverlay)
    centre = overlay.rect().center()
    _drag(overlay, centre - QPoint(50, 25), centre + QPoint(50, 25))

    (doc_id, data, page), = got
    picture = _png(data)
    assert (doc_id, page) == ("d1", 1)
    assert max(picture.width(), picture.height()) >= 290            # drawn again from the PDF, not a screen grab
    assert 1.8 < picture.width() / picture.height() < 2.2
    assert picture.pixelColor(picture.width() // 2, picture.height() // 2).red() > 240
    assert not overlay.isVisible()
    viewer.close()


def test_a_click_or_escape_cuts_nothing_and_other_viewers_can_snip_too(qapp, tmp_path):
    (tmp_path / "n.txt").write_text("hello\n" * 40)
    signals, got = UISignals(), []
    signals.image_snipped.connect(lambda *a: got.append(a))
    viewer = TextViewer(signals=signals)
    viewer.resize(600, 400)
    viewer.show()
    viewer.load(str(tmp_path / "n.txt"))
    viewer.doc_id = "d1"
    qapp.processEvents()
    for cancel in (lambda o: _drag(o, QPoint(10, 10), QPoint(12, 12)), lambda o: QTest.keyClick(o, Qt.Key.Key_Escape)):
        viewer.start_snip()
        overlay = [o for o in viewer.text_edit.viewport().findChildren(SnipOverlay) if o.isVisible()][-1]
        cancel(overlay)
    assert got == []
    png, _ = viewer.capture(QRect(0, 0, 120, 60))
    assert _png(png).width() >= 120
    viewer.close()


def test_the_chat_keeps_the_picture_until_it_is_removed(qapp):
    panel, sent = ChatPanel(), []
    panel.send_requested.connect(sent.append)
    panel.set_enabled_for_document(True)
    image = QImage(40, 20, QImage.Format.Format_RGB32)
    image.fill(0)
    viewer = TextViewer()
    viewer._snip_surface = lambda: type("S", (), {"grab": lambda self, r: __import__("PySide6.QtGui").QtGui.QPixmap.fromImage(image)})()
    png, _ = viewer.capture(QRect(0, 0, 40, 20))
    panel.attach_image(png, 3)
    assert panel.image() == png and "page 3" in panel.picture_note.text()
    panel._send()                                       # nothing typed: a sensible question is sent
    assert sent == ["What does this picture show?"] and panel.image() == png
    panel.clear()
    assert panel.image() is None
    panel._send()
    assert len(sent) == 1
