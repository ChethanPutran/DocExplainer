"""The ribbon: how far the reader has read, as the ribbon in a book. Its colour (the palette's Link) means nothing else."""
from __future__ import annotations

from typing import Optional, Tuple

from PySide6.QtCore import QPoint, QRect, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFontMetrics, QPainter, QPalette, QPolygon
from PySide6.QtWidgets import QStyledItemDelegate, QWidget

from ...styles.theme import now
from .rows import Y, empty_cell, track_of

READ = Qt.ItemDataRole.UserRole + 7         # of a table cell: (page, pages)


def read_on(mark: int, page: int) -> int:
    """The new place of the ribbon, once the reader stayed on ``page``. It follows someone who reads on (two pages can be in sight);
    looking something up, further back or far ahead, does not move it."""
    return page if mark == 0 or mark < page <= mark + 2 else mark


def told(mark: int, pages: int) -> str:
    return f"Read to page {min(mark, pages)} of {pages}" if mark and pages else ""


class RibbonRail(QWidget):
    """Beside the pages: the whole document from top to bottom, the part that was read, and where the reader is now."""
    page_chosen = Signal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.pages = self.mark = self.page = 0
        self.setFixedWidth(14)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setAccessibleName("How far you have read")

    def show_place(self, pages: int, mark: int, page: int) -> None:
        if (pages, mark, page) != (self.pages, self.mark, self.page):
            self.pages, self.mark, self.page = pages, mark, page
            self.setToolTip("\n".join(t for t in (told(mark, pages), f"You are on page {page}. Click to go to another place.") if t))
            self.update()

    def _y(self, pages: float) -> int:
        return round(self.height() * min(pages, self.pages) / self.pages) if self.pages else 0

    def page_at(self, y: int) -> int:
        return max(1, min(self.pages, int(y * self.pages / max(1, self.height())) + 1))

    def mousePressEvent(self, event) -> None:
        if self.pages and event.button() == Qt.MouseButton.LeftButton:
            self.page_chosen.emit(self.page_at(round(event.position().y())))

    def paintEvent(self, _event) -> None:
        if not self.pages:
            return
        p, colours = QPainter(self), self.palette()
        p.fillRect(QRect(5, 0, 4, self.height()), colours.color(QPalette.ColorRole.AlternateBase))
        if self.mark:
            _tail(p, QRect(3, 0, 8, max(10, self._y(self.mark))), colours, down=True)
        p.fillRect(QRect(0, self._y(self.page - 0.5) - 1, self.width(), 3), colours.color(QPalette.ColorRole.WindowText))


def _tail(p: QPainter, r: QRect, colours: QPalette, down: bool) -> None:
    """A band whose end is cut like that of a ribbon."""
    cut = 4
    if down:
        ends = [QPoint(r.right() + 1, r.top()), QPoint(r.right() + 1, r.bottom()), QPoint(r.center().x() + 1, r.bottom() - cut), QPoint(r.left(), r.bottom())]
    else:
        ends = [QPoint(r.left(), r.bottom() + 1), QPoint(r.right(), r.bottom() + 1), QPoint(r.right() - cut, r.center().y() + 1), QPoint(r.right(), r.top())]
    p.save()
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(colours.color(QPalette.ColorRole.Link))
    p.drawPolygon(QPolygon([r.topLeft(), *ends]))
    p.restore()


def draw_ribbon(p: QPainter, track: QRect, read: Tuple[int, int], colours: QPalette, ground) -> None:
    """Lying: from the left, as far as was read."""
    p.fillRect(track.adjusted(0, 1, 0, -1), QColor(ground))
    if read[0]:
        _tail(p, QRect(track.left(), track.top(), max(10, round(track.width() * min(1, read[0] / read[1]))), track.height()), colours, down=False)


class RibbonLine(QWidget):
    """Lying on its own: how much of something was read."""

    def __init__(self, read: Tuple[int, int] = (0, 0), height: int = 7):
        super().__init__()
        self.read, self._high = read, height
        self.setFixedHeight(height + 6)

    def show_read(self, done: int, of: int) -> None:
        self.read = done, of
        self.setAccessibleDescription(f"{done} of {of}")
        self.update()

    def paintEvent(self, _event) -> None:
        if self.read[1]:
            draw_ribbon(QPainter(self), QRect(0, 3, self.width(), self._high), self.read, self.palette(), now().border_color)


class RibbonCell(QStyledItemDelegate):
    """A column of a table: the ribbon lying across the cell, and how much that is. The cell's text says it in words (tooltip, screen readers)."""

    def paint(self, painter, option, index) -> None:
        font = empty_cell(self, painter, option, index)
        read: Optional[Tuple[int, int]] = index.data(READ)
        if not read or not read[1]:
            return
        painter.save()
        track = track_of(option, painter, f"{round(100 * min(1, read[0] / read[1]))}%", font)
        draw_ribbon(painter, track, read, option.palette, now().border_color)
        painter.restore()

    def sizeHint(self, option, index) -> QSize:
        return QSize(170, 2 * Y + QFontMetrics(option.font).height())
