"""A rectangle dragged over a viewer, to cut out what is in it."""
from __future__ import annotations

from PySide6.QtCore import QPoint, QRect, Qt, Signal
from PySide6.QtGui import QColor, QKeyEvent, QMouseEvent, QPainter, QPen
from PySide6.QtWidgets import QWidget

MIN_SIDE = 8            # smaller than this was a click, not a selection


class SnipOverlay(QWidget):
    """Covers ``surface`` until a rectangle was dragged, or Esc / right click cancels."""
    snipped = Signal(QRect)                 # in the surface's coordinates

    def __init__(self, surface: QWidget):
        super().__init__(surface)
        self._from = self._to = None
        self.setGeometry(surface.rect())
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.show()
        self.setFocus()

    def _rect(self) -> QRect:
        if self._from is None:
            return QRect()
        return QRect(self._from, self._to).normalized() & self.rect()

    def _close(self) -> None:
        self.hide()
        self.deleteLater()

    def mousePressEvent(self, e: QMouseEvent) -> None:
        if e.button() != Qt.MouseButton.LeftButton:
            self._close()
            return
        self._from = self._to = e.position().toPoint()

    def mouseMoveEvent(self, e: QMouseEvent) -> None:
        if self._from is not None:
            self._to = e.position().toPoint()
            self.update()

    def mouseReleaseEvent(self, e: QMouseEvent) -> None:
        if self._from is None:
            return
        self._to = e.position().toPoint()
        rect = self._rect()
        self._close()                       # before the picture is taken, so the shade is not in it
        if rect.width() >= MIN_SIDE and rect.height() >= MIN_SIDE:
            self.snipped.emit(rect)

    def keyPressEvent(self, e: QKeyEvent) -> None:
        if e.key() == Qt.Key.Key_Escape:
            self._close()

    def paintEvent(self, _) -> None:
        p, rect = QPainter(self), self._rect()
        shade = QColor(0, 0, 0, 60)
        if rect.isEmpty():
            p.fillRect(self.rect(), shade)
            p.setPen(QColor("white"))
            p.drawText(self.rect().adjusted(0, 8, 0, 0), Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop,
                       "Drag a rectangle over what you want to ask about (Esc cancels)")
            return
        for part in (QRect(0, 0, self.width(), rect.top()),
                     QRect(0, rect.bottom() + 1, self.width(), self.height() - rect.bottom() - 1),
                     QRect(QPoint(0, rect.top()), QPoint(rect.left() - 1, rect.bottom())),
                     QRect(QPoint(rect.right() + 1, rect.top()), QPoint(self.width() - 1, rect.bottom()))):
            p.fillRect(part, shade)
        p.setPen(QPen(QColor("#3d7eff"), 2))
        p.drawRect(rect)
