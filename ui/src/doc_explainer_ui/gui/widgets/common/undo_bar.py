"""A line at the bottom of a widget for some seconds: what was just deleted, and a button that brings it back."""
from __future__ import annotations

from typing import Callable

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QPushButton, QWidget
from .buttons import plain

SHOWN_MS = 10_000
MARGIN = 16


class UndoBar(QFrame):
    def __init__(self, parent: QWidget):
        super().__init__(parent)
        self.setObjectName("undoBar")               # its colours are in the style sheet
        self.setFrameShape(QFrame.Shape.StyledPanel)
        self.setAutoFillBackground(True)
        self.label, self.button = QLabel(), QPushButton("Undo")
        plain(self.button)
        row = QHBoxLayout(self)
        row.addWidget(self.label)
        row.addWidget(self.button)
        self.button.clicked.connect(self._undo)
        self._action: Callable[[], None] = lambda: None
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self.hide)
        self.hide()

    def offer(self, message: str, undo: Callable[[], None]) -> None:
        self._action = undo
        self.label.setText(message)
        self.adjustSize()
        area = self.parentWidget().rect()
        self.move(max(0, (area.width() - self.width()) // 2), max(0, area.height() - self.height() - MARGIN))
        self.show()
        self.raise_()
        self._timer.start(SHOWN_MS)

    def _undo(self) -> None:
        self._timer.stop()
        self.hide()
        self._action()
