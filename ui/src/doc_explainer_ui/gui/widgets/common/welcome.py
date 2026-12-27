"""What the window shows while no document is open: open one, or go on reading."""
from __future__ import annotations

from typing import Sequence, Tuple

from PySide6.QtCore import QRect, Qt, Signal
from PySide6.QtGui import QPainter, QPalette
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QPushButton, QSizePolicy, QVBoxLayout, QWidget

from .buttons import plain
from .ribbon import draw_ribbon, told
from ...utils.layouts import clear_layout

SHOWN = 5


class _Ribbon(QWidget):
    def __init__(self, page: int, pages: int):
        super().__init__()
        self._read = page, pages
        self.setFixedSize(120, 16)

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        draw_ribbon(painter, QRect(0, 4, self.width(), 7), self._read, self.palette(), self.palette().color(QPalette.ColorRole.Mid))


class _Document(QPushButton):
    """One document: its name, and how far it was read."""

    def __init__(self, name: str, page: int, pages: int):
        super().__init__()
        plain(self)
        self.setObjectName("resume")
        self.setAccessibleName(", ".join(t for t in (name, told(page, pages)) if t))
        title, place = QLabel(name), QLabel(told(page, pages))
        title.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)       # a long name is cut, the page is not
        place.setProperty("muted", True)
        row = QHBoxLayout(self)
        row.setContentsMargins(12, 8, 12, 8)
        row.addWidget(title, 1)
        row.addWidget(place)
        if pages:
            row.addWidget(_Ribbon(page, pages))
        for part in self.findChildren(QWidget):
            part.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.setMinimumHeight(row.sizeHint().height())


class WelcomePage(QWidget):
    open_requested = Signal()
    link_requested = Signal()
    document_requested = Signal(str)            # the path of a file read before

    def __init__(self, parent=None):
        super().__init__(parent)
        self.drop = QFrame()
        self.drop.setObjectName("dropArea")
        head = QLabel("Open a document to read")
        head.setObjectName("welcomeTitle")
        kinds = QLabel("Drop a file or a link here. PDF, EPUB, Word, PowerPoint, web pages, Markdown and text.")
        kinds.setProperty("muted", True)
        kinds.setWordWrap(True)
        kinds.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.open_button, self.link_button = QPushButton("Open a file"), QPushButton("Open a link")
        plain(self.link_button)
        self.open_button.clicked.connect(self.open_requested.emit)
        self.link_button.clicked.connect(self.link_requested.emit)
        buttons = QHBoxLayout()
        buttons.addStretch()
        buttons.addWidget(self.open_button)
        buttons.addWidget(self.link_button)
        buttons.addStretch()
        inside = QVBoxLayout(self.drop)
        inside.setContentsMargins(24, 28, 24, 28)
        inside.setSpacing(12)
        inside.addWidget(head, alignment=Qt.AlignmentFlag.AlignHCenter)
        inside.addWidget(kinds)
        inside.addLayout(buttons)

        self.again = QLabel("Continue reading")
        self.again.setObjectName("sectionTitle")
        self.list = QVBoxLayout()
        self.list.setSpacing(6)
        column = QWidget()
        column.setMaximumWidth(640)
        middle = QVBoxLayout(column)
        middle.setSpacing(10)
        middle.addStretch(1)
        middle.addWidget(self.drop)
        middle.addSpacing(14)
        middle.addWidget(self.again)
        middle.addLayout(self.list)
        middle.addStretch(2)
        around = QHBoxLayout(self)
        around.addStretch(1)
        around.addWidget(column, 20)
        around.addStretch(1)
        self.set_documents([])

    def set_documents(self, documents: Sequence[Tuple[str, str, int, int]]) -> None:
        """(path, name, page read to, pages), the last one opened first."""
        clear_layout(self.list)
        for path, name, page, pages in documents[:SHOWN]:
            button = _Document(name, page, pages)
            button.setToolTip(path)
            button.clicked.connect(lambda _=False, p=path: self.document_requested.emit(p))
            self.list.addWidget(button)
        self.again.setVisible(bool(documents))
