"""The places of the main window: the documents, and what opens in their place (Library, Research, Review, News, Jobs, Settings)."""
from __future__ import annotations

from typing import Dict

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QDialog, QFrame, QScrollArea, QStackedWidget, QWidget

READ = "read"


class Places(QStackedWidget):
    changed = Signal(str)                       # the name of the place in front

    def __init__(self, reading: QWidget, parent=None):
        super().__init__(parent)
        self._pages: Dict[str, QWidget] = {READ: reading}
        self.addWidget(reading)

    def current(self) -> str:
        return next(name for name, page in self._pages.items() if page is self.currentWidget())

    def show_place(self, name: str, window: QDialog) -> None:
        """Show ``window`` in the main window. Closing it, with its button or Escape, leads back to the documents.
        A window made anew for a place (Settings shows the values of the moment) takes the room of the one before, which is deleted."""
        page = self._pages.get(name)
        if page is None:
            page = self._pages[name] = QScrollArea()            # a wide table must not make the window wider
            page.setFrameShape(QFrame.Shape.NoFrame)
            page.setWidgetResizable(True)
            self.addWidget(page)
        if page.widget() is not window:
            window.setWindowFlags(Qt.WindowType.Widget)
            page.setWidget(window)
            window.finished.connect(lambda _=0: self.current() == name and self.read())
        self._go(name)
        window.show()                           # (closing it had hidden it for good)

    def read(self) -> None:
        self._go(READ)

    def _go(self, name: str) -> None:
        if self.currentWidget() is self._pages[name]:
            return
        if name != READ:
            self.changed.emit(name)             # the panels beside the document go first, else the window would grow
        self.setCurrentWidget(self._pages[name])
        if name == READ:
            self.changed.emit(name)
