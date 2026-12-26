"""What stands in a tab whose viewer was put away to free memory: nothing to see, and everything needed to build it again."""
from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QLabel, QPushButton, QVBoxLayout

from ..base.base_viewer import BaseDocumentViewer, ViewerState


class SleepingTab(BaseDocumentViewer):
    """Answers what the window asks of any tab (its document, path and place), and takes what the service reports meanwhile."""
    wake_requested = Signal()

    def __init__(self, state: ViewerState, signals=None):
        super().__init__(None, signals)
        self._take(state)

    def _setup_ui(self) -> None:
        self.problem = QLabel("")
        self.problem.setWordWrap(True)
        self.problem.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.again = QPushButton("Try again")
        self.again.clicked.connect(self.wake_requested)
        box = QVBoxLayout(self)
        box.addStretch()
        box.addWidget(self.problem)
        box.addWidget(self.again, alignment=Qt.AlignmentFlag.AlignCenter)
        box.addStretch()
        self.problem.hide()
        self.again.hide()

    def load(self, path: str) -> bool:
        return False

    def clear(self) -> bool:
        return True

    def address_on_screen(self) -> str:
        return self._address

    def get_current_position(self) -> int:
        return self.current_position

    def place(self) -> tuple:
        return self.resume_at or ()

    def set_unlocked(self, pages, busy: bool = False) -> None:
        self.unlocked, self._unlocking = pages, busy

    def show_problem(self, text: str) -> None:
        self.problem.setText(text)
        self.problem.show()
        self.again.show()
