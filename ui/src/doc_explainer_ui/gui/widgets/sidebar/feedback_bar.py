"""Feedback on an answer. It has two uses, kept apart: how to explain next time (changed at once, and shown), and what
the reader knows (a click is only a hint; "Check what I know" starts a quiz that really tests it)."""
from PySide6.QtCore import Signal
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget
from ..common.buttons import plain

VERDICTS = (("Too hard", "too_hard"), ("Just right", "just_right"), ("Too easy", "too_easy"))


class FeedbackBar(QWidget):
    verdict_given = Signal(str)   # too_hard | just_right | too_easy
    again_requested = Signal()
    check_requested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        box = QVBoxLayout(self)
        box.setContentsMargins(6, 2, 6, 2)
        self.label = QLabel()
        self.label.setWordWrap(True)
        box.addWidget(self.label)
        row = QHBoxLayout()
        self.buttons = {}
        for text, verdict in VERDICTS:
            b = QPushButton(text)
            plain(b)
            b.clicked.connect(lambda _=False, v=verdict: self._give(v))
            row.addWidget(b)
            self.buttons[verdict] = b
        self.again_button = QPushButton("Explain again")
        self.again_button.clicked.connect(self._again)
        self.check_button = QPushButton("Check what I know")
        plain(self.again_button, self.check_button)
        self.check_button.setToolTip("A few questions about this part, so the tutor knows what you know")
        self.check_button.clicked.connect(self.check_requested.emit)
        row.addWidget(self.again_button)
        row.addWidget(self.check_button)
        row.addStretch()
        box.addLayout(row)
        self.reset(False)

    def _give(self, verdict: str) -> None:
        self.set_enabled(False)
        self.verdict_given.emit(verdict)

    def _again(self) -> None:
        self.reset(False)
        self.again_requested.emit()

    def set_enabled(self, on: bool) -> None:
        for b in self.buttons.values():
            b.setEnabled(on)

    def show_result(self, message: str, again: bool, check: bool) -> None:
        """What the verdict changed, and what can be done about it now."""
        self.wanted = True
        self.show()
        self.label.setText(message)
        for b in self.buttons.values():
            b.hide()
        self.again_button.setVisible(again)
        self.check_button.setVisible(check)

    def reset(self, on: bool) -> None:
        self.wanted = on                                # nothing to rate, nothing to see
        self.setVisible(on)
        self.label.setText("This explanation was:")
        for b in self.buttons.values():
            b.show()
        self.again_button.hide()
        self.check_button.hide()
        self.set_enabled(on)
