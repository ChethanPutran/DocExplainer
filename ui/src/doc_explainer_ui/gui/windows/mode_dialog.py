"""Asked when a long document is opened and no reading mode has been chosen for it."""
from __future__ import annotations

from typing import Optional, Tuple

from PySide6.QtWidgets import QCheckBox, QDialog, QDialogButtonBox, QLabel, QRadioButton, QVBoxLayout

MODES = (
    ("interactive", "Interactive", "Page 1 opens first. Each next page unlocks when you say you finished the one before."),
    ("as_read", "As I read", "All pages are open. A few are processed at a time, staying ahead of you."),
    ("all", "Whole document", "Everything is processed now. Takes the longest and uses the most tokens."),
)


class ModeDialog(QDialog):
    def __init__(self, filename: str, is_pdf: bool, step: int, parent=None, book: bool = False):
        super().__init__(parent)
        self.setWindowTitle("Reading mode")
        box = QVBoxLayout(self)
        title = QLabel(f"How do you want to read \u201c{filename}\u201d?")
        title.setWordWrap(True)
        box.addWidget(title)
        self.buttons = {}
        for value, name, what in MODES:
            button = QRadioButton(name if value != "as_read" else f"{name} ({step} pages at a time)")
            note = QLabel(what)
            note.setWordWrap(True)
            note.setContentsMargins(24, 0, 0, 8)
            box.addWidget(button)
            box.addWidget(note)
            self.buttons[value] = button
        if not is_pdf:                                   # slides are not shown page by page
            self.buttons["interactive"].setEnabled(False)
        # a whole book is hundreds of paid requests, and page by page is slow to begin with
        self.buttons["interactive" if is_pdf and not book else "as_read"].setChecked(True)
        self.always = QCheckBox("Use this for every document and do not ask again")
        box.addWidget(self.always)
        ok = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        ok.accepted.connect(self.accept)
        ok.rejected.connect(self.reject)
        box.addWidget(ok)
        self.setMinimumWidth(460)

    def mode(self) -> str:
        return next(value for value, button in self.buttons.items() if button.isChecked())


def ask_mode(filename: str, is_pdf: bool, step: int, parent=None, book: bool = False) -> Optional[Tuple[str, bool]]:
    """``(mode, for every document)``, or None if the reader closed the question."""
    dialog = ModeDialog(filename, is_pdf, step, parent, book)
    return (dialog.mode(), dialog.always.isChecked()) if dialog.exec() == QDialog.DialogCode.Accepted else None
