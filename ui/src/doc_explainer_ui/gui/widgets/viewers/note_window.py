"""The small window a note is written in, next to its place in the document. See docs/design/d20-notes-on-the-page.md, section 4.

There is no Save button: the text is kept a second after the last key, and when the window is left or closed.
"""
from __future__ import annotations

from typing import Callable, Optional

from PySide6.QtCore import QEvent, QPoint, QRect, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QTextCursor
from PySide6.QtWidgets import QApplication, QFrame, QHBoxLayout, QLabel, QPlainTextEdit, QToolButton, QVBoxLayout, QWidget

from ...styles.icons import icon

SAVE_MS = 1000
SIZE = QSize(300, 180)
MARGIN = 6


class NoteWindow(QFrame):
    closed = Signal()

    def __init__(self, viewer: QWidget, item: dict, title: str, save: Callable[[dict, str], bool], delete: Callable[[dict], None]):
        """``save`` answers whether the text is kept now. ``delete`` is offered for a note that exists."""
        super().__init__(viewer)
        self.item, self._save, self._delete = item, save, delete
        self._kept = item.get("note", "")           # what the file holds
        self._failed: Optional[str] = None          # what could not be saved: not tried again before it changes, or the reader closes
        self.setObjectName("noteWindow")            # its colours are in the style sheet
        self.setAutoFillBackground(True)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)

        self.label = QLabel(title)
        self.label.setProperty("muted", True)
        self.edit = QPlainTextEdit(self._kept)
        self.edit.setPlaceholderText("Write your note. It is saved by itself.")
        self.edit.setTabChangesFocus(True)
        self.delete_button = self._button("delete", "Delete this note", self._on_delete)
        self.close_button = self._button("close", "Close (Esc)", self.finish)
        row = QHBoxLayout()
        row.setContentsMargins(8, 2, 2, 0)
        row.addWidget(self.label, 1)
        row.addWidget(self.delete_button)
        row.addWidget(self.close_button)
        box = QVBoxLayout(self)
        box.setContentsMargins(1, 1, 1, 1)
        box.setSpacing(0)
        box.addLayout(row)
        box.addWidget(self.edit, 1)
        self.resize(SIZE)

        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(SAVE_MS)
        self._timer.timeout.connect(self.keep)
        self.edit.textChanged.connect(self._timer.start)
        self.edit.installEventFilter(self)
        QApplication.instance().focusChanged.connect(self._on_focus)

    def _button(self, name: str, tip: str, action) -> QToolButton:
        button = QToolButton()
        button.setIcon(icon(name))
        button.setIconSize(QSize(14, 14))
        button.setToolTip(tip)
        button.setAccessibleName(tip)
        button.clicked.connect(lambda _=False: action())
        return button

    def open_at(self, place: QRect) -> None:
        """Below ``place`` (in the viewer), or above it where there is no room, and never outside the viewer."""
        area = self.parentWidget().rect()
        self.resize(min(SIZE.width(), area.width()), min(SIZE.height(), area.height()))
        y = place.bottom() + MARGIN
        if y + self.height() > area.height():
            y = place.top() - MARGIN - self.height()
        self.move(QPoint(max(0, min(place.left(), area.width() - self.width())), max(0, min(y, area.height() - self.height()))))
        self.show()
        self.raise_()
        self.edit.setFocus()
        self.edit.moveCursor(QTextCursor.MoveOperation.End)

    # ------------------------------------------------------------------ keeping what is written
    def keep(self, again: bool = False) -> bool:
        """Save if something changed. False if that is not possible: the text is then only here."""
        self._timer.stop()
        text = self.edit.toPlainText()
        if text == self._kept:
            return True
        if text == self._failed and not again:
            return False
        self._failed = text                         # before saving: telling the reader takes the focus, which comes back here
        if not self._save(self.item, text):
            return False
        self._kept, self._failed = text, None
        return True

    def finish(self) -> bool:
        """Save and close. The window stays open if the text could not be saved."""
        if not self.keep(again=True):
            return False
        self.close()
        return True

    def _on_delete(self) -> None:
        self._timer.stop()
        self._kept = self.edit.toPlainText()        # nothing is saved after this
        self._delete({**self.item, "note": self._kept})
        self.close()

    def _on_focus(self, _old, new) -> None:
        """The reader went on in the document: done. In another program they may be fetching something: only save."""
        if self.isHidden():
            return
        if new is None:
            self.keep()
        elif new is not self and not self.isAncestorOf(new) and new.window() is self.window():
            if self.keep():
                self.close()

    def eventFilter(self, obj, event) -> bool:
        if event.type() in (QEvent.Type.ShortcutOverride, QEvent.Type.KeyPress) and event.key() == Qt.Key.Key_Escape:
            if event.type() == QEvent.Type.KeyPress:
                self.finish()
            event.accept()
            return True
        return super().eventFilter(obj, event)

    def closeEvent(self, event) -> None:
        self._timer.stop()
        try:
            QApplication.instance().focusChanged.disconnect(self._on_focus)
        except (RuntimeError, TypeError):           # closed before
            pass
        super().closeEvent(event)
        self.closed.emit()
