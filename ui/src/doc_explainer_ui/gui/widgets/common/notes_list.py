"""All notes and highlights of the document in front, in reading order: a view of the panel on the left (``contents_panel.py``)."""
from __future__ import annotations

import os

from PySide6.QtCore import QPoint, QSize, Qt, Signal
from PySide6.QtGui import QColor, QIcon, QPixmap
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QFileDialog, QHBoxLayout, QLabel, QLineEdit, QListWidget, QListWidgetItem,
                               QMenu, QMessageBox, QPushButton, QVBoxLayout, QWidget)

from ...styles.icons import icon
from ..viewers.highlights import COLOURS
from ..viewers.notes_text import markdown, marked, when

MARKED_CHARS, NOTE_CHARS = 90, 400
_ITEM = Qt.ItemDataRole.UserRole


def swatch(colour: str, side: int = 12) -> QIcon:
    picture = QPixmap(side, side)
    picture.fill(QColor(COLOURS.get(colour, COLOURS["yellow"])))
    return QIcon(picture)


def _short(text: str, most: int) -> str:
    return text if len(text) <= most else text[:most].rstrip() + "..."


class NotesList(QWidget):
    asked = Signal(dict)                    # "Ask about this note"

    def __init__(self, parent=None):
        super().__init__(parent)
        self.viewer = None
        self.words = QLineEdit()
        self.words.setPlaceholderText("Find in notes")
        self.words.setClearButtonEnabled(True)
        self.colour = QComboBox()
        self.colour.addItem("All colours", "")
        for name in COLOURS:
            self.colour.addItem(swatch(name), name.capitalize(), name)
        self.only_notes = QCheckBox("Only with notes")
        self.list = QListWidget()
        self.list.setWordWrap(True)
        self.list.setSpacing(2)
        self.list.setIconSize(QSize(12, 12))
        self.list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.list.setVerticalScrollMode(QListWidget.ScrollMode.ScrollPerPixel)
        self.list.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.empty = QLabel()
        self.empty.setWordWrap(True)
        self.empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.empty.setMargin(16)
        self.copy_button, self.export_button = QPushButton("Copy all"), QPushButton("Export notes...")
        for button, tip in ((self.copy_button, "Copy what is listed here, as Markdown"), (self.export_button, "Save what is listed here as a Markdown file")):
            button.setProperty("flat", "true")
            button.setToolTip(tip)

        self.filters = QWidget()
        row = QHBoxLayout(self.filters)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(self.colour, 1)
        row.addWidget(self.only_notes)
        buttons = QHBoxLayout()
        buttons.addWidget(self.copy_button)
        buttons.addWidget(self.export_button)
        box = QVBoxLayout(self)
        box.setContentsMargins(8, 8, 8, 0)
        box.addWidget(self.words)
        box.addWidget(self.filters)
        box.addWidget(self.list, 1)
        box.addWidget(self.empty, 1)
        box.addLayout(buttons)

        self.words.textChanged.connect(lambda _: self.refresh())
        self.colour.currentIndexChanged.connect(lambda _: self.refresh())
        self.only_notes.toggled.connect(lambda _: self.refresh())
        self.list.itemClicked.connect(self._go)
        self.list.itemActivated.connect(self._go)
        self.list.customContextMenuRequested.connect(self._show_menu)
        self.copy_button.clicked.connect(self._copy)
        self.export_button.clicked.connect(self._export)
        self.refresh()

    # ------------------------------------------------------------------ what is listed
    def set_viewer(self, viewer) -> None:
        self.viewer = viewer if hasattr(viewer, "notes_in_order") else None
        self.refresh()

    def shown(self) -> list:
        """The highlights that pass the filters."""
        wanted, colour = self.words.text().lower().split(), self.colour.currentData()
        out = []
        for item in self.viewer.notes_in_order() if self.viewer is not None else []:
            text = f"{item.get('text', '')} {item.get('note', '')}".lower()
            if all(w in text for w in wanted) and (not colour or item.get("color") == colour) and (item.get("note") or not self.only_notes.isChecked()):
                out.append(item)
        return out

    def refresh(self) -> None:
        bar, items = self.list.verticalScrollBar(), self.shown()
        at = bar.value()
        self.list.clear()
        for item in items:
            line = QListWidgetItem(self._describe(item))
            line.setIcon(swatch(item["color"]) if item.get("color") else icon("bookmark" if item.get("bookmark") else "note"))
            line.setData(_ITEM, item)
            if item.get("note"):
                line.setToolTip(self.viewer.note_tip(item))
            self.list.addItem(line)
        bar.setValue(at)
        some = self.viewer is not None and bool(self.viewer.highlights())
        self.empty.setText("Open a document to see its notes." if self.viewer is None else
                           "Nothing here matches." if some else
                           "No highlights or notes yet. Select some words, then choose \u201cAdd note here\u201d in the menu of the right mouse button.")
        self.list.setVisible(bool(items))
        self.empty.setVisible(not items)
        for w in (self.words, self.filters):
            w.setEnabled(some)
        for w in (self.copy_button, self.export_button):
            w.setEnabled(bool(items))

    def _describe(self, item: dict) -> str:
        head = " \u00b7 ".join(x for x in ("Bookmark" if item.get("bookmark") else "", f"Page {item['page'] + 1}" if "page" in item else "", when(item),
                                           "place not found" if self.viewer.place_lost(item) else "") if x)
        words = _short(marked(item), MARKED_CHARS)
        return "\n".join(x for x in (head, f"\u201c{words}\u201d" if words else "", _short(item.get("note", "").strip(), NOTE_CHARS)) if x)

    # ------------------------------------------------------------------ doing something with them
    def _go(self, line: QListWidgetItem) -> None:
        self.viewer.go_to_highlight(line.data(_ITEM))

    def _show_menu(self, pos: QPoint) -> None:
        line = self.list.itemAt(pos)
        if line is not None:
            self.build_menu(line.data(_ITEM)).exec(self.list.viewport().mapToGlobal(pos))

    def build_menu(self, item: dict) -> QMenu:
        menu = QMenu(self)
        if self.viewer.can_note:
            menu.addAction("Open this note" if item.get("note") else "Add a note", lambda: self._open(item))
        menu.addAction("Ask about this note" if item.get("note") else "Ask about this passage", lambda: self.asked.emit(item)).setEnabled(
            bool(self.viewer.doc_id))
        menu.addSeparator()
        menu.addAction("Delete this note" if item.get("note") else "Remove this bookmark" if item.get("bookmark")
                       else "Remove this highlight", lambda: self.viewer.remove_highlight(self._index(item)))
        return menu

    def _index(self, item: dict) -> int:
        return next((i for i, h in enumerate(self.viewer.highlights()) if h == item), -1)

    def _open(self, item: dict) -> None:
        self.viewer.go_to_highlight(item)
        self.viewer.open_note(self._index(item))

    def _title(self) -> str:
        return os.path.splitext(os.path.basename(self.viewer.current_path))[0]

    def _copy(self) -> None:
        QApplication.clipboard().setText(markdown(self._title(), self.shown()))

    def _export(self) -> None:
        stem = os.path.splitext(self.viewer.current_path)[0]
        path, _ = QFileDialog.getSaveFileName(self, "Export notes", f"{stem}-notes.md", "Markdown (*.md)")
        if not path:
            return
        try:
            with open(path, "w", encoding="utf-8") as f:
                f.write(markdown(self._title(), self.shown()))
        except OSError as e:
            QMessageBox.warning(self, "Export notes", f"Could not save: {e}")
