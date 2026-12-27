"""The library: every document the server has processed for this user. Open, delete, refresh.

A pure view: ``set_documents`` takes plain dicts; user choices leave as signals. Deleting asks first, because it
removes the document's processed data and its conversations from the server.
"""
from __future__ import annotations

import os
from typing import Dict, List, Optional

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QDialog, QHeaderView, QLabel, QLineEdit, QMessageBox, QTableWidget

from ..styles.icons import icon
from ..utils import clock
from ..widgets.common.page import ActionBar, button, line, page
from ..widgets.common.ribbon import READ, RibbonCell, told
from ..widgets.common.rows import TitleCell, cell, make_rows

COLUMNS = ("Document", "Read", "Added", "AI tutor", "Concepts")
KNOWLEDGE_TEXT = {"ready": "Ready", "partial": "Partly ready", "failed": "Unavailable", "none": "Not built"}
KINDS = {"htm": "Web page", "html": "Web page", "pptx": "PowerPoint", "docx": "Word", "md": "Markdown", "txt": "Text"}


def kind_of(filename: str) -> str:
    ending = os.path.splitext(filename)[1].lstrip(".").lower()
    return KINDS.get(ending, ending.upper())


def tutor_text(doc: dict) -> str:
    """What the tutor can do with it, and how far."""
    done, status = doc.get("indexed_pages", 0), doc.get("knowledge", "none")
    text = KNOWLEDGE_TEXT.get(status, status)
    return f"{text} to page {done}" if status == "ready" and 0 < done < doc.get("pages", 0) else text


def human_size(n: int) -> str:
    size = float(n or 0)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{size:.0f} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024
    return ""


class LibraryWindow(QDialog):
    refresh_requested = Signal()
    open_requested = Signal(str)       # doc id
    ask_requested = Signal()
    open_file_requested = Signal()     # a document that is not here yet
    pages_requested = Signal(str)      # doc id: process more of it
    delete_requested = Signal(str)     # doc id
    build_graph_requested = Signal(str)  # doc id
    remove_graph_requested = Signal(str)  # doc id

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Library")
        self.setModal(False)
        self.resize(1100, 640)
        self._docs: List[dict] = []
        self._shown: List[dict] = []

        self.search = QLineEdit()
        self.search.setPlaceholderText("Search titles")
        self.search.setClearButtonEnabled(True)
        self.search.addAction(icon("search"), QLineEdit.ActionPosition.LeadingPosition)
        self.search.setMaximumWidth(340)
        self.search.setMinimumWidth(240)
        self.search.textChanged.connect(self._fill)
        self.table = QTableWidget()
        make_rows(self.table, COLUMNS)
        head = self.table.horizontalHeader()
        head.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.table.setColumnWidth(1, 260)
        for col in range(2, len(COLUMNS)):
            head.setSectionResizeMode(col, QHeaderView.ResizeMode.ResizeToContents)
        self.table.setItemDelegateForColumn(0, TitleCell(self.table))
        self.table.setItemDelegateForColumn(1, RibbonCell(self.table))
        self.table.itemSelectionChanged.connect(self._update_buttons)
        self.table.itemDoubleClicked.connect(lambda _: self._open())
        self.status = QLabel("")
        self.status.setProperty("muted", True)

        self.open_button = button("Open", main=True)
        self.pages_button = button("Process more pages", "pages", "The tutor answers from the pages that are processed")
        self.graph_button, self.drop_graph_button = button("Build knowledge graph"), button("Remove knowledge graph")
        self.delete_button = button("Delete", "delete", quiet=True)
        self.ask_button = button("Ask my library", "ask_library", "One question to all documents, or to a collection (Ctrl+Shift+K)")
        self.open_file_button = button("Open a document", "add", "A file of this computer (Ctrl+O)")
        self.open_button.clicked.connect(self._open)
        self.pages_button.clicked.connect(lambda: self._selected_id() and self.pages_requested.emit(self._selected_id()))
        self.graph_button.clicked.connect(lambda: self._selected_id() and self.build_graph_requested.emit(self._selected_id()))
        self.drop_graph_button.clicked.connect(self._remove_graph)
        self.delete_button.clicked.connect(self._delete)
        self.ask_button.clicked.connect(self.ask_requested.emit)
        self.open_file_button.clicked.connect(self.open_file_requested.emit)
        self.bar = ActionBar(self.open_button, self.pages_button, self.graph_button, self.drop_graph_button, self.delete_button)
        page(self, "Library", [line(self.search, None, self.status), (self.table, 1), self.bar],
             (self.ask_button, self.open_file_button), self.refresh_requested.emit)
        self._update_buttons()

    # ------------------------------------------------------------------ data in
    def set_documents(self, docs: List[dict]) -> None:
        self._docs = sorted(docs, key=lambda d: d.get("uploaded_at", ""), reverse=True)
        self._fill()

    def set_error(self, message: str) -> None:
        self.status.setText(f"Could not load the library: {message}")

    def _selected_id(self) -> Optional[str]:
        row = self.table.currentRow()
        return self._shown[row]["doc_id"] if 0 <= row < len(self._shown) else None

    def _fill(self, *_):
        keep = self._selected_id()
        needle = self.search.text().strip().lower()
        self._shown = [d for d in self._docs if needle in f"{d.get('title', '')} {d.get('filename', '')}".lower()]
        self.table.setRowCount(len(self._shown))
        for r, d in enumerate(self._shown):
            name, read, pages = d.get("title") or d.get("filename", ""), d.get("read_to") or (0, 0), d.get("pages", 0)
            below = ", ".join(t for t in (kind_of(d.get("filename", "")), human_size(d.get("size_bytes", 0))) if t)
            self.table.setItem(r, 0, cell(name, f"{name}\n{d.get('sections', 0)} sections", below=below))
            ribbon = cell(told(*read))
            ribbon.setData(READ, read if read[1] else (0, pages) if pages else None)         # never opened: an empty one
            self.table.setItem(r, 1, ribbon)
            self.table.setItem(r, 2, cell(clock.day_of(d.get("uploaded_at")), clock.stamp(d.get("uploaded_at"))))
            self.table.setItem(r, 3, cell(tutor_text(d)))
            self.table.setItem(r, 4, cell(str(d.get("concepts") or "")))
        row = next((i for i, d in enumerate(self._shown) if d["doc_id"] == keep), 0 if self._shown else -1)
        if row >= 0:
            self.table.selectRow(row)
        total = sum(d.get("size_bytes", 0) for d in self._docs)
        self.status.setText((f"{len(self._shown)} of {len(self._docs)} documents" if needle else f"{len(self._docs)} documents")
                            + (f", {human_size(total)}" if self._docs else "") if self._docs
                            else "No documents yet. Open a file and it will appear here.")
        self._update_buttons()

    def _update_buttons(self) -> None:
        doc_id = self._selected_id()
        has, doc = doc_id is not None, next((d for d in self._shown if d["doc_id"] == doc_id), {})
        self.bar.show_name(doc.get("title") or doc.get("filename", ""))
        self.open_button.setEnabled(has)
        self.delete_button.setEnabled(has)
        status = doc.get("knowledge", "none") if has else None
        self.pages_button.setVisible(0 < doc.get("indexed_pages", 0) < doc.get("pages", 0))
        for b, states in ((self.graph_button, ("none", "failed", "partial")), (self.drop_graph_button, ("ready", "partial", "failed"))):
            b.setEnabled(status in states)
            b.setVisible(status in states)              # (the bar has room for what can be done now)
        self.drop_graph_button.setToolTip("Stops adaptive explanations and knowledge tracking for this document. The document stays.")
        self.graph_button.setText("Finish knowledge graph" if status in ("failed", "partial") else "Build knowledge graph")
        self.graph_button.setToolTip("Already built." if status == "ready" else
                                     "Adds adaptive explanations, quizzes and knowledge tracking to this document.")

    # ------------------------------------------------------------------ user choices
    def _open(self) -> None:
        doc_id = self._selected_id()
        if doc_id:
            self.open_requested.emit(doc_id)

    def _remove_graph(self) -> None:
        doc_id = self._selected_id()
        if not doc_id:
            return
        answer = QMessageBox.question(
            self, "Remove knowledge graph",
            "Remove the knowledge graph of this document?\n\nExplanations stop adapting to what you know, and quizzes and your "
            "knowledge tracking for it are removed. You can still read it and ask questions, and rebuild the graph later.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.No)
        if answer == QMessageBox.StandardButton.Yes:
            self.remove_graph_requested.emit(doc_id)

    def _delete(self) -> None:
        doc_id = self._selected_id()
        if not doc_id:
            return
        doc = next(d for d in self._shown if d["doc_id"] == doc_id)
        answer = QMessageBox.question(
            self, "Delete from library",
            f"Delete “{doc.get('title') or doc.get('filename', '')}” from the library?\n\n"
            "Its processed data and its conversations and notes are removed. The original file on your computer is not touched.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.No)
        if answer == QMessageBox.StandardButton.Yes:
            self.delete_requested.emit(doc_id)
