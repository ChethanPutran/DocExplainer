"""Ask a collection or the whole library (Ctrl+Shift+K; docs/design/d11-ask-across-documents.md).

A pure view around the ``ChatPanel``; ``LibraryChat`` asks the service."""
from __future__ import annotations

from typing import Dict, Iterable, List

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDialogButtonBox, QHBoxLayout, QLabel, QListWidget, QListWidgetItem, QPushButton,
                               QToolButton, QVBoxLayout)

from ..styles.icons import icon
from ..widgets.sidebar.chat_panel import ChatPanel
from ..widgets.common.buttons import plain

STATES = {"used": "Used in the answer", "searched": "Searched: nothing was chosen from it", "not_read": "You have not read in it yet",
          "not_opened": "Not opened yet", "not_ready": "Not processed yet"}
_KEY = Qt.ItemDataRole.UserRole


def is_partly(c: dict) -> bool:
    return c["state"] in ("used", "searched") and c["searched_pages"] < c["pages"]


def state_of(c: dict) -> str:
    """What a question could see of one document."""
    done = c["searched_pages"]
    part = f" ({'page 1' if done == 1 else f'pages 1 to {done}'} of {c['pages']})" if is_partly(c) else ""
    return STATES.get(c["state"], c["state"]) + part


class CoverageDialog(QDialog):
    """Which documents an answer could rest on."""
    open_requested = Signal(dict)           # one of the documents
    all_pages_requested = Signal(list)      # doc_ids of those searched only in part

    def __init__(self, coverage: List[dict], parent=None):
        super().__init__(parent)
        self.setWindowTitle("What was searched")
        self.resize(560, 380)
        self.list = QListWidget()
        self.list.setWordWrap(True)
        for c in sorted(coverage, key=lambda c: list(STATES).index(c["state"]) if c["state"] in STATES else len(STATES)):
            item = QListWidgetItem(f"{c['title']}\n{state_of(c)}", self.list)
            item.setData(_KEY, c)
        self.open_button = QPushButton("Open")
        self.open_button.setEnabled(False)
        close = QPushButton("Close")
        self.partly = [c["doc_id"] for c in coverage if is_partly(c)]
        self.all_button = QPushButton("Make all pages searchable")
        plain(close, self.all_button)
        self.all_button.setToolTip("Reads the remaining pages on this computer. No request to the model.")
        self.all_button.setVisible(bool(self.partly))
        self.all_button.clicked.connect(self._all_pages)
        row = QHBoxLayout()
        row.addWidget(self.all_button)
        row.addStretch()
        row.addWidget(self.open_button)
        row.addWidget(close)
        box = QVBoxLayout(self)
        box.addWidget(self.list)
        box.addLayout(row)
        self.list.currentItemChanged.connect(lambda item, _: self.open_button.setEnabled(item is not None))
        self.list.itemDoubleClicked.connect(lambda _: self._open())
        self.open_button.clicked.connect(self._open)
        close.clicked.connect(self.close)

    def _all_pages(self) -> None:
        self.all_pages_requested.emit(self.partly)
        self.close()

    def _open(self) -> None:
        item = self.list.currentItem()
        if item is not None:
            self.open_requested.emit(item.data(_KEY))


class DocumentsDialog(QDialog):
    """Tick the documents a question is put to."""

    def __init__(self, documents: List[dict], ticked: Iterable[str], parent=None):
        super().__init__(parent)
        self.setWindowTitle("Documents to ask")
        self.resize(560, 420)
        ticked = set(ticked)
        self.list = QListWidget()
        for d in documents:
            item = QListWidgetItem(d["title"] or d["filename"], self.list)
            item.setData(_KEY, d["doc_id"])
            item.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked if d["doc_id"] in ticked else Qt.CheckState.Unchecked)
        text = QLabel("Without a tick, all of them are asked." if documents else "There is no document here yet.")
        text.setProperty("muted", True)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        box = QVBoxLayout(self)
        box.addWidget(self.list)
        box.addWidget(text)
        box.addWidget(buttons)

    def ticked(self) -> List[str]:
        items = [self.list.item(i) for i in range(self.list.count())]
        return [i.data(_KEY) for i in items if i.checkState() == Qt.CheckState.Checked]


class PassageDialog(QDialog):
    """A passage whose document cannot be shown."""

    def __init__(self, citation: dict, why: str, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Source")
        self.resize(520, 300)
        where = ", ".join(x for x in (citation.get("title", ""), f"page {citation['page']}" if citation.get("page") else "", citation.get("section", "")) if x)
        self.text = QLabel(f"{where}\n\n{citation.get('passage', '')}")
        self.text.setTextFormat(Qt.TextFormat.PlainText)
        self.text.setWordWrap(True)
        self.text.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.reason = QLabel(why)
        self.reason.setWordWrap(True)
        self.reason.setProperty("muted", True)
        close = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        close.rejected.connect(self.close)
        box = QVBoxLayout(self)
        box.addWidget(self.text, 1, Qt.AlignmentFlag.AlignTop)
        box.addWidget(self.reason)
        box.addWidget(close)


class AskWindow(QDialog):
    scope_changed = Signal()
    documents_requested = Signal()          # the reader wants to tick some; see ``choose_documents``
    export_requested = Signal()

    def __init__(self, parent=None, speaker=None):
        super().__init__(parent)
        self.setWindowTitle("Ask my library")
        self.setModal(False)
        self.resize(640, 720)
        self._ticked: Dict[str, List[str]] = {}             # collection id ("" = library) -> document ids
        self.scope_box = QComboBox()
        self.scope_box.setAccessibleName("What to ask")
        self.scope_box.addItem("My library", "")
        self.documents_button = QToolButton()
        self.documents_button.setToolTip("Ask only some of these documents")
        self.export_button = QToolButton()
        self.export_button.setText("Export...")
        self.export_button.setIcon(icon("export"))
        self.export_button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.export_button.setToolTip("Save this conversation and its notes as Markdown or PDF")
        self.only_read = QCheckBox("Only what I have read")
        self.only_read.setToolTip("Leaves out what comes after your position in each document, and documents you have not begun")
        row = QHBoxLayout()
        row.addWidget(self.scope_box, 1)
        row.addWidget(self.documents_button)
        row.addWidget(self.export_button)
        self.panel = ChatPanel(self, speaker, several=True)
        box = QVBoxLayout(self)
        box.addLayout(row)
        box.addWidget(self.only_read)
        box.addWidget(self.panel, 1)
        self.scope_box.currentIndexChanged.connect(lambda _: self._changed())
        self.documents_button.clicked.connect(self.documents_requested.emit)
        self.export_button.clicked.connect(self.export_requested.emit)
        self._show_ticked()

    def _changed(self) -> None:
        self._show_ticked()
        self.scope_changed.emit()

    def set_busy(self, busy: bool) -> None:
        """While an answer is written, it stays clear whom it comes from."""
        for w in (self.scope_box, self.documents_button, self.only_read):
            w.setEnabled(not busy)

    # ------------------------------------------------------------------ whom to ask
    def set_collections(self, collections: List[dict]) -> None:
        now = self.collection_id()
        self.scope_box.blockSignals(True)
        while self.scope_box.count() > 1:
            self.scope_box.removeItem(1)
        for c in collections:
            self.scope_box.addItem(c["name"], c["id"])
        self.scope_box.setCurrentIndex(max(0, self.scope_box.findData(now)))
        self.scope_box.blockSignals(False)
        if self.collection_id() != now:                     # it was deleted
            self._changed()

    def ask_about(self, collection_id: str, name: str = "") -> None:
        if collection_id and self.scope_box.findData(collection_id) < 0:
            self.scope_box.addItem(name or "Collection", collection_id)
        self.scope_box.setCurrentIndex(self.scope_box.findData(collection_id))

    def collection_id(self) -> str:
        return self.scope_box.currentData() or ""

    def doc_ids(self) -> List[str]:
        return self._ticked.get(self.collection_id(), [])

    def choose_documents(self, documents: List[dict]) -> None:
        dialog = DocumentsDialog(documents, self.doc_ids(), self)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self._ticked[self.collection_id()] = dialog.ticked()
            self._show_ticked()

    def _show_ticked(self) -> None:
        n = len(self.doc_ids())
        self.documents_button.setText(f"{n} document{'s' if n > 1 else ''}..." if n else "All documents...")
