"""One box that finds words in titles, texts, notes, highlights and conversations (Ctrl+K; docs/design/d17-search-everything.md).

A pure view. Every search has a number, and an answer that is not to the newest one is dropped."""
from __future__ import annotations

import html
from typing import Dict, List, Optional

from PySide6.QtCore import QEvent, QSize, Qt, QTimer, Signal
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QHBoxLayout, QLabel, QLineEdit, QListWidget, QListWidgetItem, QPushButton, QVBoxLayout)

from ..utils import clock
from ..widgets.common.buttons import plain

WAIT_MS = 200                       # after the last key
FEW, MANY = 5, 50                   # hits in each group; in the one that is shown alone
GROUPS = {"titles": "Documents", "text": "In the text", "notes": "Notes", "highlights": "Highlights", "conversations": "Conversations"}
_HIT = Qt.ItemDataRole.UserRole


def marked(text: str, marks: List) -> str:
    out, at = [], 0
    for start, end in marks:
        if start >= at:
            out += [html.escape(text[at:start]), "<b>", html.escape(text[start:end]), "</b>"]
            at = end
    return "".join(out) + html.escape(text[at:])


def describe(hit: dict) -> str:
    """Two lines: where it is, and the words."""
    at = clock.at(hit["at"]) if hit.get("at") else None
    who = {"question": "you asked", "answer": "the tutor"}.get(hit["kind"], "")
    where = [hit["title"], hit.get("section", ""), f"page {hit['page']}" if hit.get("page") else "", who, f"{at.day} {at:%b %Y}" if at else ""]
    if hit["kind"] == "title":
        return marked(hit["snippet"], hit["marks"]) + ("" if hit["doc_id"] else " <i>(a paper you have not opened)</i>")
    if hit.get("locked"):
        return f"{html.escape(hit['title'])}<br><i>on a page you have not unlocked</i>"
    line = "  -  ".join(html.escape(w) for w in dict.fromkeys(where) if w)
    return f"<small>{line}</small><br>{marked(hit['snippet'], hit['marks'])}"


class SearchWindow(QDialog):
    searched = Signal(int, dict)            # its number; q, group ("" = all), collection_id, only_this, limit
    chosen = Signal(dict)                   # a hit
    ask_requested = Signal(str, str)        # the words, a collection id: ask the tutor instead

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Search everything")
        self.setModal(False)
        self.resize(680, 520)
        self._number = 0
        self._groups: Dict[str, Optional[dict]] = {}        # None: still on its way
        self._problem, self._complete = "", True
        self.words = QLineEdit()
        self.words.setPlaceholderText('Words in your documents, notes and conversations.  "exact words" in quotes')
        self.words.setClearButtonEnabled(True)
        self.group = QComboBox()
        self.group.setAccessibleName("Where to search")
        self.group.addItem("Everywhere", "")
        for key, name in GROUPS.items():
            self.group.addItem(name, key)
        self.collection = QComboBox()
        self.collection.setAccessibleName("Collection")
        self.collection.addItem("All collections", "")
        self.only_this = QCheckBox("Only this document")
        self.list = QListWidget()
        self.list.setObjectName("searchHits")
        self.list.setFocusPolicy(Qt.FocusPolicy.NoFocus)    # the keys stay with the words
        self.list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.list.setVerticalScrollMode(QListWidget.ScrollMode.ScrollPerPixel)
        self.message = QLabel()
        self.message.setWordWrap(True)
        self.message.setProperty("muted", True)
        self.ask_button = QPushButton("Ask my library")
        plain(self.ask_button)
        self.ask_button.setToolTip("Put these words to the tutor as a question. You can change them before you send them")
        self.ask_button.setAutoDefault(False)
        self.ask_button.clicked.connect(lambda: self.ask_requested.emit(self.words.text().strip(), self.collection.currentData() or ""))
        row = QHBoxLayout()
        row.addWidget(self.group)
        row.addWidget(self.collection)
        row.addWidget(self.only_this)
        row.addStretch()
        box = QVBoxLayout(self)
        box.addWidget(self.words)
        box.addLayout(row)
        box.addWidget(self.list, 1)
        box.addWidget(self.message)
        box.addWidget(self.ask_button, alignment=Qt.AlignmentFlag.AlignLeft)

        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(WAIT_MS)
        self._timer.timeout.connect(self.search)
        self.words.textChanged.connect(self._typed)
        self.words.installEventFilter(self)
        self.group.currentIndexChanged.connect(lambda _: self.search())
        self.collection.currentIndexChanged.connect(lambda _: self.search())
        self.only_this.toggled.connect(lambda _: self.search())
        self.list.itemClicked.connect(self._open)
        self._show()

    # ------------------------------------------------------------------ asking
    def start(self, has_document: bool) -> None:
        """The box was opened (again): the last words are there, ready to be replaced."""
        self.only_this.setEnabled(has_document)
        if not has_document:
            self.only_this.setChecked(False)
        self.words.setFocus()
        self.words.selectAll()
        if self.words.text().strip():
            self.search()

    def set_collections(self, collections: List[dict]) -> None:
        now = self.collection.currentData()
        self.collection.blockSignals(True)
        while self.collection.count() > 1:
            self.collection.removeItem(1)
        for c in collections:
            self.collection.addItem(c["name"], c["id"])
        self.collection.setCurrentIndex(max(0, self.collection.findData(now)))
        self.collection.blockSignals(False)
        self.collection.setVisible(bool(collections))
        if self.collection.currentData() != now:            # it was deleted
            self.search()

    def _typed(self) -> None:
        self._number += 1                                   # what is on its way answers words that are not there any more
        self._timer.start()

    def search(self) -> None:
        self._timer.stop()
        self._number += 1
        self._problem, self._complete = "", True
        words, group = self.words.text(), self.group.currentData()
        if not any(c.isalnum() for c in words):
            self._groups = {}
            self._show()
            return
        self._groups = {g: None for g in ([group] if group else GROUPS)}
        self.searched.emit(self._number, {"q": words, "group": group, "collection_id": self.collection.currentData() or None,
                                          "only_this": self.only_this.isChecked(), "limit": MANY if group else FEW})

    # ------------------------------------------------------------------ answers
    def add_results(self, number: int, groups: List[dict], complete: bool = True) -> None:
        """``groups``: {kind, hits, more}. The service and the highlights answer one after the other."""
        if number != self._number:
            return
        for g in groups:
            if g["kind"] in self._groups:
                self._groups[g["kind"]] = g
        self._complete = self._complete and complete
        self._show()

    def set_problem(self, number: int, kinds: List[str], message: str) -> None:
        if number == self._number:
            self._problem = message
            self._groups.update({k: {"kind": k, "hits": [], "more": False} for k in kinds if k in self._groups})
            self._show()

    def _show(self) -> None:
        before = self.current()
        self.list.clear()
        for kind in GROUPS:
            group = self._groups.get(kind)
            if not group or not group["hits"]:
                continue
            self._add(f"<b>{GROUPS[kind]}</b>", None)
            for hit in group["hits"]:
                self._add(describe(hit), None if hit.get("locked") else hit)
            if group["more"] and not self.group.currentData():
                self._add(f"<i>{GROUPS[kind]}: show all</i>", {"show_all": kind})
        rows = self._rows()
        same = [r for r in rows if before is not None and self.list.item(r).data(_HIT) == before]
        if rows:
            self.list.setCurrentRow((same or rows)[0])
        waiting = [k for k, g in self._groups.items() if g is None]
        notes = [self._problem] if self._problem else []
        if not self._groups:
            notes.append("Type a word you remember.")
        nothing = bool(self._groups) and not self.list.count() and not waiting and not self._problem
        if nothing:
            notes.append("Nothing found.")
        self.ask_button.setVisible(nothing)
        if not self._complete:
            notes.append("Documents from before are still being added, so something may be missing.")
        self.message.setText("  ".join(notes))
        self.message.setVisible(bool(notes))

    def _add(self, text: str, hit: Optional[dict]) -> None:
        """A row; headings and locked hits cannot be chosen."""
        item, label = QListWidgetItem(self.list), QLabel(text)
        label.setTextFormat(Qt.TextFormat.RichText)
        label.setWordWrap(True)
        label.setMargin(6)
        label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        item.setData(_HIT, hit)
        item.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable if hit else Qt.ItemFlag.NoItemFlags)
        self.list.setItemWidget(item, label)
        self._measure(item)

    def _measure(self, item: QListWidgetItem) -> None:
        label, width = self.list.itemWidget(item), max(self.list.viewport().width(), 200)
        item.setSizeHint(QSize(width, label.heightForWidth(width)))

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        for row in range(self.list.count()):
            self._measure(self.list.item(row))

    # ------------------------------------------------------------------ choosing
    def _rows(self) -> List[int]:
        return [r for r in range(self.list.count()) if self.list.item(r).data(_HIT)]

    def current(self) -> Optional[dict]:
        item = self.list.currentItem()
        return item.data(_HIT) if item else None

    def _step(self, by: int) -> None:
        rows = self._rows()
        if rows:
            at = rows.index(self.list.currentRow()) if self.list.currentRow() in rows else -1
            self.list.setCurrentRow(rows[max(0, min(len(rows) - 1, at + by))])

    def _open(self, item: Optional[QListWidgetItem]) -> None:
        hit = item.data(_HIT) if item else None
        if not hit:
            return
        if "show_all" in hit:
            self.group.setCurrentIndex(self.group.findData(hit["show_all"]))
        else:
            self.chosen.emit(hit)

    def eventFilter(self, watched, event) -> bool:
        if event.type() == QEvent.Type.KeyPress:
            step = {Qt.Key.Key_Down: 1, Qt.Key.Key_Up: -1, Qt.Key.Key_PageDown: 5, Qt.Key.Key_PageUp: -5}.get(event.key())
            if step:
                self._step(step)
                return True
            if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
                if self._timer.isActive():
                    self.search()                           # what is on screen belongs to other words
                else:
                    self._open(self.list.currentItem())
                return True
        return super().eventFilter(watched, event)
