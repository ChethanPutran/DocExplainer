"""Papers side by side, each cell with its place in the paper (docs/design/d15-compare-papers.md).

A pure view: ``set_comparison`` takes a plain dict, signals say what the reader wants; ``PaperComparisons`` talks to the service."""
from __future__ import annotations

import html
from typing import Dict, Iterable, List, Optional, Sequence

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QDialog, QFrame, QHBoxLayout, QInputDialog, QLabel, QLineEdit, QListWidget,
                               QListWidgetItem, QProgressBar, QScrollArea, QSplitter, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from ..widgets.common.page import Note, button, fill, heading, line, page
from ..widgets.common.rows import MUTED, PARTS, PLACE, SMALL, TEXT, TITLE, WrapCell, make_rows
from ..widgets.common.rows import cell as table_cell
from .research_window import PaperPicker, _flat, _Form, _page, _row
from .usage_page import money

COLUMNS = {"problem": "Problem", "method": "Method", "data": "Data", "results": "Results", "limitations": "Limitations", "code": "Code"}
SHOWN = 260                 # letters of a cell; the rest is below the table
_KEY = Qt.ItemDataRole.UserRole


def column_name(column: str) -> str:
    return COLUMNS.get(column, column)


def _count(n: int, what: str) -> str:
    return f"{n} {what}{'s' * (n != 1)}"


def entry_text(entry: dict) -> str:
    mark = f" (p. {entry['page']})" if entry["page"] else " (not confirmed)" if entry["state"] == "unconfirmed" else ""
    return entry["value"] + mark


def cell_text(cell: Optional[dict]) -> str:
    """An empty text means that nobody has looked yet; "Not stated" is an answer."""
    if cell is None or cell["state"] == "unread":
        return ""
    if cell["state"] == "not_stated":
        return "Not stated"
    text = "\n".join(entry_text(e) for e in cell["entries"])
    if len(text) > SHOWN:
        text = text[:SHOWN].rsplit(" ", 1)[0] + "..."
    return text + ("\n(my text)" if cell["state"] == "by_reader" else "")


def cell_parts(cell: Optional[dict]) -> List[tuple]:
    """What the table shows of a cell: (words, kind, number of the entry a place belongs to)."""
    if cell is None or cell["state"] == "unread":
        return []
    if cell["state"] == "not_stated":
        return [("Not stated", MUTED, -1)]
    out, room = [], SHOWN
    for n, e in enumerate(cell["entries"]):
        value = e["value"] if len(e["value"]) <= room else e["value"][:room].rsplit(" ", 1)[0] + "..."
        room -= len(e["value"])
        out.append((value, TEXT, -1))
        if e["state"] == "unconfirmed":
            out.append(("Not confirmed", SMALL, -1))
        elif e["page"]:
            out.append((f"page {e['page']}", PLACE, n))
        if room <= 0:
            if n + 1 < len(cell["entries"]):
                out.append((f"and {len(cell['entries']) - n - 1} more", SMALL, -1))
            break
    return out + ([("You wrote this", SMALL, -1)] if cell["state"] == "by_reader" else [])


def cost_text(comparison: dict) -> str:
    """What reading the missing cards takes, said before it starts."""
    papers = len(comparison["missing"])
    if not papers:
        return ""
    cost = comparison.get("request_cost")
    return f"{_count(papers, 'paper')} to read, {_count(papers, 'request')}" + (f", about {money(cost * papers)}" if cost is not None else "")


class SetupDialog(_Form):
    """Which papers, and what to compare them by."""

    def __init__(self, papers: Sequence[dict], ticked: Iterable[str], name: str = "", columns: Sequence[str] = tuple(COLUMNS), new: bool = True, parent=None):
        super().__init__("Compare papers" if new else "Change the comparison", parent)
        self.setMinimumSize(620, 560)
        self.name = QLineEdit(name)
        self._before = list(ticked)
        self.picker = PaperPicker(papers, self._before)
        self.columns = QListWidget()
        self.columns.setMaximumHeight(190)
        for column in dict.fromkeys([*columns, *COLUMNS]):
            self._add(column, column in columns)
        self.question = QLineEdit()
        self.question.setMaxLength(200)
        self.question.setPlaceholderText("A question of your own, such as: Which optimiser?")
        add = _flat("Add", sign="add")
        add.setAutoDefault(False)
        add.clicked.connect(self._add_question)
        hint = QLabel("Each paper is read once, with one request for all columns. A column you add later costs one more for each paper. The whole paper is "
                      "read, also the parts you have not reached yet.")
        hint.setWordWrap(True)
        hint.setProperty("muted", True)
        for label, field in (("Name", self.name), ("Papers", self.picker), ("Columns", self.columns), ("", _row(self.question, add)), ("", hint)):
            self.form.addRow(label, field)

    def _add(self, column: str, ticked: bool) -> None:
        item = QListWidgetItem(column_name(column), self.columns)
        item.setData(_KEY, column)
        item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
        item.setCheckState(Qt.CheckState.Checked if ticked else Qt.CheckState.Unchecked)

    def _add_question(self) -> None:
        text = " ".join(self.question.text().split())
        if text and text not in [self.columns.item(i).data(_KEY) for i in range(self.columns.count())]:
            self._add(text, True)
            self.columns.scrollToBottom()
        self.question.clear()

    def _check(self) -> None:
        self._add_question()                                    # typed, and "Add" forgotten
        super()._check()

    def wrong(self) -> str:
        return ("Give the comparison a name." if not self.name.text().strip() else "Tick at least one paper." if not self.papers() else
                "Tick 50 papers at most." if len(self.papers()) > 50 else "Tick at least one column." if not self.chosen_columns() else
                "Tick 20 columns at most." if len(self.chosen_columns()) > 20 else "")

    def papers(self) -> List[str]:
        """Those that were there keep their order; new ones come after them."""
        ticked = self.picker.ticked()
        return [i for i in self._before if i in ticked] + [i for i in ticked if i not in self._before]

    def chosen_columns(self) -> List[str]:
        items = [self.columns.item(i) for i in range(self.columns.count())]
        return [i.data(_KEY) for i in items if i.checkState() == Qt.CheckState.Checked]


class _Table(QTableWidget):
    resized = Signal()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self.resized.emit()


class CompareWindow(QDialog):
    selected = Signal(str)                      # a comparison
    new_requested = Signal()
    change_requested = Signal()
    delete_requested = Signal()
    refresh_requested = Signal()
    read_requested = Signal()                   # the cards that are missing
    stop_requested = Signal()
    retry_requested = Signal(str)               # doc_id
    again_requested = Signal(str, list)         # doc_id, columns
    edited = Signal(str, str, str)              # doc_id, column, text ("" = take the reader's text away)
    source_requested = Signal(str, dict)        # doc_id, {page, passage, sentence, section}
    open_requested = Signal(str)                # paper_id of a paper that was never opened
    export_requested = Signal()
    review_requested = Signal(dict)             # the collection it was made for, with the papers of the table

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Compare papers")
        self.setModal(False)
        self.resize(1240, 760)
        self.comparison: Optional[dict] = None
        self._reading, self._errors, self._busy = "", {}, False
        self.bylines: Dict[str, str] = {}                       # paper_id -> who and when
        self._chosen: Optional[tuple] = None                    # (doc_id, column) of the cell shown below

        self.box = QComboBox()
        self.box.setMinimumWidth(260)
        self.box.activated.connect(lambda _: self.selected.emit(self.box.currentData()))
        self.new_button, self.change_button = button("New", "add", "Compare other papers"), button("Papers and columns", "edit")
        self.delete_button = button("Delete", "delete", "The table goes; what was read from the papers stays", quiet=True)
        self.export_button = button("Export", "export", "As a Markdown or CSV file")
        self.review_button = button("Write a review", "note", "A draft of a literature review from these papers")
        self.turned = QCheckBox("Papers as columns")
        self.turned.toggled.connect(lambda _: self._fill())
        for b, signal in ((self.new_button, self.new_requested), (self.change_button, self.change_requested), (self.delete_button, self.delete_requested),
                          (self.export_button, self.export_requested)):
            b.clicked.connect(signal.emit)
        self.review_button.clicked.connect(self._review)

        self.table = _Table()
        self.table.resized.connect(self._spread)
        make_rows(self.table, ())
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectItems)
        self.table.setHorizontalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.table.setWordWrap(True)
        self._words = WrapCell(self.table)
        self._words.place_clicked.connect(self._show_place)
        self.table.setItemDelegate(self._words)
        self.table.itemSelectionChanged.connect(self._show_chosen)
        self.table.itemDoubleClicked.connect(lambda _: self.edit())

        self.details = QScrollArea()
        self.details.setWidgetResizable(True)
        self.details.setFrameShape(QFrame.Shape.NoFrame)
        split = QSplitter(Qt.Orientation.Vertical)
        split.addWidget(self.table)
        split.addWidget(self.details)
        split.setSizes([450, 190])
        split.setChildrenCollapsible(False)

        self.closed = Note()
        self.closed.setTextFormat(Qt.TextFormat.RichText)
        self.closed.setTextInteractionFlags(Qt.TextInteractionFlag.LinksAccessibleByMouse | Qt.TextInteractionFlag.LinksAccessibleByKeyboard)
        self.closed.linkActivated.connect(self.open_requested.emit)

        self.status = Note()
        self.cost, self.doing = heading("", "fieldTitle"), heading("", "fieldTitle")
        self.progress = QProgressBar()
        self.progress.setTextVisible(False)
        self.progress.setFixedHeight(9)
        self.read_button, self.stop_button = button("Read papers", main=True), button("Stop", "stop", "After the paper that is being read")
        self.read_button.clicked.connect(self.read_requested.emit)
        self.stop_button.clicked.connect(self.stop_requested.emit)
        self.reading_part = QFrame()
        self.reading_part.setObjectName("actionBar")
        said = QVBoxLayout()
        said.setSpacing(8)
        fill(said, (self.cost, self.doing, self.progress))
        reading = line(said, self.read_button, self.stop_button, spacing=16)
        reading.setStretch(0, 1)
        reading.setContentsMargins(16, 12, 16, 12)
        self.reading_part.setLayout(reading)
        self.hint = QLabel("Each paper is read once, with one request for all columns. Click a cell to see its quotes, or double click to write your own.")
        self.hint.setProperty("muted", True)
        self.hint.setWordWrap(True)
        page(self, "Compare papers", [line(self.box, self.new_button, self.change_button, self.delete_button, self.turned, None, self.export_button, self.review_button),
                                      (split, 1), self.reading_part, self.status, self.closed, self.hint], refresh=self.refresh_requested.emit)
        self.set_comparison(None)

    # ------------------------------------------------------------------ data in
    def set_comparisons(self, found: Sequence[dict], current: str = "") -> None:
        self.box.blockSignals(True)
        self.box.clear()
        for c in found:
            self.box.addItem(c["name"], c["id"])
        self.box.setCurrentIndex(max(0, self.box.findData(current)) if found else -1)
        self.box.blockSignals(False)
        self._buttons()

    def set_comparison(self, comparison: Optional[dict], errors: Optional[Dict[str, str]] = None) -> None:
        """``errors``: doc_id -> why its paper could not be read."""
        if (comparison or {}).get("id") != (self.comparison or {}).get("id"):
            self._chosen = None
        self.comparison, self._errors = comparison, dict(errors or {})
        self._fill()

    def set_reading(self, busy: bool, doc_id: str = "", text: str = "", done: int = 0, of: int = 0) -> None:
        """``busy``: papers are being read; ``doc_id`` is the one it is about, ``done`` of ``of`` are behind it."""
        self._busy, self._reading = busy, doc_id
        self.doing.setText(text if busy else "")
        self.status.setText("" if busy else text)
        self.progress.setRange(0, max(1, of))
        self.progress.setValue(done)
        self._fill()

    def _rows(self) -> List[dict]:
        return [r for r in (self.comparison or {}).get("rows", ()) if r["state"] != "not_opened"]

    def _put(self, paper: int, column: int, what) -> None:
        row, col = (column, paper + 1) if self.turned.isChecked() else (paper, column + 1)
        self.table.setItem(row, col, what) if isinstance(what, QTableWidgetItem) else self.table.setCellWidget(row, col, what)

    def _fill(self) -> None:
        rows, columns = self._rows(), (self.comparison or {}).get("columns", [])
        table, turned = self.table, self.turned.isChecked()
        x, y = table.horizontalScrollBar().value(), table.verticalScrollBar().value()
        table.blockSignals(True)
        table.clear()
        table.setRowCount(len(columns) if turned else len(rows))
        table.setColumnCount(1 + (len(rows) if turned else len(columns)) if rows else 0)
        titles = [r["title"] for r in rows]
        table.setHorizontalHeaderLabels(["", *titles] if turned else ["Paper", *(column_name(c) for c in columns)])
        for n, words in enumerate([column_name(c) for c in columns] if turned else titles):
            by = "" if turned else self.bylines.get(rows[n]["paper_id"], "")
            head = table_cell(words, below=by, parts=[(words, TITLE)] + ([(by, SMALL)] if by else []))
            head.setFlags(Qt.ItemFlag.ItemIsEnabled)
            table.setItem(n, 0, head)
        again = None
        for i, r in enumerate(rows):
            told = False
            for j, column in enumerate(columns):
                cell = r["cells"].get(column)
                words = cell_text(cell)
                item = table_cell(words, "Written by you" if cell and cell["state"] == "by_reader" else "The paper does not say" if cell and cell["state"] == "not_stated"
                                  else "Not read yet" if not words else "", parts=[p[:2] for p in cell_parts(cell)])
                item.setData(_KEY, (r["doc_id"], column))
                if r["state"] == "deleted":
                    item.setFlags(Qt.ItemFlag.ItemIsEnabled)
                    self._say(item, "Document deleted" if j == 0 else "")
                self._put(i, j, item)
                if r["state"] == "ready" and not item.text() and not told:
                    told = True
                    if r["doc_id"] == self._reading:
                        self._say(item, "Reading this paper now")
                    elif r["doc_id"] in self._errors:
                        self._put(i, j, self._failed(r["doc_id"]))
                if (r["doc_id"], column) == self._chosen:
                    again = item
        self._spread()
        if again is not None:
            table.setCurrentItem(again)
        else:
            table.setCurrentItem(None)
            self._chosen = None
        table.blockSignals(False)
        table.horizontalScrollBar().setValue(x)
        table.verticalScrollBar().setValue(y)
        closed = [r for r in (self.comparison or {}).get("rows", ()) if r["state"] == "not_opened"]
        self.closed.setText("Not opened yet, so nothing is filled in: " + ", ".join(
            f"“{html.escape(r['title'])}” <a href='{html.escape(r['paper_id'], quote=True)}'>Open it</a>" for r in closed) if closed else "")
        self._details()
        self._buttons()

    @staticmethod
    def _say(item: QTableWidgetItem, words: str) -> None:
        item.setText(words)
        item.setData(PARTS, [(words, MUTED)] if words else [])

    def _spread(self) -> None:
        """The columns share the width; many of them get what they need to be read, and the table scrolls."""
        count, first = self.table.columnCount(), 150 if self.turned.isChecked() else 220
        for n in range(count):
            self.table.setColumnWidth(n, first if n == 0 else max(210, (self.table.viewport().width() - first) // (count - 1)))
        self.table.resizeRowsToContents()

    def _show_place(self, index, part: int) -> None:
        doc_id, column = index.data(_KEY)
        row = next(r for r in self._rows() if r["doc_id"] == doc_id)
        cell = row["cells"][column]
        self._show_source(doc_id, row["title"], cell["entries"][cell_parts(cell)[part][2]])

    def _show_source(self, doc_id: str, title: str, e: dict) -> None:
        self.source_requested.emit(doc_id, {"page": e["page"], "passage": e["passage"], "sentence": e["quote"], "section": e["section"], "title": title})

    def _review(self) -> None:
        c = self.comparison
        self.review_requested.emit({"id": c["collection_id"], "name": c["name"], "paper_ids": [r["paper_id"] for r in c["rows"] if r["paper_id"]]})

    def _failed(self, doc_id: str) -> QWidget:
        """In the row of a paper that could not be read."""
        text, again = QLabel(f"Not read: {self._errors[doc_id]}"), button("Try again", "reload")
        text.setObjectName("panelError")
        text.setWordWrap(True)
        again.setEnabled(not self._busy)
        again.clicked.connect(lambda: self.retry_requested.emit(doc_id))
        return _page(text, line(again, None))

    def _buttons(self) -> None:
        there, busy = self.comparison is not None, self._busy
        for b in (self.box, self.new_button):
            b.setEnabled(not busy)
        for b in (self.change_button, self.delete_button):
            b.setEnabled(there and not busy)
        self.export_button.setEnabled(there)
        self.review_button.setVisible(there and bool(self.comparison.get("collection_id")))
        self.cost.setText(cost_text(self.comparison) if there and not busy else "")
        self.reading_part.setVisible(busy or bool(self.cost.text()))
        self.hint.setVisible(there)
        for w in (self.cost, self.read_button):
            w.setVisible(not busy)
        for w in (self.doing, self.progress):
            w.setVisible(busy)
        self.read_button.setEnabled(there and bool(self.comparison["missing"]))
        self.stop_button.setVisible(busy)

    # ------------------------------------------------------------------ one cell
    def _show_chosen(self) -> None:
        items = self.table.selectedItems()
        self._chosen = items[0].data(_KEY) if items else None
        self._chosen = tuple(self._chosen) if self._chosen else None        # (Qt hands a tuple back as a list)
        self._details()

    def _cell(self) -> Optional[dict]:
        if not self._chosen:
            return None
        row = next((r for r in self._rows() if r["doc_id"] == self._chosen[0]), None)
        return row["cells"].get(self._chosen[1]) if row and row["state"] == "ready" else None

    def _details(self) -> None:
        cell, ground = self._cell(), QWidget()
        self.details.setWidget(ground)                          # (deletes the page before)
        self.details.setVisible(cell is not None)
        if cell is None:
            return
        box = QVBoxLayout(ground)
        box.setContentsMargins(0, 8, 12, 0)
        box.setSpacing(8)

        def label(text: str, muted: bool = False) -> QLabel:
            w = QLabel(text)
            w.setTextFormat(Qt.TextFormat.PlainText)
            w.setWordWrap(True)
            w.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            w.setProperty("muted", muted)
            return w

        doc_id, column = self._chosen
        title = next(r["title"] for r in self._rows() if r["doc_id"] == doc_id)
        edit = button("Edit", "edit", "Your text is kept, also when the paper is read again")
        edit.clicked.connect(self.edit)
        buttons = [edit]
        if cell["state"] == "by_reader":
            remove = button("Remove my text", "", "The paper can then be read for this again")
            remove.clicked.connect(lambda: self.edited.emit(doc_id, column, ""))
            buttons.append(remove)
        elif cell["state"] != "unread":
            again = button("Read again", "reload", "One request to the model, for this column of this paper")
            again.setEnabled(not self._busy)
            again.clicked.connect(lambda: self.again_requested.emit(doc_id, [column]))
            buttons.append(again)
        head = line(heading(f"{title}: {column_name(column)}", "fieldTitle"), *buttons)
        head.setStretch(0, 1)
        box.addLayout(head)
        if cell["outdated"]:
            box.addWidget(label("Read with an older version of the instructions. “Read again” may find more.", True))
        if cell["state"] in ("unread", "not_stated"):
            box.addWidget(label("Not read yet." if cell["state"] == "unread" else "The paper does not say.", True))
        for e in cell["entries"]:
            box.addWidget(label(e["value"]))
            if e["state"] == "unconfirmed":
                box.addWidget(label("Not confirmed: the model named no words of the paper that are really there. Check it yourself.", True))
            elif e["page"] or e["quote"]:
                place = ", ".join(x for x in (f"page {e['page']}" if e["page"] else "", e["section"]) if x)
                show = button("Show in paper", "open")
                show.clicked.connect(lambda _=False, e=e: self._show_source(doc_id, title, e))
                quote = line(label(f"“{e['quote']}”  ({place})", True), show)
                quote.setStretch(0, 1)
                box.addLayout(quote)
        box.addStretch()

    def edit(self) -> None:
        cell = self._cell()
        if cell is None:
            return
        doc_id, column = self._chosen
        before = "\n".join(e["value"] for e in cell["entries"])
        text, ok = QInputDialog.getMultiLineText(self, column_name(column), "Your text for this cell:", before)
        text = text.strip()
        if ok and text != before and (text or cell["state"] == "by_reader"):
            self.edited.emit(doc_id, column, text)
