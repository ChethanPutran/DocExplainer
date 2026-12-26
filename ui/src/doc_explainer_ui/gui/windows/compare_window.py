"""Papers side by side, each cell with its place in the paper (docs/design/d15-compare-papers.md).

A pure view: ``set_comparison`` takes a plain dict, signals say what the reader wants; ``PaperComparisons`` talks to the service."""
from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QDialog, QFrame, QHBoxLayout, QHeaderView, QInputDialog, QLabel, QLineEdit,
                               QListWidget, QListWidgetItem, QPushButton, QScrollArea, QSplitter, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from ..styles.icons import icon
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

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Compare papers")
        self.setModal(False)
        self.resize(1080, 700)
        self.comparison: Optional[dict] = None
        self._reading, self._errors, self._busy = "", {}, False
        self._chosen: Optional[tuple] = None                    # (doc_id, column) of the cell shown below

        self.box = QComboBox()
        self.box.setMinimumWidth(260)
        self.box.activated.connect(lambda _: self.selected.emit(self.box.currentData()))
        self.new_button, self.change_button = _flat("New...", sign="add"), _flat("Papers and columns...", sign="edit")
        self.delete_button = _flat("Delete...", "The table goes; what was read from the papers stays")
        self.turned = QCheckBox("Papers as columns")
        self.turned.toggled.connect(lambda _: self._fill())
        for button, signal in ((self.new_button, self.new_requested), (self.change_button, self.change_requested), (self.delete_button, self.delete_requested)):
            button.clicked.connect(signal.emit)

        self.table = QTableWidget()
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.table.setHorizontalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.table.setWordWrap(True)
        self.table.setTextElideMode(Qt.TextElideMode.ElideNone)
        self.table.verticalHeader().hide()
        self.table.itemSelectionChanged.connect(self._show_chosen)
        self.table.itemDoubleClicked.connect(lambda _: self.edit())

        self.details = QScrollArea()
        self.details.setWidgetResizable(True)
        self.details.setFrameShape(QFrame.Shape.NoFrame)
        split = QSplitter(Qt.Orientation.Vertical)
        split.addWidget(self.table)
        split.addWidget(self.details)
        split.setSizes([450, 170])
        split.setChildrenCollapsible(False)

        self.closed_text = QLabel("Not opened yet. These papers have no text here, so nothing is filled in for them:")
        self.closed_text.setProperty("muted", True)
        self.closed_text.setWordWrap(True)
        self.closed = QListWidget()
        self.closed.setMaximumHeight(68)
        self.open_button = _flat("Open", sign="open")
        self.open_button.clicked.connect(self._open)
        self.closed.itemDoubleClicked.connect(lambda _: self._open())
        self.closed_part = _page(self.closed_text, _row(self.closed, self.open_button))
        self.closed_part.layout().setContentsMargins(0, 0, 0, 0)

        self.status = QLabel("")
        self.status.setWordWrap(True)
        self.cost = QLabel("")
        self.read_button, self.stop_button = QPushButton("Read papers"), _flat("Stop", "After the paper that is being read", "stop")
        self.read_button.clicked.connect(self.read_requested.emit)
        self.stop_button.clicked.connect(self.stop_requested.emit)
        self.export_button, refresh, close = _flat("Export...", sign="export"), _flat("Refresh"), _flat("Close")
        self.export_button.clicked.connect(self.export_requested.emit)
        refresh.clicked.connect(self.refresh_requested.emit)
        close.clicked.connect(self.close)
        for b in (self.new_button, self.change_button, self.delete_button, self.read_button, self.stop_button, self.export_button, refresh, close,
                  self.open_button):
            b.setAutoDefault(False)
        reading = QHBoxLayout()
        reading.addWidget(self.status, 1)
        for w in (self.cost, self.read_button, self.stop_button):
            reading.addWidget(w)
        root = QVBoxLayout(self)
        root.addLayout(_row(self.box, self.new_button, self.change_button, self.delete_button, None, self.turned))
        root.addWidget(split, 1)
        root.addWidget(self.closed_part)
        root.addLayout(reading)
        root.addLayout(_row(self.export_button, None, refresh, close))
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

    def set_reading(self, busy: bool, doc_id: str = "", text: str = "") -> None:
        """``busy``: papers are being read; ``doc_id`` is the one it is about."""
        self._busy, self._reading = busy, doc_id
        self.status.setText(text)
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
        for n, column in enumerate(columns if turned else titles):
            head = QTableWidgetItem(column_name(column) if turned else column)
            head.setFlags(Qt.ItemFlag.ItemIsEnabled)
            font = head.font()
            font.setBold(True)
            head.setFont(font)
            table.setItem(n, 0, head)
        again = None
        for i, r in enumerate(rows):
            told = False
            for j, column in enumerate(columns):
                cell = r["cells"].get(column)
                item = QTableWidgetItem(cell_text(cell))
                item.setData(_KEY, (r["doc_id"], column))
                item.setToolTip("Written by you" if cell and cell["state"] == "by_reader" else "The paper does not say" if cell and cell["state"] == "not_stated"
                                else "Not read yet" if not item.text() else "")
                font = item.font()
                font.setItalic(bool(cell) and cell["state"] in ("not_stated", "by_reader"))
                item.setFont(font)
                if r["state"] == "deleted":
                    item.setFlags(Qt.ItemFlag.ItemIsEnabled)
                    item.setText("Document deleted" if j == 0 else "")
                self._put(i, j, item)
                if r["state"] == "ready" and not item.text() and not told:
                    told = True
                    if r["doc_id"] == self._reading:
                        item.setText("Reading...")
                    elif r["doc_id"] in self._errors:
                        self._put(i, j, self._failed(r["doc_id"]))
                if (r["doc_id"], column) == self._chosen:
                    again = item
        for n in range(table.columnCount()):
            table.setColumnWidth(n, 150 if turned and n == 0 else 190 if n == 0 else 300 if turned else 230)
        table.horizontalHeader().setDefaultAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        table.verticalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        if again is not None:
            table.setCurrentItem(again)
        else:
            table.setCurrentItem(None)
            self._chosen = None
        table.blockSignals(False)
        table.horizontalScrollBar().setValue(x)
        table.verticalScrollBar().setValue(y)
        self.closed.clear()
        for r in (self.comparison or {}).get("rows", ()):
            if r["state"] == "not_opened":
                QListWidgetItem(r["title"], self.closed).setData(_KEY, r["paper_id"])
        self.closed_part.setVisible(self.closed.count() > 0)
        if self.closed.count():
            self.closed.setCurrentRow(0)
        self._details()
        self._buttons()

    def _failed(self, doc_id: str) -> QWidget:
        """In the row of a paper that could not be read."""
        text, button = QLabel(f"Not read: {self._errors[doc_id]}"), _flat("Try again", sign="reload")
        text.setObjectName("panelError")
        text.setWordWrap(True)
        button.setAutoDefault(False)
        button.setEnabled(not self._busy)
        button.clicked.connect(lambda: self.retry_requested.emit(doc_id))
        return _page(text, _row(button, None))

    def _buttons(self) -> None:
        there, busy = self.comparison is not None, self._busy
        for b in (self.box, self.new_button):
            b.setEnabled(not busy)
        for b in (self.change_button, self.delete_button):
            b.setEnabled(there and not busy)
        self.export_button.setEnabled(there)
        self.cost.setText(cost_text(self.comparison) if there and not busy else "")
        self.read_button.setVisible(not busy)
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
        page = QWidget()
        box = QVBoxLayout(page)
        self.details.setWidget(page)                            # (deletes the page before)

        def label(text: str, muted: bool = False) -> QLabel:
            w = QLabel(text)
            w.setTextFormat(Qt.TextFormat.PlainText)
            w.setWordWrap(True)
            w.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            w.setProperty("muted", muted)
            return w

        def line(text: str, muted: bool = False) -> None:
            box.addWidget(label(text, muted))
        cell = self._cell()
        if cell is None:
            line("" if not self._rows() else "Click a cell to see its text, the words of the paper and their place. Double click to write your own.", True)
            box.addStretch()
            return
        doc_id, column = self._chosen
        title = next(r["title"] for r in self._rows() if r["doc_id"] == doc_id)
        edit = _flat("Edit...", "Your text is kept, also when the paper is read again", "edit")
        edit.clicked.connect(self.edit)
        buttons = [edit]
        if cell["state"] == "by_reader":
            remove = _flat("Remove my text", "The paper can then be read for this again")
            remove.clicked.connect(lambda: self.edited.emit(doc_id, column, ""))
            buttons.append(remove)
        elif cell["state"] != "unread":
            again = _flat("Read again", "One request to the model, for this column of this paper", "reload")
            again.setEnabled(not self._busy)
            again.clicked.connect(lambda: self.again_requested.emit(doc_id, [column]))
            buttons.append(again)
        for b in buttons:
            b.setAutoDefault(False)
        head = QHBoxLayout()
        head.addWidget(label(f"{title}: {column_name(column)}", True), 1)
        for b in buttons:
            head.addWidget(b)
        box.addLayout(head)
        if cell["outdated"]:
            line("Read with an older version of the instructions. “Read again” may find more.", True)
        if cell["state"] in ("unread", "not_stated"):
            line("Not read yet." if cell["state"] == "unread" else "The paper does not say.", True)
        for e in cell["entries"]:
            line(e["value"])
            if e["state"] == "unconfirmed":
                line("Not confirmed: the model named no words of the paper that are really there. Check it yourself.", True)
            elif e["page"] or e["quote"]:
                place = ", ".join(x for x in (f"page {e['page']}" if e["page"] else "", e["section"]) if x)
                show = _flat("Show in paper", sign="open")
                show.setAutoDefault(False)
                show.clicked.connect(lambda _=False, e=e: self.source_requested.emit(
                    doc_id, {"page": e["page"], "passage": e["passage"], "sentence": e["quote"], "section": e["section"], "title": title}))
                quote = label(f"“{e['quote']}”  ({place})", True)
                row = QHBoxLayout()
                row.addWidget(quote, 1)
                row.addWidget(show)
                box.addLayout(row)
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

    def _open(self) -> None:
        item = self.closed.currentItem()
        if item is not None:
            self.open_requested.emit(item.data(_KEY))
