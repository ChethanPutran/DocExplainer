"""The reader's papers: what to read next, collections and progress.

A pure view: ``set_data`` takes plain dicts, signals say what the reader wants; the window manager talks to the service.
"""
from __future__ import annotations

import datetime as dt
import html
import os
import re
from typing import Dict, Iterable, List, Optional, Sequence

from PySide6.QtCore import QRect, QSize, Qt, Signal
from PySide6.QtGui import QAction, QColor, QFontMetrics, QKeySequence
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFileDialog, QFormLayout, QFrame, QHBoxLayout,
                               QHeaderView, QLabel, QLineEdit, QListWidget, QListWidgetItem, QMenu, QMessageBox,
                               QPushButton, QScrollArea, QSpinBox, QSplitter, QTableWidget, QTableWidgetItem, QTabWidget, QToolButton,
                               QStyledItemDelegate, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget)

from ..styles.icons import ALERT, icon
from ..styles.theme import now
from ..utils import clock
from ..utils.map_layout import by_change, by_prerequisites
from ..utils.paper_link import doi_link, doi_of
from ..utils.paper_suggestions import FOLLOW_UPS, PREREQUISITES, known_as
from ..widgets.common.bar_chart import BarChart
from ..widgets.common.page import ActionBar, button, fill, heading, line, page, tool
from ..widgets.common.paper_map import PaperMap
from ..widgets.common.ribbon import READ, RibbonCell, RibbonLine, draw_ribbon, told
from ..widgets.common.rows import GRIP, TagCell, TitleCell, cell, empty_cell, make_rows, small

QUEUE = ("Paper", "Read", "Time left", "State", "Priority", "Due")          # the columns of each list
PAPERS = ("Paper", "Authors", "Year", "State", "Area", "Queue")
COLLECTION = ("Paper", "Read", "State", "Time left")
COMPLETED = ("read", "understood", "reproduced")
MAP = 3                             # its tab
UNPLACED = "unplaced"
STATUS_TEXT = {"not_started": "Not started", "queued": "In the queue", "in_progress": "Reading", "paused": "Paused", "skimmed": "Skimmed",
               "read": "Read", "understood": "Understood", "reproduced": "Reproduced", "skipped": "Skipped"}
DEPTH_TEXT = {"quick": "Quick look", "normal": "Normal", "deep": "In depth"}
CONTRIBUTIONS = {"new_architecture": "A new architecture", "modified_architecture": "A change to an existing architecture", "objective": "A new training objective",
                 "optimisation": "A new optimisation or training method", "combination": "A new combination of known techniques", "engineering": "An engineering improvement",
                 "benchmark": "A benchmark, dataset or evaluation method", "theory": "Theory or analysis", "survey": "A survey"}
PRIORITY_TEXT = {"high": "High", "normal": "Normal", "low": "Low"}
_ARXIV = re.compile(r"(\d{4}\.\d{4,5}|[a-z-]+(?:\.[a-z]{2})?/\d{7})(?:v\d+)?", re.I)


def duration(minutes: float) -> str:
    minutes = int(round(minutes))
    hours, rest = divmod(minutes, 60)
    return f"{rest} min" if not hours else f"{hours} h" + (f" {rest} min" if rest else "")


def day(text: str) -> str:
    return dt.date.fromisoformat(text).strftime("%d %b %Y") if text else ""


def names(ids: Iterable[str], papers: Dict[str, dict], most: int = 2) -> str:
    found = [papers[i]["title"] for i in ids if i in papers]
    return ", ".join(found[:most]) + (f" and {len(found) - most} more" if len(found) > most else "")


def state_of(paper: dict, papers: Dict[str, dict]) -> tuple:
    """(text, needs attention). Always in words: a colour is not enough."""
    status = paper["status"]
    if status in COMPLETED or status in ("in_progress", "paused", "skimmed", "skipped"):
        return STATUS_TEXT[status], False
    if paper["readiness"] == "blocked":
        return f"Read first: {names(paper['blocked_by'], papers)}", True
    return "Ready", False


def by_text(authors: str) -> str:
    names_ = [a.strip() for a in authors.split(",") if a.strip()]
    return f"{names_[0]} and others" if len(names_) > 3 else ", ".join(names_)


def warnings(read_first: Dict[str, List[str]], papers: Dict[str, dict]) -> Dict[str, str]:
    """What to show for the papers that stand before something they build on."""
    return {i: f"Further down: {names(later, papers)}" for i, later in read_first.items() if later}


def early_text(count: int) -> str:
    return f" {count} stand{'s' * (count == 1)} before a paper to read first." if count else ""


def time_of(paper: dict) -> str:
    if paper["status"] in COMPLETED:
        return f"took {duration(paper['spent_minutes'])}" if paper["spent_minutes"] >= 1 else ""
    left = max(0.0, paper["estimated_minutes"] - paper["spent_minutes"])
    return ("about " if paper["estimate_is_rough"] else "") + duration(left)


# ---------------------------------------------------------------------------------------------- parts
class PaperTable(QTableWidget):
    """Papers in rows. With ``lead``, rows can be dragged (the new order is announced, not applied) and start with a grip or their number."""
    reordered = Signal(list)

    def __init__(self, columns: Sequence[str], lead: str = ""):
        super().__init__()
        self.papers: List[dict] = []
        self.columns, self._lead = columns, lead
        make_rows(self, columns)
        head = self.horizontalHeader()
        for i, column in enumerate(columns):
            head.setSectionResizeMode(i, QHeaderView.ResizeMode.Stretch if i == 0 else QHeaderView.ResizeMode.Interactive if column in ("Read", "State", "Authors") else
                                      QHeaderView.ResizeMode.ResizeToContents)
            if column in ("Read", "State", "Authors"):
                self.setColumnWidth(i, 210)
            kind = {"Paper": TitleCell, "Read": RibbonCell, "State": TagCell}.get(column)
            if kind:
                self.setItemDelegateForColumn(i, kind(self))
        if lead:
            self.setDragDropMode(QAbstractItemView.DragDropMode.InternalMove)
            self.setDragDropOverwriteMode(False)

    def fill(self, papers: Sequence[dict], everything: Dict[str, dict], notes: Optional[Dict[str, str]] = None, areas: Optional[Dict[str, str]] = None) -> None:
        """``notes``: what to say instead of the state; ``areas``: their names."""
        keep = self.selected_id()
        self.papers = list(papers)
        self.setRowCount(len(self.papers))
        for row, paper in enumerate(self.papers):
            text, attention = state_of(paper, everything)
            if notes and paper["id"] in notes:
                text, attention = notes[paper["id"]], True
            below = ", ".join(str(v) for v in (by_text(paper["authors"]), paper["year"] or "") if v)
            area = next((areas[a] for a in paper.get("areas", ()) if a in areas), "") if areas else ""
            for column, name in enumerate(self.columns):
                self.setItem(row, column, {
                    "Paper": lambda: cell(paper["title"], "\n".join(v for v in (paper["title"], paper["authors"], str(paper["year"] or "")) if v),
                                          below="" if "Authors" in self.columns else below, lead=GRIP if self._lead == GRIP else str(row + 1) if self._lead else ""),
                    "Read": lambda: cell(told(*paper.get("read_to", (0, 0)))),
                    "State": lambda: cell(text, tone="warn" if attention else "good" if paper["status"] == "in_progress" else ""),
                    "Time left": lambda: cell(time_of(paper)), "Priority": lambda: cell(PRIORITY_TEXT[paper["priority"]]),
                    "Due": lambda: cell(clock.short_day(dt.date.fromisoformat(paper["deadline"])) if paper["deadline"] else "", day(paper["deadline"])),
                    "Authors": lambda: cell(by_text(paper["authors"]), paper["authors"]), "Year": lambda: cell(str(paper["year"] or "")),
                    "Area": lambda: cell(area or ("" if paper.get("placed") else "Not placed yet")), "Queue": lambda: cell("In queue" if paper["queue_position"] else ""),
                }[name]())
                if name == "Read":
                    self.item(row, column).setData(READ, paper.get("read_to"))
        self.select(keep)

    def selected_id(self) -> Optional[str]:
        row = self.currentRow()
        return self.papers[row]["id"] if 0 <= row < len(self.papers) else None

    def select(self, paper_id: Optional[str]) -> None:
        row = next((r for r, p in enumerate(self.papers) if p["id"] == paper_id), 0 if self.papers else -1)
        if row >= 0:
            self.selectRow(row)

    def move(self, source: int, target: int) -> None:
        """Put the row ``source`` before the row that is now ``target``."""
        ids = [p["id"] for p in self.papers]
        if not 0 <= source < len(ids) or target in (source, source + 1):
            return
        moved = ids.pop(source)
        ids.insert(target - (target > source), moved)
        self.reordered.emit(ids)

    def dropEvent(self, event) -> None:
        at = event.position().toPoint()
        row = self.rowAt(at.y())
        if row < 0:
            row = self.rowCount()
        elif at.y() > self.rowViewportPosition(row) + self.rowHeight(row) / 2:
            row += 1
        event.setDropAction(Qt.DropAction.IgnoreAction)         # Qt must not move the cells itself
        event.accept()
        self.move(self.currentRow(), row)


class CollectionCell(QStyledItemDelegate):
    """A collection in the list at the left: its name, how much of it is finished, and the ribbon."""

    def paint(self, p, option, index) -> None:
        c, t, font = index.data(Qt.ItemDataRole.UserRole + 1), now(), empty_cell(self, p, option, index)
        room, font_ = option.rect.adjusted(12, 9, -12, -9), small(font)
        font.setBold(True)
        metrics, below = QFontMetrics(font), QFontMetrics(font_)
        p.save()
        for f, colour, text, down, m in ((font, t.text_primary, c["name"], 0, metrics), (font_, t.text_secondary, finished_text(c["progress"]), metrics.height() + 3, below)):
            p.setFont(f)
            p.setPen(QColor(colour))
            p.drawText(room.translated(0, down), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop, m.elidedText(text, Qt.TextElideMode.ElideRight, room.width()))
        draw_ribbon(p, QRect(room.left(), room.bottom() - 7, room.width(), 8), (c["progress"]["completed"], max(1, c["progress"]["total"])), option.palette, t.border_color)
        p.restore()

    def sizeHint(self, option, _index) -> QSize:
        return QSize(120, 18 + QFontMetrics(option.font).height() + QFontMetrics(small(option.font)).height() + 17)


def finished_text(progress: dict) -> str:
    total, done = progress["total"], progress["completed"]
    return f"{total} paper{'s' * (total != 1)}, " + ("none" if not done else "all" if done == total else str(done)) + " finished" if total else "No papers yet"


class PaperPicker(QWidget):
    """A list of papers (or documents) to tick, with a search box."""

    def __init__(self, papers: Sequence[dict], ticked: Iterable[str] = ()):
        super().__init__()
        ticked = set(ticked)
        search = QLineEdit()
        search.setPlaceholderText("Search...")
        search.setClearButtonEnabled(True)
        self.list = QListWidget()
        for paper in sorted(papers, key=lambda p: (p["id"] not in ticked, p["title"].lower())):
            item = QListWidgetItem(paper["title"])
            item.setData(Qt.ItemDataRole.UserRole, paper["id"])
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked if paper["id"] in ticked else Qt.CheckState.Unchecked)
            self.list.addItem(item)
        search.textChanged.connect(self._filter)
        box = QVBoxLayout(self)
        box.setContentsMargins(0, 0, 0, 0)
        box.addWidget(search)
        box.addWidget(self.list)

    def _items(self) -> List[QListWidgetItem]:
        return [self.list.item(i) for i in range(self.list.count())]

    def _filter(self, text: str) -> None:
        for item in self._items():
            item.setHidden(text.strip().lower() not in item.text().lower())

    def ticked(self) -> List[str]:
        return [i.data(Qt.ItemDataRole.UserRole) for i in self._items() if i.checkState() == Qt.CheckState.Checked]


def _combo(texts: Dict[str, str], value: str) -> QComboBox:
    box = QComboBox()
    for key, text in texts.items():
        box.addItem(text, key)
    box.setCurrentIndex(max(0, box.findData(value)))
    return box


class _Form(QDialog):
    def __init__(self, title: str, parent=None):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setMinimumWidth(520)
        self.form = QFormLayout()
        self.problem = QLabel("")
        self.problem.setWordWrap(True)
        self.problem.hide()
        self.buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel)
        self.buttons.accepted.connect(self._check)
        self.buttons.rejected.connect(self.reject)
        box = QVBoxLayout(self)
        box.addLayout(self.form)
        box.addWidget(self.problem)
        box.addWidget(self.buttons)

    def _check(self) -> None:
        wrong = self.wrong()
        self.problem.setText(wrong)
        self.problem.setVisible(bool(wrong))
        if not wrong:
            self.accept()

    def wrong(self) -> str:
        return ""

    @staticmethod
    def bad_date(field: QLineEdit) -> str:
        try:
            if field.text().strip():
                dt.date.fromisoformat(field.text().strip())
            return ""
        except ValueError:
            return "Write the date like 2027-01-31."


def _date_field(value: str) -> QLineEdit:
    field = QLineEdit(value)
    field.setPlaceholderText("2027-01-31 (optional)")
    return field


class LinkField(QLineEdit):
    """A link is looked up when it is pasted, or with Enter (which must not save the form)."""
    given = Signal(str)

    def __init__(self, value: str):
        super().__init__(value)
        self._before, self._typing = value, False
        self.setPlaceholderText("Paste a link, an arXiv id or a DOI to fill in the rest")
        self.textEdited.connect(self._edited)

    def setText(self, text: str) -> None:
        super().setText(text)
        self._before = text

    def _edited(self, text: str) -> None:
        before, self._before = self._before, text
        start = len(os.path.commonprefix([before, text]))
        end = len(os.path.commonprefix([before[start:][::-1], text[start:][::-1]]))
        if not self._typing and len(text) > start + end:        # something was put in (not only cut out)
            self.given.emit(text.strip())

    def _type(self, handle, event) -> None:
        self._typing = True
        try:
            handle(event)
        finally:
            self._typing = False

    def keyPressEvent(self, event) -> None:
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            if self.text().strip():
                self.given.emit(self.text().strip())
        elif event.matches(QKeySequence.StandardKey.Paste):
            super().keyPressEvent(event)
        else:
            self._type(super().keyPressEvent, event)

    def inputMethodEvent(self, event) -> None:
        self._type(super().inputMethodEvent, event)


class PaperDialog(_Form):
    """Add a paper by its link or title, or change one."""
    details_wanted = Signal(str)                    # a link; the answer comes to ``set_details`` or ``no_details``

    def __init__(self, papers: Sequence[dict], paper: Optional[dict] = None, needs: Iterable[str] = (), parent=None):
        super().__init__("Edit paper" if paper else "Add a paper", parent)
        p = paper or {}
        self._before, self.is_new = set(needs), paper is None
        self._doi, self._asked = p.get("doi", ""), ""
        self.link, self.look_up = LinkField(p.get("url", "")), _flat("Get details", "Fill in title, authors and year from the paper's page")
        self.look_up.setAutoDefault(False)
        self.link_note = QLabel("")
        self.link_note.setWordWrap(True)
        self.link_note.setProperty("muted", True)
        self.link_note.hide()
        self.link.given.connect(self._look_up)
        self.link.textEdited.connect(self._other_link)
        self.look_up.clicked.connect(lambda: self._look_up(self.link.text().strip()))
        row = QWidget()                 # (addRow with a bare layout leaves it with two owners: a crash when the app ends)
        link_row = QHBoxLayout(row)
        link_row.setContentsMargins(0, 0, 0, 0)
        link_row.addWidget(self.link, 1)
        link_row.addWidget(self.look_up)
        self.form.addRow("Link", row)
        self.form.addRow("", self.link_note)
        self.title, self.authors = QLineEdit(p.get("title", "")), QLineEdit(p.get("authors", ""))
        self.arxiv = QLineEdit(p.get("arxiv_id", ""))
        self.arxiv.setPlaceholderText("1706.03762, or a link to it (optional)")
        self.year = QSpinBox()
        self.year.setRange(0, 2100)
        self.year.setSpecialValueText("Not known")
        self.year.setValue(p.get("year", 0))
        self.status = _combo(STATUS_TEXT, p.get("status", "not_started"))
        self.depth, self.priority = _combo(DEPTH_TEXT, p.get("depth", "normal")), _combo(PRIORITY_TEXT, p.get("priority", "normal"))
        self.deadline = _date_field(p.get("deadline", ""))
        self.picker = PaperPicker([q for q in papers if q["id"] != p.get("id")], self._before)
        self.queue = QCheckBox("Put it in the reading queue")
        self.queue.setChecked(self.is_new)
        self.queue.setVisible(self.is_new)
        for label, field in (("Title", self.title), ("Authors", self.authors), ("Year", self.year), ("arXiv", self.arxiv),
                             ("Status", self.status), ("How closely", self.depth), ("Priority", self.priority), ("Read by", self.deadline),
                             ("Builds on", self.picker), ("", self.queue)):
            self.form.addRow(label, field)
        self.picker.setToolTip("Papers to read before this one")

    def _note(self, text: str) -> None:
        self.link_note.setText(text)
        self.link_note.setVisible(bool(text))

    def _other_link(self, _text: str) -> None:
        if self.is_new:                                             # the DOI is not on screen: it must not stay from another paper
            self._doi = ""

    def _look_up(self, link: str) -> None:
        if link:
            self._asked = link
            self._note("Getting the details...")
            self.details_wanted.emit(link)

    def set_details(self, link: str, found: dict) -> None:
        if link != self._asked:
            return                                                  # another link was pasted meanwhile
        for field, name in ((self.title, "title"), (self.authors, "authors"), (self.arxiv, "arxiv_id"), (self.link, "url")):
            if found[name] or (self.is_new and field is not self.link):         # a known paper keeps what the page does not say
                field.setText(found[name])
        if found["year"] or self.is_new:
            self.year.setValue(found["year"])
        self._doi = found["doi"] or ("" if self.is_new else self._doi)
        missing = [text for text, name in (("the authors", "authors"), ("the year", "year")) if not found[name]]
        self._note("Filled in from the link." + (f" The page does not say {' or '.join(missing)}." if missing else " Check it, then save."))

    def no_details(self, link: str, problem: str) -> None:
        if link == self._asked:
            self._note(problem)

    def wrong(self) -> str:
        if not self.title.text().strip():
            return "Give the title of the paper, or paste its link."
        link = self.link.text().strip()
        if link and not self._url() and not _ARXIV.fullmatch(link):
            return "The link must start with https://."
        if self.arxiv.text().strip() and not _ARXIV.search(self.arxiv.text()):
            return "That is not an arXiv id or link. An example is 1706.03762."
        return self.bad_date(self.deadline)

    def _url(self) -> str:
        link = self.link.text().strip()
        if doi_of(link):
            return doi_link(doi_of(link))
        return link if re.fullmatch(r"https?://\S+", link) else ""

    def fields(self) -> dict:
        arxiv = _ARXIV.search(self.arxiv.text()) or _ARXIV.fullmatch(self.link.text().strip())
        return {"title": self.title.text().strip(), "authors": self.authors.text().strip(), "year": self.year.value(),
                "arxiv_id": arxiv.group(1) if arxiv else "", "status": self.status.currentData(), "depth": self.depth.currentData(),
                "priority": self.priority.currentData(), "deadline": self.deadline.text().strip(),
                "url": self._url(), "doi": self._doi or doi_of(self.link.text())}

    def needs(self) -> tuple:
        """(prerequisites to add, prerequisites to remove)"""
        now = self.picker.ticked()
        return [i for i in now if i not in self._before], sorted(self._before - set(now))


class CollectionDialog(_Form):
    def __init__(self, collection: Optional[dict] = None, parent=None):
        super().__init__("Edit collection" if collection else "New collection", parent)
        c = collection or {}
        self.name, self.objective = QLineEdit(c.get("name", "")), QLineEdit(c.get("objective", ""))
        self.objective.setPlaceholderText("What you want to understand (optional)")
        self.target = _date_field(c.get("target_date", ""))
        for label, field in (("Name", self.name), ("Goal", self.objective), ("Finish by", self.target)):
            self.form.addRow(label, field)

    def wrong(self) -> str:
        return self.bad_date(self.target) if self.name.text().strip() else "Give the collection a name."

    def fields(self) -> dict:
        return {"name": self.name.text().strip(), "objective": self.objective.text().strip(), "target_date": self.target.text().strip()}


class PickDialog(_Form):
    def __init__(self, title: str, papers: Sequence[dict], ticked: Iterable[str] = (), parent=None):
        super().__init__(title, parent)
        self.picker = PaperPicker(papers, ticked)
        self.form.addRow(self.picker)


class SuggestionsDialog(_Form):
    """What a citation index found for one paper. Nothing is ticked at first: the reader decides."""

    def __init__(self, paper: dict, kind: str, source: str, found: Sequence[dict], known: Dict[int, dict], parent=None):
        """``known`` = the rows that are in the reader's list already."""
        super().__init__("Suggested prerequisite papers" if kind == PREREQUISITES else "Suggested follow-up papers", parent)
        self.resize(900, 560)
        self._found = list(found)
        order = "The key ones come first" if any(f["key"] for f in found) else "The most cited come first"
        text = QLabel((f"References of “{paper['title']}”, from {source}. {order}. Tick what you want to read before it." if kind == PREREQUISITES else
                       f"Papers that cite “{paper['title']}”, from {source}. {order}. Tick what you want to read after it."))
        text.setWordWrap(True)
        self.table = QTableWidget(len(self._found), 5)
        self.table.setHorizontalHeaderLabels(("Paper", "Authors", "Year", "Cited by", ""))
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setAlternatingRowColors(True)
        self.table.verticalHeader().hide()
        for row, f in enumerate(self._found):
            note = ", ".join(["key reference"] * (f["key"] and kind == PREREQUISITES) + ["builds closely on it"] * (f["key"] and kind == FOLLOW_UPS)
                             + ["in your list"] * (row in known))
            for column, value in enumerate((f["title"], f["authors"], str(f["year"] or ""), f"{f['citations']:,}", note)):
                item = QTableWidgetItem(value)
                item.setToolTip(value)
                if column == 0:
                    item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                    item.setCheckState(Qt.CheckState.Unchecked)
                if column == 3:
                    item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                self.table.setItem(row, column, item)
        head = self.table.horizontalHeader()
        head.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        head.resizeSection(1, 200)
        for column in (2, 3, 4):
            head.setSectionResizeMode(column, QHeaderView.ResizeMode.ResizeToContents)
        self.queue = QCheckBox("Also put them in the reading queue")
        self.form.addRow(text)
        self.form.addRow(self.table)
        self.form.addRow(self.queue)
        self.buttons.button(QDialogButtonBox.StandardButton.Save).setText("Add ticked papers")

    def ticked(self) -> List[dict]:
        return [f for row, f in enumerate(self._found) if self.table.item(row, 0).checkState() == Qt.CheckState.Checked]

    def wrong(self) -> str:
        return "" if self.ticked() else "Tick at least one paper."


class GroupsDialog(_Form):
    """Suggested groups with their papers. All are ticked: the reader takes out what does not belong, and nothing is saved before that."""

    def __init__(self, groups: Sequence[dict], ungrouped: Sequence[str], title_only: int, papers: Dict[str, dict], parent=None):
        super().__init__("Group my papers", parent)
        self.resize(720, 600)
        self._groups = list(groups)
        rough = (f" {title_only} of them {'are' if title_only != 1 else 'is'} known by title only, so look closely." if title_only else "")
        text = QLabel("These papers are in no collection yet. They were compared by meaning on this computer; nothing was sent anywhere."
                      f"{rough} Untick what does not belong. Double-click the name of a new collection to change it.")
        text.setWordWrap(True)
        self.tree = QTreeWidget()
        self.tree.setHeaderHidden(True)
        self.tree.setExpandsOnDoubleClick(False)                       # a double click edits
        self.tree.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        checkable = Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsUserCheckable
        for g in self._groups:
            top = QTreeWidgetItem(self.tree, [f"Add to “{g['name']}”" if g["collection_id"] else g["name"]])
            top.setFlags(checkable | Qt.ItemFlag.ItemIsAutoTristate | (Qt.ItemFlag.NoItemFlags if g["collection_id"] else Qt.ItemFlag.ItemIsEditable))
            top.setIcon(0, icon("open" if g["collection_id"] else "add"))
            font = top.font(0)
            font.setBold(True)
            top.setFont(0, font)
            for i in g["paper_ids"]:
                item = QTreeWidgetItem(top, [papers[i]["title"]])
                item.setToolTip(0, papers[i]["title"])
                item.setData(0, Qt.ItemDataRole.UserRole, i)
                item.setFlags(checkable)
                item.setCheckState(0, Qt.CheckState.Checked)
        self.tree.expandAll()
        self.form.addRow(text)
        self.form.addRow(self.tree)
        if ungrouped:
            alone = QLabel(f"Fits no group: {names(ungrouped, papers, 5)}.")
            alone.setWordWrap(True)
            self.form.addRow(alone)
        self.buttons.button(QDialogButtonBox.StandardButton.Save).setText("Save collections")

    def chosen(self) -> List[dict]:
        """The groups with something ticked, as they will be saved."""
        out = []
        for row, g in enumerate(self._groups):
            top = self.tree.topLevelItem(row)
            ticked = [top.child(n).data(0, Qt.ItemDataRole.UserRole) for n in range(top.childCount()) if top.child(n).checkState(0) == Qt.CheckState.Checked]
            if ticked:
                out.append({"collection_id": g["collection_id"], "name": g["name"] if g["collection_id"] else top.text(0).strip(), "paper_ids": ticked})
        return out

    def wrong(self) -> str:
        chosen = self.chosen()
        return "Tick at least one paper." if not chosen else "" if all(g["name"] for g in chosen) else "Give every new collection a name."


class ReferencesDialog(_Form):
    """What a BibTeX file holds, before anything of it is saved."""

    def __init__(self, entries: Sequence[dict], collections: Sequence[dict], parent=None):
        super().__init__("Import references", parent)
        self.resize(720, 560)
        count = {s: sum(e["state"] == s for e in entries) for s in ("new", "known", "unreadable")}
        said = [f"{count['new']} new", f"{count['known']} already in your list"] + [f"{count['unreadable']} not readable"] * bool(count["unreadable"])
        text = QLabel(", ".join(said) + ". For papers you have, only empty fields are filled.")
        text.setWordWrap(True)
        self.list = QListWidget()
        for e in entries:
            if e["state"] == "unreadable":
                words, sign = f"Line {e['line']}" + (f" ({e['key']})" if e["key"] else "") + f": {e['problem']}", icon("warning", ALERT)
            else:
                by = ", ".join(x for x in (e["authors"][:80], str(e["year"] or "")) if x)
                words, sign = "\n".join(x for x in (e["title"], by) if x), icon("add" if e["state"] == "new" else "check")
            item = QListWidgetItem(sign, words, self.list)
            item.setToolTip({"new": "New", "known": "Already in your list"}.get(e["state"], "Not readable"))
        self.into = _combo({"": "No collection", **{c["id"]: c["name"] for c in collections}}, "")
        self.form.addRow(text)
        self.form.addRow(self.list)
        self.form.addRow("Put them into", self.into)
        save = self.buttons.button(QDialogButtonBox.StandardButton.Save)
        save.setText("Import")
        save.setEnabled(count["new"] + count["known"] > 0)


class WeeklyChart(BarChart):
    """Minutes read in each of the last weeks."""
    EMPTY = "No reading time yet. It is counted while you read a paper of this list."

    def label(self, i: int) -> str:
        ago = len(self.values) - 1 - i
        if ago == 0:
            return "This week"
        today = clock.today()
        return (today - dt.timedelta(days=today.weekday(), weeks=ago)).strftime("%d %b")

    def text(self, value: float) -> str:
        return duration(value)

    def axis_text(self, value: float) -> str:
        return str(int(round(value)))


def _flat(text: str, tip: str = "", sign: str = "") -> QPushButton:
    button = QPushButton(text)
    button.setProperty("flat", True)
    if sign:
        button.setIcon(icon(sign))
    button.setToolTip(tip)
    return button


def _row(*widgets) -> QHBoxLayout:
    row = QHBoxLayout()
    for w in widgets:
        row.addStretch() if w is None else row.addWidget(w)
    return row


def _page(*parts) -> QWidget:
    page = QWidget()
    box = QVBoxLayout(page)
    for part in parts:
        box.addLayout(part) if isinstance(part, QHBoxLayout) else box.addWidget(part)
    return page


def _tab(*parts) -> QWidget:
    """One tab of the window; see ``fill``."""
    out = QWidget()
    box = QVBoxLayout(out)
    box.setContentsMargins(28, 20, 28, 20)
    box.setSpacing(14)
    fill(box, parts)
    return out


# ---------------------------------------------------------------------------------------------- the window
class ResearchWindow(QDialog):
    refresh_requested = Signal()
    open_requested = Signal(dict)                   # a paper
    add_front_document_requested = Signal()
    library_requested = Signal()
    documents_chosen = Signal(list)                 # document ids
    paper_saved = Signal(str, dict, list, list, bool)   # paper id ("" = new), fields, prerequisites added, removed, put in the queue
    details_requested = Signal(str)                 # a link typed into the paper form; see ``set_details``
    suggestions_requested = Signal(dict, str)       # a paper, PREREQUISITES or FOLLOW_UPS; see ``show_suggestions``
    suggestions_chosen = Signal(str, str, list, bool)   # paper id, PREREQUISITES or FOLLOW_UPS, what was ticked, put in the queue
    status_requested = Signal(str, str)
    delete_requested = Signal(str)
    enqueue_requested = Signal(list)
    dequeue_requested = Signal(str)
    reorder_requested = Signal(list)
    collection_saved = Signal(str, dict)            # collection id ("" = new), fields
    collection_deleted = Signal(str)
    ask_requested = Signal(str, str)                # a collection: id, name
    compare_requested = Signal(dict)                # a collection
    review_requested = Signal(dict)                 # the same: write a literature review
    place_requested = Signal(dict)                  # a paper: where it belongs
    quick_pass_requested = Signal(list)             # papers, in the order to look at them
    areas_requested = Signal()                      # change how the field is divided
    collection_papers_changed = Signal(str, list)
    import_requested = Signal(str)                  # a BibTeX file
    export_requested = Signal(str, str)             # collection id ("" = all), the file
    groups_requested = Signal()                     # see ``show_groups``
    groups_chosen = Signal(list)                    # {collection_id ("" = new), name, paper_ids}

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Research")
        self.setModal(False)
        self.resize(1180, 720)
        self.papers: Dict[str, dict] = {}
        self.queue: List[dict] = []
        self.collections: List[dict] = []
        self.dependencies: List[dict] = []
        self.relations: List[dict] = []
        self.areas: List[dict] = []
        self._unlocked: List[dict] = []
        self.paper_form: Optional[PaperDialog] = None           # while it is open
        self._fits: List[dict] = []                             # collections offered for papers just added

        asks = "Asks Semantic Scholar and OpenAlex, two public indexes. Only this paper's arXiv id, DOI or title is sent."
        self.suggest_before, self.suggest_after = QAction("Suggest prerequisite papers", self), QAction("Suggest follow-up papers", self)
        self.suggest_before.setToolTip(f"What this paper builds on. {asks}")
        self.suggest_after.setToolTip(f"What builds on this paper. {asks}")
        self._asking = False
        self.suggest_before.triggered.connect(lambda: self._suggest(PREREQUISITES))
        self.suggest_after.triggered.connect(lambda: self._suggest(FOLLOW_UPS))

        self.finished_queue, self.finished_open = QPushButton("Add to the queue"), _flat("Open")
        self.finished_queue.clicked.connect(self._queue_unlocked)
        self.finished_open.clicked.connect(lambda: (self.finished_bar.hide(), self.open_requested.emit(self._unlocked[0])))
        self.finished_bar, self.finished_text = self._message_bar(self.finished_queue, self.finished_open)
        self.fits_add = QPushButton("Add")
        self.fits_add.clicked.connect(self._take_fits)
        self.fits_bar, self.fits_text = self._message_bar(self.fits_add)

        self._mores: List[tuple] = []
        self.tabs = QTabWidget()
        self.tabs.addTab(self._queue_tab(), "Reading queue")
        self.tabs.addTab(self._papers_tab(), "All papers")
        self.tabs.addTab(self._collections_tab(), "Collections")
        self.tabs.addTab(self._map_tab(), "Map")
        self.tabs.addTab(self._progress_tab(), "Progress")

        add_menu = QMenu(self)
        add_menu.addAction("The document in front").triggered.connect(lambda: self.add_front_document_requested.emit())
        add_menu.addAction("From the library...").triggered.connect(lambda: self.library_requested.emit())
        add_menu.addAction("By link, arXiv id or title...").triggered.connect(lambda: self._edit_paper(None))
        add_menu.addSeparator()
        self.import_action = add_menu.addAction("Import references (BibTeX)...")
        self.import_action.triggered.connect(self._import)
        self.export_button = button("Export references", "export", "All papers, or the selected collection, as BibTeX for LaTeX or Zotero", quiet=True)
        self.export_button.clicked.connect(self._export)
        self.add_button = button("Add papers", "add")
        self.add_button.setMenu(add_menu)
        self.status = QLabel("")
        self.status.setProperty("muted", True)
        self.status.setWordWrap(True)
        self.status.setContentsMargins(28, 0, 28, 12)
        page(self, "Research", (), (self.export_button, self.add_button), self.refresh_requested.emit, self.tabs)
        messages = _page(self.finished_bar, self.fits_bar)
        messages.layout().setContentsMargins(28, 0, 28, 0)
        self.layout().insertWidget(1, messages)
        self.layout().addWidget(self.status)
        self.tabs.currentChanged.connect(self._update_buttons)
        self._say("")
        self._update_buttons()

    def _say(self, text: str) -> None:
        self.status.setText(text)
        self.status.setVisible(bool(text))              # (no empty line under the lists)

    # ------------------------------------------------------------------ building the tabs
    @staticmethod
    def _message_bar(*buttons: QWidget) -> tuple:
        """(bar, its text): hidden until there is something to say, closed with its cross."""
        bar, text, close = QFrame(), QLabel(""), QToolButton()
        bar.setObjectName("message")
        text.setWordWrap(True)
        close.setIcon(icon("close"))
        close.setToolTip("Close this message")
        close.clicked.connect(bar.hide)
        row = QHBoxLayout(bar)
        row.addWidget(text, 1)
        for w in (*buttons, close):
            row.addWidget(w)
        bar.hide()
        return bar, text

    def _selected(self) -> Optional[dict]:
        """The paper selected in the list in front."""
        lists = (self.queue_table, self.papers_table, self.collection_table)
        front = self.tabs.currentIndex()
        if front == MAP:
            return self.papers.get(self.map.selected_id())
        return self.papers.get(lists[front].selected_id() or "") if front < len(lists) else None

    def _paper_buttons(self, table: PaperTable, main: bool = True) -> List[QPushButton]:
        """The actions every list of papers has."""
        open_, done, edit = button("Open", main=main), button("Mark as read", "check"), button("Edit", "edit")
        place = button("Place", "outline", "Where it belongs, what is new in it and which earlier papers it changes")
        place.clicked.connect(lambda: self._with(table, self.place_requested.emit))
        open_.clicked.connect(lambda: self._with(table, self.open_requested.emit))
        done.clicked.connect(lambda: self._with(table, lambda p: self.status_requested.emit(p["id"], "read")))
        edit.clicked.connect(lambda: self._with(table, self._edit_paper))
        table.itemDoubleClicked.connect(lambda _: self._with(table, self.open_requested.emit))
        table.itemSelectionChanged.connect(self._update_buttons)
        table.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        table.customContextMenuRequested.connect(lambda at: self._menu(table, at))
        return [open_, done, edit, place]

    def _more(self, selected) -> QToolButton:
        """Everything that can be done with the selected paper, as with the right mouse button."""
        more = tool("more", "More for this paper", lambda: None)
        more.setObjectName("more")
        more.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        menu = QMenu(more)
        menu.setToolTipsVisible(True)
        menu.aboutToShow.connect(lambda: (menu.clear(), selected() and self._fill_menu(menu, selected())))
        more.setMenu(menu)
        self._mores.append((more, selected))
        return more

    def _with(self, table: PaperTable, action) -> None:
        paper = self.papers.get(table.selected_id() or "")
        if paper:
            action(paper)

    def _menu(self, table: PaperTable, at) -> None:
        paper = self.papers.get(table.selected_id() or "")
        if paper is None or table.itemAt(at) is None:
            return
        menu = QMenu(self)
        menu.setToolTipsVisible(True)
        self._fill_menu(menu, paper)
        menu.exec(table.viewport().mapToGlobal(at))

    def _fill_menu(self, menu: QMenu, paper: dict) -> None:
        menu.addAction("Open").triggered.connect(lambda: self.open_requested.emit(paper))
        menu.addAction("Edit...").triggered.connect(lambda: self._edit_paper(paper))
        menu.addAction("Quick pass...").triggered.connect(lambda: self.quick_pass_requested.emit([paper]))
        menu.addAction("Place this paper...").triggered.connect(lambda: self.place_requested.emit(paper))
        menu.addAction(self.suggest_before)
        menu.addAction(self.suggest_after)
        states = menu.addMenu("Set status")
        for status, text in STATUS_TEXT.items():
            action = states.addAction(text)
            action.setCheckable(True)
            action.setChecked(status == paper["status"])
            action.triggered.connect(lambda _=False, s=status: self.status_requested.emit(paper["id"], s))
        menu.addSeparator()
        if paper["queue_position"]:
            menu.addAction("Take out of the queue").triggered.connect(lambda: self.dequeue_requested.emit(paper["id"]))
        else:
            menu.addAction("Add to the queue").triggered.connect(lambda: self.enqueue_requested.emit([paper["id"]]))
        menu.addAction("Remove from research...").triggered.connect(lambda: self._delete_paper(paper))

    def _queue_tab(self) -> QWidget:
        self.queue_table = PaperTable(QUEUE, GRIP)
        self.queue_table.reordered.connect(self._reorder_shown)
        self.topic = _combo({"": "All research"}, "")
        self.topic.setToolTip("Show the queue of one collection only")
        self.topic.currentIndexChanged.connect(self._fill_queue)
        self.queue_summary = QLabel("")
        self.queue_summary.setWordWrap(True)
        self.queue_buttons = self._paper_buttons(self.queue_table)
        self.up = tool("up", "Read it earlier", lambda: self.queue_table.move(self.queue_table.currentRow(), self.queue_table.currentRow() - 1))
        self.down = tool("down", "Read it later", lambda: self.queue_table.move(self.queue_table.currentRow(), self.queue_table.currentRow() + 2))
        self.recommended = button("Recommended order", "", "Prerequisites first, then priority, deadline and what each paper unlocks")
        self.take_out = button("Take out", "", "Take it out of the queue; the paper stays in the list", quiet=True)
        self.recommended.clicked.connect(self._recommended_order)
        self.take_out.clicked.connect(lambda: self._with(self.queue_table, lambda p: self.dequeue_requested.emit(p["id"])))
        self.quick = button("Quick pass", "review", "Look at each paper once, from the selected one on, and decide which deserve your time")
        self.quick.clicked.connect(lambda: self.quick_pass_requested.emit(self.queue_table.papers[max(0, self.queue_table.currentRow()):]))
        self.queue_bar = ActionBar(self.up, self.down, *self.queue_buttons, self.take_out, self._more(lambda: self.papers.get(self.queue_table.selected_id() or "")))
        top = line(self.queue_summary, self.topic, self.recommended, self.quick)
        top.setStretch(0, 1)
        return _tab(top, (self.queue_table, 1), self.queue_bar)

    def _papers_tab(self) -> QWidget:
        self.search = QLineEdit()
        self.search.setPlaceholderText("Search titles and authors")
        self.search.setClearButtonEnabled(True)
        self.search.addAction(icon("search"), QLineEdit.ActionPosition.LeadingPosition)
        self.search.setMinimumWidth(240)
        self.search.setMaximumWidth(340)
        self.search.textChanged.connect(self._fill_papers)
        self.show_only = _combo({"": "All papers", "ready": "Ready to read", "blocked": "Something to read first", "in_progress": "Being read",
                                 "completed": "Finished", UNPLACED: "Not placed yet"}, "")
        self.show_only.currentIndexChanged.connect(self._fill_papers)
        self.papers_count = QLabel("")
        self.papers_count.setProperty("muted", True)
        self.papers_table = PaperTable(PAPERS)
        self.papers_buttons = self._paper_buttons(self.papers_table)
        self.to_queue, self.remove = button("Add to the queue", "add"), button("Remove", "delete", "Forget this paper; its document stays", quiet=True)
        self.to_queue.clicked.connect(lambda: self._with(self.papers_table, lambda p: self.enqueue_requested.emit([p["id"]])))
        self.remove.clicked.connect(lambda: self._with(self.papers_table, self._delete_paper))
        self.papers_bar = ActionBar(self.papers_buttons[0], self.to_queue, *self.papers_buttons[1:], self.remove,
                                    self._more(lambda: self.papers.get(self.papers_table.selected_id() or "")))
        return _tab(line(self.search, self.show_only, None, self.papers_count), (self.papers_table, 1), self.papers_bar)

    def _collections_tab(self) -> QWidget:
        self.collection_list = QListWidget()
        self.collection_list.setObjectName("plainList")
        self.collection_list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.collection_list.setItemDelegate(CollectionCell(self.collection_list))
        self.collection_list.currentRowChanged.connect(self._fill_collection)
        new = button("New collection", "add")
        self.edit_collection, self.delete_collection = button("Edit", "edit", quiet=True), button("Delete", "delete", quiet=True)
        new.clicked.connect(lambda: self._edit_collection(None))
        self.edit_collection.clicked.connect(lambda: self._edit_collection(self.collection()))
        self.delete_collection.clicked.connect(self._delete_collection)
        self.group_papers = button("Group my papers", "open", "Suggests collections for the papers that are in none", quiet=True)
        self._grouping = False
        self.group_papers.clicked.connect(self._ask_for_groups)
        hint = QLabel("Compares titles and abstracts on this computer. You decide what is saved.")
        hint.setWordWrap(True)
        hint.setProperty("muted", True)
        left = QWidget()
        left.setFixedWidth(250)
        side = QVBoxLayout(left)
        side.setContentsMargins(0, 0, 0, 0)
        side.setSpacing(8)
        fill(side, ((self.collection_list, 1), line(new, None), line(self.group_papers, None), hint))

        self.collection_name = heading("")
        self.collection_text = QLabel("")
        self.collection_text.setWordWrap(True)
        self.compare_collection = button("Compare papers", "grid", "Its papers side by side: method, data, results, limitations and your own questions", main=True)
        self.write_review = button("Write a review", "note", "A draft of a literature review from its papers, step by step, with a source for each statement")
        self.ask_collection = button("Ask this collection", "ask_library", "One question to all its papers that you have opened")
        self.queue_all = button("Queue all", "add", "Add what is not finished to the reading queue")
        self.compare_collection.clicked.connect(lambda: self.compare_requested.emit(self.collection()))
        self.write_review.clicked.connect(lambda: self.review_requested.emit(self.collection()))
        self.ask_collection.clicked.connect(lambda: self.ask_requested.emit(self.collection()["id"], self.collection()["name"]))
        self.queue_all.clicked.connect(lambda: self.enqueue_requested.emit(self._unfinished()))
        self.collection_table = PaperTable(COLLECTION, "number")
        self.collection_table.reordered.connect(lambda ids: self.collection_papers_changed.emit(self.collection()["id"], ids))
        self.collection_buttons = self._paper_buttons(self.collection_table, main=False)
        self.collection_paper_bar = ActionBar(*self.collection_buttons, self._more(lambda: self.papers.get(self.collection_table.selected_id() or "")))
        self.choose_papers = button("Choose papers")
        self.collection_order = button("Recommended order", "", "Prerequisites first, then priority, deadline and what each paper unlocks")
        self.collection_order.clicked.connect(
            lambda: self.collection_papers_changed.emit(self.collection()["id"], self.collection()["recommended_order"]))
        self.choose_papers.clicked.connect(self._choose_papers)
        self.collection_part, right = QWidget(), QVBoxLayout()
        right.setSpacing(14)
        right.setContentsMargins(0, 0, 0, 0)
        name = line(self.collection_name, self.edit_collection, self.delete_collection)
        name.setStretch(0, 1)
        fill(right, (name, self.collection_text, line(self.compare_collection, self.write_review, self.ask_collection, self.queue_all, None),
                     (self.collection_table, 1), line(self.choose_papers, self.collection_order, None), self.collection_paper_bar))
        self.collection_part.setLayout(right)
        both = line(left, self.collection_part, spacing=28)
        both.setStretch(1, 1)
        return _tab((both, 1))

    def _map_tab(self) -> QWidget:
        self.map = PaperMap()
        self.map.selected.connect(self._show_on_map)
        self.map.opened.connect(lambda i: self.open_requested.emit(self.papers[i]))
        self.map_mode = _combo({"changed": "What changed", "first": "Read first"}, "changed")
        self.map_mode.setToolTip("What changed: years from left to right, a line says what a paper did differently. Read first: prerequisites stand left")
        self.map_topic = _combo({"": "All research"}, "")
        for box in (self.map_mode, self.map_topic):
            box.currentIndexChanged.connect(lambda _: self._fill_map(True))
        self.map_summary, self.map_about = QLabel(""), QLabel("")
        self.map_summary.setWordWrap(True)
        self.map_about.setWordWrap(True)
        self.map_about.setTextFormat(Qt.TextFormat.RichText)
        self.map_about.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.map_open, self.map_place = button("Open", main=True), button("Place", "outline", "Its areas, what is new, and its lines on this map")
        self.map_needs = button("Prerequisites", "edit", "What to read before it: the lines of “Read first”")
        chosen = lambda act: lambda: self._selected() and act(self._selected())  # noqa: E731
        self.map_open.clicked.connect(chosen(self.open_requested.emit))
        self.map_place.clicked.connect(chosen(self.place_requested.emit))
        self.map_needs.clicked.connect(chosen(self._edit_paper))
        self.map_summary.setProperty("muted", True)
        fit, areas = button("Fit", "", "Show all of it. Ctrl and the wheel change the size, dragging moves it"), button("Edit areas", "edit", "Change how you divide the field")
        fit.clicked.connect(self.map.fit)
        areas.clicked.connect(self.areas_requested.emit)
        top = line(self.map_mode, self.map_topic, self.map_summary, fit, areas)
        top.setStretch(2, 1)
        about = QScrollArea()
        about.setWidgetResizable(True)
        about.setFrameShape(QFrame.Shape.NoFrame)
        about.setWidget(self.map_about)
        side = _page(about, line(self.map_open, self.map_place, None, self._more(self._selected)), line(self.map_needs, None))
        side.layout().setStretch(0, 1)
        side.layout().setContentsMargins(20, 0, 0, 0)
        split = QSplitter()
        split.addWidget(self.map)
        split.addWidget(side)
        split.setSizes([940, 300])
        split.setStretchFactor(0, 1)
        split.setChildrenCollapsible(False)
        return _tab(top, (split, 1))

    def _progress_tab(self) -> QWidget:
        self.headline = heading("", "bigTitle")
        self.progress_bar, self.progress_share = RibbonLine(height=16), QLabel("")
        self.progress_share.setProperty("muted", True)
        self.progress_text, self.projection = QLabel(""), QLabel("")
        self.chart = WeeklyChart()
        for label in (self.progress_text, self.projection):
            label.setWordWrap(True)
        ground, box = QWidget(), QVBoxLayout()
        ground.setMaximumWidth(860)                     # (longer lines and wider bars are not easier to read)
        ground.setLayout(box)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(12)
        how_far = line(self.progress_bar, self.progress_share)
        how_far.setStretch(0, 1)
        fill(box, (self.headline, how_far, self.progress_text, self.projection, heading("Minutes read each week"), self.chart))
        self.chart.setMinimumHeight(240)
        left = line(ground, None)
        left.setStretch(0, 1)
        out = _tab(left)
        out.layout().addStretch()
        return out

    # ------------------------------------------------------------------ data in
    def set_data(self, papers: List[dict], dependencies: List[dict], queue: List[dict], collections: List[dict], progress: dict,
                 relations: Sequence[dict] = (), areas: Sequence[dict] = ()) -> None:
        self.papers = {p["id"]: p for p in papers}
        self.dependencies, self.queue, self.collections = dependencies, queue, collections
        self.relations, self.areas = list(relations), list(areas)
        self._fill_topics()
        self._fill_queue()
        self._fill_papers()
        self._fill_collections()
        self._fill_progress(progress)
        self._fill_map()
        self._show_fits()
        self._say("" if papers else "Add your first paper: the document you are reading, one from the library, or a title.")
        self._update_buttons()

    def set_error(self, message: str) -> None:
        self._say(message)

    def show_finished(self, title: str, unlocked: List[dict]) -> None:
        """A paper was completed; offer what can be read because of it."""
        self._unlocked = unlocked
        many = len(unlocked) > 1
        self.finished_text.setText(f"You finished “{title}”. " + (
            f"Now you can read: {names([p['id'] for p in unlocked], {p['id']: p for p in unlocked}, 3)}." if unlocked else "Well done."))
        waiting = [p for p in unlocked if not p["queue_position"]]
        self.finished_queue.setVisible(bool(waiting))
        self.finished_open.setVisible(bool(unlocked))
        self.finished_open.setText("Open the first" if many else "Open")
        self.finished_bar.show()

    def _queue_unlocked(self) -> None:
        self.finished_bar.hide()
        self.enqueue_requested.emit([p["id"] for p in self._unlocked if not p["queue_position"]])

    def _fill_topics(self) -> None:
        keep = self.topic.currentData()
        for box, chosen in ((self.topic, keep), (self.map_topic, self.map_topic.currentData())):
            box.blockSignals(True)
            box.clear()
            box.addItem("All research", "")
            for c in self.collections:
                box.addItem(c["name"], c["id"])
            box.setCurrentIndex(max(0, box.findData(chosen)))
            box.blockSignals(False)

    def _shown_queue(self) -> List[dict]:
        """The queue, or the part of it that belongs to the chosen collection."""
        members = next((c["paper_ids"] for c in self.collections if c["id"] == self.topic.currentData()), None)
        return self.queue if members is None else [q for q in self.queue if q["paper"]["id"] in members]

    def _reorder_shown(self, ids: List[str]) -> None:
        """Papers of other collections keep their places: the shown ones only change places with each other."""
        new = iter(ids)
        self.reorder_requested.emit([next(new) if q["paper"]["id"] in ids else q["paper"]["id"] for q in self.queue])

    def _fill_queue(self, *_) -> None:
        shown = self._shown_queue()
        early = warnings({q["paper"]["id"]: q["read_first"] for q in shown}, self.papers)
        self.queue_table.fill([q["paper"] for q in shown], self.papers, early)
        left = sum(max(0.0, q["paper"]["estimated_minutes"] - q["paper"]["spent_minutes"]) for q in shown)
        self.queue_summary.setText(
            f"{len(shown)} paper{'s' * (len(shown) != 1)}, {duration(left)} of reading left. Drag a row to change the order."
            + early_text(len(early)) if shown else
            "The queue is empty. Add papers to it from All papers." if not self.topic.currentData() else
            f"No paper of {self.topic.currentText()} is in the queue. “Queue all” in Collections adds them.")
        self._update_buttons()

    def _fill_papers(self, *_) -> None:
        words, only = self.search.text().strip().lower(), self.show_only.currentData()
        self.papers_table.fill([p for p in self.papers.values() if words in f"{p['title']} {p['authors']}".lower()
                                and (not p.get("placed") if only == UNPLACED else only in ("", p["readiness"]))], self.papers, areas={a["id"]: a["name"] for a in self.areas})
        shown, all_ = self.papers_table.rowCount(), len(self.papers)
        self.papers_count.setText((f"{shown} of " if shown < all_ else "") + f"{all_} paper{'s' * (all_ != 1)}")
        self._update_buttons()

    def _fill_collections(self) -> None:
        keep = self.collection_list.currentItem()
        keep = keep.data(Qt.ItemDataRole.UserRole) if keep else None
        self.collection_list.blockSignals(True)
        self.collection_list.clear()
        for c in self.collections:
            item = QListWidgetItem(f"{c['name']}\n{finished_text(c['progress'])}")
            item.setData(Qt.ItemDataRole.UserRole + 1, c)
            item.setData(Qt.ItemDataRole.UserRole, c["id"])
            self.collection_list.addItem(item)
        row = next((i for i, c in enumerate(self.collections) if c["id"] == keep), 0 if self.collections else -1)
        self.collection_list.setCurrentRow(row)
        self.collection_list.blockSignals(False)
        self._fill_collection()

    def collection(self) -> Optional[dict]:
        row = self.collection_list.currentRow()
        return self.collections[row] if 0 <= row < len(self.collections) else None

    def _unfinished(self) -> List[str]:
        return [i for i in (self.collection() or {}).get("paper_ids", ()) if i in self.papers and not self.papers[i]["queue_position"]
                and self.papers[i]["status"] not in (*COMPLETED, "skipped")]

    def _fill_collection(self, *_) -> None:
        c = self.collection()
        early = warnings(c["read_first"], self.papers) if c else {}
        self.collection_table.fill([self.papers[i] for i in c["paper_ids"] if i in self.papers] if c else [], self.papers, early)
        self.collection_name.setText(c["name"] if c else "Collections")
        if c is None:
            self.collection_text.setText("A collection groups papers around a goal, in the order you want to learn them.")
        else:
            p = c["progress"]
            self.collection_text.setText("  ".join(t for t in (
                c["objective"], f"{p['completed']} of {p['total']} finished, {duration(p['remaining_minutes'])} left.",
                f"Finish by {day(c['target_date'])}." if c["target_date"] else "",
                f"At your pace: {day(p['projected_date'])}." if p["projected_date"] else "", early_text(len(early)).strip()) if t))
        self._update_buttons()

    def _fill_map(self, fit: bool = False) -> None:
        members = next((c["paper_ids"] for c in self.collections if c["id"] == self.map_topic.currentData()), None)
        papers = [p for p in self.papers.values() if members is None or p["id"] in members]
        changed, inside = self.map_mode.currentData() == "changed", {p["id"] for p in papers}
        if changed:
            links = [r for r in self.relations if r["paper_id"] in inside and r["earlier_id"] in inside]
            layout = by_change(papers, links, self.areas)
            lines = [(r["earlier_id"], r["paper_id"], r["change"] or r["relation"]) for r in links]
        else:
            links = [d for d in self.dependencies if d["state"] == "accepted" and d["paper_id"] in inside and d["prerequisite_id"] in inside]
            layout = by_prerequisites(papers, [(d["paper_id"], d["prerequisite_id"]) for d in links])
            lines = [(d["prerequisite_id"], d["paper_id"], "" if d.get("strength", "required") == "required" else d["strength"]) for d in links]
        first = not self.map.papers
        self.map.set_map(layout, self.papers, lines, {p["id"]: state_of(p, self.papers)[0] for p in papers})
        if (fit or first) and layout.at:
            self.map.fit()
        out = layout.left_out
        self.map_summary.setText(
            "The map is empty. Choose a paper in All papers and press “Place”: its place appears here." if changed and not layout.at else
            "No prerequisites yet. Add them with “Edit” or “Suggest prerequisite papers”." if not layout.at else
            f"{len(layout.at)} paper{'s' * (len(layout.at) != 1)}." + (f" {out} {'not placed yet' if changed else 'without a link'}." if out else ""))
        self._show_on_map(self.map.selected_id())

    def _show_on_map(self, paper_id: str) -> None:
        paper = self.papers.get(paper_id)
        for b in (self.map_open, self.map_place, self.map_needs):
            b.setEnabled(paper is not None)
        if paper is None:
            self.map_about.setText("Click a paper to see its links.")
        else:
            names_ = {a["id"]: a["name"] for a in self.areas}
            title = lambda i: html.escape(self.papers[i]["title"]) if i in self.papers else "?"  # noqa: E731
            parts = [f"<h3>{html.escape(paper['title'])}</h3>", state_of(paper, self.papers)[0],
                     ", ".join(html.escape(names_[a]) for a in paper.get("areas", ()) if a in names_) or "No area yet", CONTRIBUTIONS.get(paper.get("contribution", ""), "")]
            changed = self.map_mode.currentData() == "changed"
            accepted = [{**d, "change": ""} for d in self.dependencies if d["state"] == "accepted"]
            for heading, mine, other in ((("It changed", "paper_id", "earlier_id"), ("Changed by", "earlier_id", "paper_id")) if changed else
                                         (("Read before it", "paper_id", "prerequisite_id"), ("Needed for", "prerequisite_id", "paper_id"))):
                links = [r for r in (self.relations if changed else accepted) if r[mine] == paper_id]
                if links:
                    parts.append(f"<h4>{heading}</h4>" + "".join(
                        f"<p><b>{title(r[other])}</b>{'<br>' + html.escape(r['change']) if r['change'] else ''}</p>" for r in links))
            self.map_about.setText("".join(p if p.startswith("<h") else f"<p>{p}</p>" for p in parts if p))
        self._update_buttons()

    def _fill_progress(self, p: dict) -> None:
        self.headline.setText(f"{p['completed']} of {p['total']} papers finished" if p["total"] else "No papers yet")
        self.progress_bar.show_read(p["completed"], p["total"])
        self.progress_share.setText(f"{round(p['percent'])}%" if p["total"] else "")
        parts = [f"{p['in_progress']} being read", f"{p['blocked']} with something to read first"] + [f"{p['skipped']} skipped"] * bool(p["skipped"])
        self.progress_text.setText(", ".join(parts) + f". {duration(p['spent_minutes'])} read, about {duration(p['remaining_minutes'])} left.")
        self.projection.setText(f"At the pace of the last four weeks you finish on {day(p['projected_date'])}." if p["projected_date"] else
                                "" if not p["remaining"] else "Read a little more and a finishing date appears here.")
        self.chart.set_values(p["weekly_minutes"])

    def _update_buttons(self, *_) -> None:
        if not hasattr(self, "status"):
            return                                                          # still being built
        for b in (self.suggest_before, self.suggest_after):
            b.setEnabled(self._selected() is not None and not self._asking)
        for more, selected in self._mores:
            more.setEnabled(bool(selected()))
        for table, buttons, bar in ((self.queue_table, self.queue_buttons, self.queue_bar), (self.papers_table, self.papers_buttons, self.papers_bar),
                                    (self.collection_table, self.collection_buttons, self.collection_paper_bar)):
            paper = self.papers.get(table.selected_id() or "")
            bar.show_name(paper["title"] if paper else "")
            for b in buttons:
                b.setEnabled(paper is not None)
            buttons[1].setEnabled(paper is not None and paper["status"] not in COMPLETED)
        shown = self._shown_queue()
        row, rows = self.queue_table.currentRow(), len(shown)
        self.up.setEnabled(0 < row < rows)
        self.down.setEnabled(0 <= row < rows - 1)
        self.take_out.setEnabled(0 <= row < rows)
        ranks = [q["recommended_rank"] for q in shown]
        self.recommended.setEnabled(ranks != sorted(ranks))
        paper = self.papers.get(self.papers_table.selected_id() or "")
        self.to_queue.setEnabled(paper is not None and not paper["queue_position"])
        self.remove.setEnabled(paper is not None)
        for b in (self.edit_collection, self.delete_collection, self.choose_papers, self.ask_collection, self.compare_collection, self.write_review):
            b.setEnabled(self.collection() is not None)
        self.export_button.setEnabled(bool(self.papers))
        self.group_papers.setEnabled(bool(self.papers) and not self._grouping)
        c = self.collection()
        self.collection_order.setEnabled(c is not None and c["recommended_order"] != c["paper_ids"])
        self.queue_all.setEnabled(bool(self._unfinished()))

    # ------------------------------------------------------------------ user choices
    def _import(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Import references", "", "BibTeX (*.bib *.bibtex *.txt);;All files (*.*)")
        if path:
            self.import_requested.emit(path)

    def _export(self) -> None:
        """The collection in front, if the reader is looking at one."""
        c = self.collection() if self.tabs.currentIndex() == 2 else None
        name = re.sub(r"[^\w\- ]", "", c["name"]).strip() if c else ""
        path, _ = QFileDialog.getSaveFileName(self, f"Export the references of “{c['name']}”" if c else "Export all references", f"{name or 'references'}.bib", "BibTeX (*.bib)")
        if path:
            self.export_requested.emit(c["id"] if c else "", path if os.path.splitext(path)[1] else path + ".bib")

    def choose_references(self, entries: List[dict]) -> Optional[str]:
        """The collection to put them into ("" = none); None = the reader does not want them."""
        dialog = ReferencesDialog(entries, self.collections, self)
        return dialog.into.currentData() if dialog.exec() == QDialog.DialogCode.Accepted else None

    def _recommended_order(self) -> None:
        self._reorder_shown([q["paper"]["id"] for q in sorted(self._shown_queue(), key=lambda q: q["recommended_rank"])])

    def _edit_paper(self, paper: Optional[dict]) -> None:
        needs = [d["prerequisite_id"] for d in self.dependencies if paper and d["paper_id"] == paper["id"] and d["state"] == "accepted"]
        dialog = self.paper_form = PaperDialog(list(self.papers.values()), paper, needs, self)
        dialog.details_wanted.connect(self.details_requested.emit)
        accepted = dialog.exec() == QDialog.DialogCode.Accepted
        self.paper_form = None                                  # an answer that comes later is dropped
        if accepted:
            self.paper_saved.emit(paper["id"] if paper else "", dialog.fields(), *dialog.needs(), dialog.is_new and dialog.queue.isChecked())

    def set_details(self, link: str, found: Optional[dict], problem: str = "") -> None:
        """The answer to ``details_requested``."""
        if self.paper_form is not None:
            self.paper_form.set_details(link, found) if found else self.paper_form.no_details(link, problem)

    def _suggest(self, kind: str) -> None:
        paper = self._selected()
        if paper and not self._asking:
            self._asking = True
            self._update_buttons()
            self._say(f"Looking for papers that {'come before' if kind == PREREQUISITES else 'follow'} “{paper['title']}”...")
            self.suggestions_requested.emit(paper, kind)

    def show_suggestions(self, paper: dict, kind: str, source: str, found: List[dict]) -> None:
        """The answer to ``suggestions_requested``. Papers that are linked already are left out."""
        self.no_suggestions("")
        if not self.isVisible():
            return                                                          # closed meanwhile
        linked = {d["prerequisite_id"] if kind == PREREQUISITES else d["paper_id"] for d in self.dependencies if d["state"] == "accepted"
                  and d["paper_id" if kind == PREREQUISITES else "prerequisite_id"] == paper["id"]}
        same = [(f, known_as(f, self.papers.values())) for f in found]
        same = [(f, p) for f, p in same if p is None or p["id"] not in linked | {paper["id"]}]
        if not same:
            self._say(f"Every paper that {source} suggests is already linked to “{paper['title']}”.")
            return
        dialog = SuggestionsDialog(paper, kind, source, [f for f, _ in same], {i: p for i, (_, p) in enumerate(same) if p}, self)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self.suggestions_chosen.emit(paper["id"], kind, dialog.ticked(), dialog.queue.isChecked())

    def no_suggestions(self, problem: str) -> None:
        self._asking = False
        self._say(problem)
        self._update_buttons()

    def _ask_for_groups(self) -> None:
        self._grouping = True
        self._update_buttons()
        self._say("Comparing your papers...")
        self.groups_requested.emit()

    def show_groups(self, answer: dict) -> None:
        """The answer to ``groups_requested``."""
        self.no_groups("")
        if not self.isVisible():
            return                                                          # closed meanwhile
        groups = self._still_loose(answer["groups"])
        alone = [i for i in answer["ungrouped"] if i in self.papers]
        if not groups:
            self._say("No groups found: the papers that are in no collection are too different from each other." if alone else
                                "Every paper is in a collection already.")
            return
        dialog = GroupsDialog(groups, alone, answer["title_only"], self.papers, self)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self.groups_chosen.emit(dialog.chosen())

    def no_groups(self, problem: str) -> None:
        self._grouping = False
        self._say(problem)
        self._update_buttons()

    def _still_loose(self, groups: List[dict]) -> List[dict]:
        """Without papers and collections that changed since the groups were worked out."""
        placed, there = {i for c in self.collections for i in c["paper_ids"]}, {c["id"] for c in self.collections}
        left = [{**g, "paper_ids": [i for i in g["paper_ids"] if i in self.papers and i not in placed]} for g in groups
                if not g["collection_id"] or g["collection_id"] in there]
        return [g for g in left if g["paper_ids"]]

    def offer_collections(self, groups: List[dict]) -> None:
        """Existing collections that papers just added seem to belong to."""
        self._fits = groups
        self._show_fits()

    def _show_fits(self) -> None:
        self._fits = self._still_loose(self._fits)
        self.fits_text.setText(" ".join(f"{names(g['paper_ids'], self.papers, 3)} seem{'s' * (len(g['paper_ids']) == 1)} to belong to the collection “{g['name']}”."
                                        for g in self._fits))
        self.fits_add.setText("Add to it" if len(self._fits) == 1 else "Add to them")
        self.fits_bar.setVisible(bool(self._fits))

    def _take_fits(self) -> None:
        self.fits_bar.hide()
        fits, self._fits = self._fits, []
        self.groups_chosen.emit(fits)

    def _sure(self, title: str, question: str) -> bool:
        return QMessageBox.question(self, title, question, QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                                    QMessageBox.StandardButton.No) == QMessageBox.StandardButton.Yes

    def _delete_paper(self, paper: dict) -> None:
        if self._sure("Remove from research", f"Remove “{paper['title']}” from your research?\n\nIts reading time and its links to other papers "
                                              "are deleted. The document stays in the library."):
            self.delete_requested.emit(paper["id"])

    def _edit_collection(self, collection: Optional[dict]) -> None:
        dialog = CollectionDialog(collection, self)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self.collection_saved.emit(collection["id"] if collection else "", dialog.fields())

    def _delete_collection(self) -> None:
        c = self.collection()
        if c and self._sure("Delete collection", f"Delete the collection “{c['name']}”? Its papers stay. Your conversations about it are deleted, too."):
            self.collection_deleted.emit(c["id"])

    def _choose_papers(self) -> None:
        c = self.collection()
        dialog = PickDialog(f"Papers in {c['name']}", list(self.papers.values()), c["paper_ids"], self)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            ticked = dialog.picker.ticked()
            kept = [i for i in c["paper_ids"] if i in ticked]
            self.collection_papers_changed.emit(c["id"], kept + [i for i in self.papers if i in ticked and i not in kept])

    def choose_documents(self, documents: List[dict]) -> None:
        """Documents of the library that are not papers yet."""
        known = {p["doc_id"] for p in self.papers.values()}
        new = [{"id": d["doc_id"], "title": d.get("title") or d.get("filename", "")} for d in documents if d["doc_id"] not in known]
        if not new:
            self._say("Every document of the library is already in your research.")
            return
        dialog = PickDialog("Add from the library", new, (), self)
        if dialog.exec() == QDialog.DialogCode.Accepted and dialog.picker.ticked():
            self.documents_chosen.emit(dialog.picker.ticked())
