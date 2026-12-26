"""Where a paper belongs: the reader's own answer on the left, what was found in the paper on the right (docs/design/d21-place-papers.md).

A pure view: ``set_placement`` takes a plain dict, signals say what the reader wants; ``PaperPlacement`` talks to the service."""
from __future__ import annotations

import html
from typing import Callable, Dict, List, Optional, Sequence

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QPalette
from PySide6.QtWidgets import (QAbstractItemView, QComboBox, QDialog, QFrame, QHBoxLayout, QHeaderView, QInputDialog, QLabel, QLineEdit, QMessageBox,
                               QPlainTextEdit, QScrollArea, QSplitter, QTableWidget, QTableWidgetItem, QToolButton, QVBoxLayout, QWidget, QPushButton)

from ..styles.icons import icon
from ..widgets.sidebar.math_render import typeset
from .research_window import CONTRIBUTIONS, _combo, _flat, _Form, _page, _row

KINDS = {"": "Not decided", **CONTRIBUTIONS}
RELATIONS = {"improves": "improves", "replaces": "replaces", "combines": "builds in", "applies": "applies", "analyses": "analyses"}
RELATION_TIPS = {"improves": "Keeps its idea and removes a weakness", "replaces": "Does the same task with another idea", "combines": "Uses it as one of several parts",
                 "applies": "Uses it, unchanged, for a new task", "analyses": "Explains or examines it"}
MOST_AREAS = 3


class RelationRow(QWidget):
    """One earlier work: which, how, and what changed."""
    removed = Signal(object)

    def __init__(self, papers: Dict[str, str], item: Optional[dict] = None):
        super().__init__()
        item = item or {}
        self._from = item                                       # its quote and page go along
        self.paper = _combo({"": "Choose a paper...", **papers}, item.get("earlier_id", ""))
        self.paper.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.paper.setMinimumContentsLength(16)
        if item.get("title") and not item.get("earlier_id"):
            self.paper.insertItem(1, f"New: {item['title']}", "new")
            self.paper.setCurrentIndex(1)
            self.paper.setToolTip(f"“{item['title']}” is added to your papers when you save")
        self.relation = _combo(RELATIONS, item.get("relation", "improves"))
        for i, tip in enumerate(RELATION_TIPS.values()):
            self.relation.setItemData(i, tip, Qt.ItemDataRole.ToolTipRole)
        self.change = QLineEdit(item.get("change", ""))
        self.change.setMaxLength(120)
        self.change.setPlaceholderText("What changed? For example: linear instead of quadratic in length")
        self.change.setCursorPosition(0)
        remove = QToolButton()
        remove.setIcon(icon("delete"))
        remove.setToolTip("Take this out")
        remove.clicked.connect(lambda: self.removed.emit(self))
        box = QVBoxLayout(self)
        box.setContentsMargins(0, 0, 0, 6)
        first = QHBoxLayout()
        first.addWidget(self.relation)
        first.addWidget(self.paper, 1)
        first.addWidget(remove)
        box.addLayout(first)
        box.addWidget(self.change)

    def value(self) -> Optional[dict]:
        chosen = self.paper.currentData()
        if not chosen:
            return None
        same = chosen == "new" or chosen == self._from.get("earlier_id")
        return {**({"title": self._from["title"]} if chosen == "new" else {"earlier_id": chosen}), "relation": self.relation.currentData(),
                "change": self.change.text().strip(), "quote": self._from.get("quote", "") if same else "", "page": self._from.get("page", 0) if same else 0,
                "source": self._from.get("source", "user") if same else "user"}


class PlaceWindow(QDialog):
    compare_requested = Signal(object, bool)        # the guess (None = skipped, or it is there already), read the paper again
    save_requested = Signal(dict)
    source_requested = Signal(dict)                 # {page, passage, sentence, section}
    open_requested = Signal()
    areas_requested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Place this paper")
        self.setModal(False)
        self.resize(1080, 720)
        self.paper: dict = {}
        self.placement: dict = {}
        self.areas: List[dict] = []
        self._titles: Dict[str, str] = {}
        self._rows: List[RelationRow] = []
        self._busy = False
        self._saved: Optional[dict] = None                      # as it was filled in: to ask before losing changes

        self.title, self.abstract = QLabel(""), QLabel("")
        self.title.setStyleSheet("font-size: 14pt; font-weight: 600;")
        for label in (self.title, self.abstract):
            label.setWordWrap(True)
            label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        about = QScrollArea()
        about.setWidgetResizable(True)
        about.setFrameShape(QFrame.Shape.NoFrame)
        about.setWidget(self.abstract)
        about.setMaximumHeight(130)
        self.hint = QLabel("")
        self.hint.setWordWrap(True)
        self.hint.setProperty("muted", True)

        self.found_body = QWidget()
        self.found = QVBoxLayout(self.found_body)
        split = QSplitter()
        split.addWidget(self._scroll(self._mine()))
        split.addWidget(self._scroll(self.found_body))
        split.setSizes([540, 540])
        split.setChildrenCollapsible(False)

        self.status = QLabel("")
        self.status.setWordWrap(True)
        self.compare = QPushButton("Compare with the paper (1 request)")
        self.skip = _flat("Skip, show me (1 request)", "Read the paper without a guess of your own")
        self.again = _flat("Read again (1 request)", "Ask the model once more; what you wrote stays", "reload")
        self.save = QPushButton("Save")
        close = _flat("Close")
        for b in (self.compare, self.skip, self.again, self.save, close):
            b.setAutoDefault(False)                             # Enter in a field must not cost a request
        self.compare.clicked.connect(lambda: self._ask(self.guess()))
        self.skip.clicked.connect(lambda: self._ask(None))
        self.again.clicked.connect(lambda: self._ask(None, True))
        self.save.clicked.connect(lambda: self.save_requested.emit(self.value()))
        close.clicked.connect(self.close)
        bottom = QHBoxLayout()
        bottom.addWidget(self.status, 1)
        for b in (self.again, self.skip, self.compare, self.save, close):
            bottom.addWidget(b)
        root = QVBoxLayout(self)
        root.addWidget(self.title)
        root.addWidget(about)
        root.addWidget(self.hint)
        root.addWidget(split, 1)
        root.addLayout(bottom)

    @staticmethod
    def _scroll(body: QWidget) -> QScrollArea:
        area = QScrollArea()
        area.setWidgetResizable(True)
        area.setFrameShape(QFrame.Shape.NoFrame)
        area.setWidget(body)
        return area

    @staticmethod
    def _heading(text: str) -> QLabel:
        label = QLabel(text)
        label.setStyleSheet("font-weight: 600;")
        label.setWordWrap(True)
        return label

    def _mine(self) -> QWidget:
        self.mine_title = self._heading("What do you think?")
        self.area_boxes = [QComboBox() for _ in range(MOST_AREAS)]
        for box, tip in zip(self.area_boxes, ("The main area: its row on the map", "Also belongs to", "Also belongs to")):
            box.setToolTip(tip)
            box.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            box.setMinimumContentsLength(10)
        edit = _flat("Edit areas...", "Change how you divide the field", "edit")
        edit.setAutoDefault(False)
        edit.clicked.connect(self.areas_requested.emit)
        self.kind = _combo(KINDS, "")
        self.idea = QPlainTextEdit()
        self.idea.setPlaceholderText("If you take away the new names, what is actually new? One or two sentences.")
        self.idea.setTabChangesFocus(True)
        self.idea.setFixedHeight(96)
        self.equation = QLineEdit()
        self.equation.setPlaceholderText("The key equation, in LaTeX (optional)")
        self.relations = QVBoxLayout()
        add = _flat("Add an earlier paper", "One of your papers that this one starts from or answers", "add")
        add.setAutoDefault(False)
        add.clicked.connect(lambda: self.add_relation())
        areas = QHBoxLayout()
        for box in self.area_boxes:
            areas.addWidget(box, 1)
        body = QWidget()
        box = QVBoxLayout(body)
        for part in (self.mine_title, QLabel("Where does it belong? The main area first."), areas, _row(edit, None), QLabel("What kind of contribution is it?"), self.kind,
                     QLabel("What is new?"), self.idea, QLabel("Key equation"), self.equation, QLabel("Which earlier papers does it change, and how?"), self.relations, _row(add, None)):
            box.addLayout(part) if isinstance(part, (QHBoxLayout, QVBoxLayout)) else box.addWidget(part)
        box.addStretch()
        return body

    # ------------------------------------------------------------------ data in
    def set_placement(self, paper: dict, placement: dict, areas: Sequence[dict], papers: Sequence[dict], keep_mine: bool = False) -> None:
        """``keep_mine``: leave what stands on the left (the reader wrote it, and now sees what was found)."""
        self.paper, self.placement = paper, placement
        self._titles = {p["id"]: p["title"] for p in papers if p["id"] != paper["id"]}
        self.title.setText(paper["title"])
        self.abstract.setText(placement["abstract"] or "The abstract appears here once the paper was opened in the app.")
        chosen = self.guess()["areas"] if keep_mine else None
        self.set_areas(areas, chosen)
        if not keep_mine:
            self._fill(placement["final"] or placement["guess"] or {}, placement)
            self._saved = self.value()
        self._show_found()
        self._update()

    def set_areas(self, areas: Sequence[dict], chosen: Optional[Sequence[str]] = None) -> None:
        chosen = self.guess()["areas"] if chosen is None and self.areas else list(chosen or ())
        self.areas = list(areas)
        for i, box in enumerate(self.area_boxes):
            box.clear()
            box.addItem("Not decided" if i == 0 else "-", "")
            for a in self.areas:
                box.addItem(a["name"], a["id"])
                box.setItemData(box.count() - 1, a["question"], Qt.ItemDataRole.ToolTipRole)
        self._choose_areas([a for a in chosen if a in {x["id"] for x in self.areas}])

    def _choose_areas(self, ids: Sequence[str]) -> None:
        for i, box in enumerate(self.area_boxes):
            box.setCurrentIndex(max(0, box.findData(ids[i])) if i < len(ids) else 0)

    def _fill(self, mine: dict, placement: dict) -> None:
        self._choose_areas(mine.get("areas", ()))
        self.kind.setCurrentIndex(max(0, self.kind.findData(mine.get("kind", ""))))
        self.idea.setPlainText(mine.get("idea", ""))
        self.equation.setText(mine.get("equation", ""))
        self.equation.setCursorPosition(0)
        for row in list(self._rows):
            self._remove(row)
        links = placement["relations"] if placement["final"] else [{**r, "earlier_id": r["paper_id"]} for r in mine.get("earlier", ())]
        for r in links:
            self.add_relation(r)

    def add_relation(self, item: Optional[dict] = None) -> RelationRow:
        row = RelationRow(self._titles, item)
        row.removed.connect(self._remove)
        self._rows.append(row)
        self.relations.addWidget(row)
        return row

    def _remove(self, row: RelationRow) -> None:
        self._rows.remove(row)
        self.relations.removeWidget(row)
        row.hide()
        row.deleteLater()

    # ------------------------------------------------------------------ data out
    def value(self) -> dict:
        links: Dict[str, dict] = {}
        for row in self._rows:
            r = row.value()
            if r:
                links[r.get("earlier_id") or r["title"]] = r
        return {"areas": list(dict.fromkeys(b.currentData() for b in self.area_boxes if b.currentData())), "kind": self.kind.currentData() or "",
                "idea": self.idea.toPlainText().strip(), "equation": self.equation.text().strip(), "relations": list(links.values())}

    def guess(self) -> dict:
        v = self.value()
        return {"areas": v["areas"], "kind": v["kind"], "idea": v["idea"],
                "earlier": [{k: r[k] for k in ("earlier_id", "relation", "change")} for r in v["relations"] if "earlier_id" in r]}

    def _ask(self, guess: Optional[dict], again: bool = False) -> None:
        if guess is not None and not any(guess.values()):
            self.status.setText("Write down a guess first, even a rough one. Or skip it.")
            return
        self.set_busy("Reading the paper. This takes about half a minute...")
        self.compare_requested.emit(guess, again)

    def set_busy(self, text: str) -> None:
        self._busy = True
        self.status.setText(text)
        self._update()

    def set_done(self, text: str = "") -> None:
        self._busy = False
        self.status.setText(text)
        self._update()

    def saved(self) -> None:
        self._saved = self.value()

    def _update(self) -> None:
        found, opened = self.placement.get("found"), bool(self.paper.get("doc_id"))
        for b in (self.compare, self.skip):
            b.setVisible(not found and opened)
            b.setEnabled(not self._busy)
        self.again.setVisible(bool(found) and opened)
        self.again.setEnabled(not self._busy)
        self.save.setEnabled(not self._busy)
        self.save.setProperty("flat", not found and opened)     # the next step stands out
        self.save.style().polish(self.save)
        self.mine_title.setText("Your answer" if found else "What do you think?")
        self.hint.setText("Take over what convinces you, keep the rest as you wrote it, then save. There is no right or wrong here." if found else
                          "First your own guess from the title and the abstract, then compare. Your guess is kept on this computer and is not sent to the model." if opened else
                          "This paper was not opened yet. You can place it yourself; to compare, open it first.")

    # ------------------------------------------------------------------ what was found
    def _show_found(self) -> None:
        while self.found.count():
            item = self.found.takeAt(0)
            if item.widget():
                item.widget().hide()
                item.widget().deleteLater()
        found, guess = self.placement.get("found"), self.placement.get("guess") or {}
        self.found.addWidget(self._heading("Found in the paper"))
        if not found:
            text = QLabel("Appears here after you compare." if self.paper.get("doc_id") else "Open the paper to compare with it.")
            text.setProperty("muted", True)
            self.found.addWidget(text)
            if not self.paper.get("doc_id"):
                open_ = QPushButton("Open the paper")
                open_.setAutoDefault(False)
                open_.clicked.connect(self.open_requested.emit)
                self.found.addWidget(open_)
            self.found.addStretch()
            return
        guessed = bool(guess) and not guess.get("skipped")
        names = {a["id"]: a["name"] for a in self.areas}
        areas = [a for a in found["areas"] if a in names]
        mine = [names[a] for a in guess.get("areas", ()) if a in names]
        self._item("Areas (suggested)", ", ".join(names[a] for a in areas) or "None fits", self._yours(guessed, ", ".join(mine), guess.get("areas") == found["areas"]),
                   (lambda: self._choose_areas(areas)) if areas else None)
        self._item("Kind (suggested)", KINDS[found["kind"]] + (f"<br><i>{html.escape(found['kind_reason'])}</i>" if found["kind_reason"] else ""),
                   self._yours(guessed, KINDS.get(guess.get("kind", ""), "") if guess.get("kind") else "", guess.get("kind") == found["kind"]),
                   (lambda: self.kind.setCurrentIndex(self.kind.findData(found["kind"]))) if found["kind"] else None, rich=True)
        idea = found["idea"]
        if idea["value"]:
            note = f"Uses the paper's own name: {', '.join(found['own_names'])}. How would you say it without?" if found["own_names"] else ""
            self._item("What is new", idea["value"], " ".join(t for t in (self._yours(guessed, guess.get("idea", ""), False), note) if t),
                       lambda: self.idea.setPlainText(idea["value"]), idea)
        equation = found["equation"]
        if equation["latex"]:
            colour = self.palette().color(QPalette.ColorRole.WindowText).name()
            picture = typeset(equation["latex"], 13.0, colour, display=True) or f"<code>{html.escape(equation['latex'])}</code>"
            self._item("Key equation (compare it with the page)", f"{picture}<br>{html.escape(equation['meaning'])}", "", lambda: self.equation.setText(equation["latex"]), equation, rich=True)
        if found["earlier"]:
            self.found.addWidget(self._heading("Earlier papers it changes"))
        elif not found["has_references"]:
            self._item("Earlier papers it changes", "No reference list was found in this document, so none are suggested.", "", None)
        for e in found["earlier"]:
            known = self._titles.get(e["paper_id"], "")
            link = {**e, "earlier_id": e["paper_id"] if known else "", "source": "ai"}
            self._item("", f"{RELATIONS[e['relation']]} <b>{html.escape(known or e['title'])}</b>" + (f"<br>{html.escape(e['change'])}" if e["change"] else ""),
                       "" if known else "Not among your papers", lambda link=link: self._take(link), e, rich=True, take="Take this" if known else "Add to my papers and link")
        self.found.addStretch()

    @staticmethod
    def _yours(guessed: bool, text: str, same: bool) -> str:
        return "" if not guessed else "The same as your guess." if same else f"Your guess: {text}" if text else "You left this open."

    def _take(self, link: dict) -> None:
        """A second click, or a paper that is there already, changes its row instead of adding another."""
        for row in list(self._rows):
            v = row.value()
            if v is None or (link["earlier_id"] and v.get("earlier_id") == link["earlier_id"]) or v.get("title") == link["title"]:
                self._remove(row)
        self.add_relation(link)

    def _item(self, name: str, text: str, note: str, take_over: Optional[Callable[[], None]], place: Optional[dict] = None, rich: bool = False,
              take: str = "Take this") -> None:
        card = QFrame()
        card.setObjectName("noteCard")
        box = QVBoxLayout(card)
        if name:
            box.addWidget(self._heading(name))
        body = QLabel(text)
        body.setTextFormat(Qt.TextFormat.RichText if rich else Qt.TextFormat.PlainText)
        body.setWordWrap(True)
        body.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        box.addWidget(body)
        if note:
            muted = QLabel(note)
            muted.setTextFormat(Qt.TextFormat.PlainText)
            muted.setWordWrap(True)
            muted.setProperty("muted", True)
            box.addWidget(muted)
        row = QHBoxLayout()
        if place is not None and place["page"]:
            show = _flat(f"Page {place['page']}", f"“{place['quote']}”", "forward")
            show.setAutoDefault(False)
            show.clicked.connect(lambda: self.source_requested.emit({"page": place["page"], "passage": place["quote"], "sentence": place["quote"], "section": place["section"]}))
            row.addWidget(show)
        elif place is not None:
            unsure = QLabel("Its quote was not found in the paper")
            unsure.setProperty("muted", True)
            row.addWidget(unsure)
        row.addStretch()
        if take_over is not None:
            button = _flat(take, sign="add" if take != "Take this" else "check")
            button.setAutoDefault(False)
            button.clicked.connect(lambda: take_over())             # (a click brings an argument of its own)
            row.addWidget(button)
        box.addLayout(row)
        self.found.addWidget(card)

    # ------------------------------------------------------------------ leaving
    def may_leave(self) -> bool:
        if self._saved is None or self.value() == self._saved:
            return True
        answer = QMessageBox.question(self, "Place this paper", "Your changes are not saved. Save them?",
                                      QMessageBox.StandardButton.Save | QMessageBox.StandardButton.Discard | QMessageBox.StandardButton.Cancel)
        if answer == QMessageBox.StandardButton.Save:
            self.save_requested.emit(self.value())
        return answer != QMessageBox.StandardButton.Cancel

    def closeEvent(self, event) -> None:
        if self.may_leave():
            self._saved = None
            event.accept()
        else:
            event.ignore()

    def reject(self) -> None:                                   # Escape: as with the button
        self.close()


class AreasDialog(_Form):
    """How the reader divides the field."""

    def __init__(self, areas: Sequence[dict], used: Dict[str, int], parent=None):
        """``used``: area id -> how many papers have it."""
        super().__init__("Areas of my field", parent)
        self.setMinimumSize(860, 460)
        self._used, self.moved = dict(used), {}
        self.table = QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(["Area", "The question it asks", "Search words for the news (sent to arXiv)"])
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.verticalHeader().hide()
        self.table.setColumnWidth(0, 200)
        self.table.setColumnWidth(1, 330)
        self.table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        for a in areas:
            self._add(a)
        add, remove, up, down = _flat("Add", sign="add"), _flat("Remove", sign="delete"), _flat("Up"), _flat("Down")
        for b, act in ((add, lambda: self._new()), (remove, self._remove), (up, lambda: self._move(-1)), (down, lambda: self._move(1))):
            b.setAutoDefault(False)
            b.clicked.connect(act)
        hint = QLabel("Double click to change a field. Search words are used to count new papers for the bell; leave them empty for areas you do not follow. "
                      "Examples: \"state space model\" OR \"linear attention\".")
        hint.setWordWrap(True)
        hint.setProperty("muted", True)
        self.form.addRow(_page(hint, self.table, _row(add, remove, None, up, down)))

    def _add(self, area: dict) -> None:
        row = self.table.rowCount()
        self.table.insertRow(row)
        for column, key in enumerate(("name", "question", "search")):
            item = QTableWidgetItem(area.get(key, ""))
            item.setToolTip(area.get(key, ""))
            if column == 0:
                item.setData(Qt.ItemDataRole.UserRole, area.get("id", ""))
            self.table.setItem(row, column, item)

    def _new(self) -> None:
        self._add({})
        self.table.setCurrentCell(self.table.rowCount() - 1, 0)
        self.table.editItem(self.table.item(self.table.rowCount() - 1, 0))

    def areas(self) -> List[dict]:
        return [{"id": self.table.item(r, 0).data(Qt.ItemDataRole.UserRole) or "", "name": self.table.item(r, 0).text().strip(),
                 "question": self.table.item(r, 1).text().strip(), "search": self.table.item(r, 2).text().strip()} for r in range(self.table.rowCount())]

    def _remove(self) -> None:
        row = self.table.currentRow()
        if row < 0:
            return
        area, others = self.areas()[row], [a for i, a in enumerate(self.areas()) if i != row and a["id"]]
        count = self._used.get(area["id"], 0)
        if count and others:
            choices = ["No area"] + [a["name"] for a in others]
            chosen, ok = QInputDialog.getItem(self, "Remove an area", f"{count} paper{'s' * (count != 1)} belong{'s' * (count == 1)} to “{area['name']}”. Move {'it' if count == 1 else 'them'} to:",
                                              choices, 0, False)
            if not ok:
                return
            into = others[choices.index(chosen) - 1]["id"] if chosen != choices[0] else ""
            for a, b in list(self.moved.items()):
                if b == area["id"]:                             # what was to come here goes along
                    self.moved[a] = into
            self.moved[area["id"]] = into
            if into:
                self._used[into] = self._used.get(into, 0) + count
        self.table.removeRow(row)

    def _move(self, by: int) -> None:
        row, rows = self.table.currentRow(), self.areas()
        if row >= 0 and 0 <= row + by < len(rows):
            rows[row], rows[row + by] = rows[row + by], rows[row]
            self.table.setRowCount(0)
            for a in rows:
                self._add(a)
            self.table.setCurrentCell(row + by, 0)

    def wrong(self) -> str:
        names = [a["name"].lower() for a in self.areas()]
        if not names:
            return "Keep at least one area."
        if not all(names):
            return "Each area needs a name."
        return "Two areas have the same name." if len(set(names)) < len(names) else ""

    def value(self) -> tuple:
        return self.areas(), {a: b for a, b in self.moved.items() if b}
