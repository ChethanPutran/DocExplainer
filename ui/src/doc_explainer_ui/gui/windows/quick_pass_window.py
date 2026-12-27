"""One page to decide whether a paper deserves more time (docs/design/d23-quick-pass.md). A pure view."""
from __future__ import annotations

import base64
from typing import Optional

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import QDialog, QFrame, QHBoxLayout, QLabel, QPushButton, QScrollArea, QVBoxLayout, QWidget

from ..widgets.common.page import Note, button, fill, heading, line, page, rule
from ..widgets.common.undo_bar import UndoBar
from .compare_window import entry_text
from .research_window import COMPLETED, by_text

COLUMNS = {"problem": "Problem", "method": "Idea", "results": "Results", "limitations": "Limits"}
LET_GO, UNDERSTAND, DEEP = "let_go", "understand", "deep"
SAID = {LET_GO: "Let go", UNDERSTAND: "In your queue, to be understood", DEEP: "In your queue, to be studied deeply"}
WIDEST, HIGHEST = 760, 420                  # of a wide figure, which stands below the points
BESIDE = 440                                # the width of any other, which stands beside them


class QuickPassWindow(QDialog):
    decided = Signal(str)                   # LET_GO | UNDERSTAND | DEEP
    next_requested = Signal()
    undo_requested = Signal()
    open_requested = Signal()
    points_requested = Signal()
    abstracts_requested = Signal()
    source_requested = Signal(dict)         # {page, passage, sentence, section}

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Quick pass")
        self.setModal(False)
        self.resize(1240, 780)
        self.paper: dict = {}
        self.title, self.about = heading("", "bigTitle"), Note()
        self.about.setTextFormat(Qt.TextFormat.PlainText)
        self.left = QLabel("")
        for label in (self.about, self.left):
            label.setProperty("muted", True)
        self.page = QScrollArea()
        self.page.setWidgetResizable(True)
        self.page.setFrameShape(QFrame.Shape.NoFrame)
        self.status = Note()
        self.let_go = button("Let it go", "close", "Out of the queue; it stays in the list as skipped")
        self.understand = button("Understand it", "mode", "In the queue, with the normal depth", main=True)
        self.deep = button("Study it deeply", "research", "In the queue, with the time for a deep reading")
        self.later = button("Decide later", "", "Change nothing and go on", quiet=True)
        for b, choice in ((self.let_go, LET_GO), (self.understand, UNDERSTAND), (self.deep, DEEP)):
            b.clicked.connect(lambda _=False, c=choice: self.decided.emit(c))
        self.later.clicked.connect(self.next_requested.emit)
        question = heading("What now?")
        question.setWordWrap(False)
        page(self, "Quick pass", [self.title, self.about, (self.page, 1), self.status, rule(), line(question, self.let_go, self.understand, self.deep, self.later, None)], (self.left,))
        self.undo = UndoBar(self.page)              # above the page, never above the buttons

    # ------------------------------------------------------------------ data in
    def show_paper(self, paper: dict, left: int) -> None:
        self.paper = paper
        self.title.setText(paper["title"])
        who = by_text(paper["authors"])
        self.about.setText(". ".join(t for t in (", ".join(str(v) for v in (who, paper["year"]) if v),
                                                 f"About {round(paper['estimated_minutes'])} min to read" if paper["estimated_minutes"] else "") if t))
        self.left.setText(f"{left} more in this pass" if left else "The last one of this pass")
        done = paper["status"] in COMPLETED
        self.let_go.setEnabled(not done)
        self.let_go.setToolTip("You finished this paper" if done else "Out of the queue; it stays in the list as skipped")
        self.later.setText("Decide later" if left else "Decide later and close")
        self.set_busy("Loading...")
        self.set_page(None, None)

    def set_busy(self, text: str) -> None:
        self.status.setText(text)

    def set_deciding(self, on: bool) -> None:
        for b in (self.let_go, self.understand, self.deep, self.later):
            b.setEnabled(not on and not (b is self.let_go and self.paper["status"] in COMPLETED))

    def set_page(self, glance: Optional[dict], card: Optional[dict], abstract: str = "") -> None:
        """``glance`` None = nothing is known yet, or the paper was never opened. ``abstract``: from arXiv."""
        opened, body, main = bool(self.paper["doc_id"]), QWidget(), QWidget()
        main.setMaximumWidth(WIDEST)                    # (longer lines are hard to read)
        box, columns = QVBoxLayout(main), QHBoxLayout(body)
        for layout in (box, columns):
            layout.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(10)
        columns.setSpacing(36)
        columns.addWidget(main, 1)
        if glance is not None or abstract:
            self._text(box, "Abstract", abstract or glance["abstract"] or "No abstract was found.")
        if not opened:
            text = "You have not opened this paper yet." + ("" if abstract else " You can look at its abstract first." if self.paper["arxiv_id"] else "")
            self._text(box, "", text, muted=True)
            ask = [self._button("Get abstracts from arXiv", "For this paper and the next ones of this pass. Their arXiv ids are sent to arXiv", self.abstracts_requested)] \
                if self.paper["arxiv_id"] and not abstract else []
            box.addLayout(line(*ask, self._button("Open the paper", "Then its figure, conclusion and main points can be shown here", self.open_requested), None))
        if glance is not None:
            self._points(box, card or {})
            figure = self._figure(glance["figure"]) if glance["figure"] else None
            if figure is not None and figure.wide:
                box.addWidget(figure)
            elif figure is not None:
                columns.addWidget(figure, 0, Qt.AlignmentFlag.AlignTop)
            if glance["conclusion"]:
                self._text(box, "Conclusion", glance["conclusion"])
        columns.addStretch()
        box.addStretch()
        self.page.setWidget(body)

    def _button(self, text: str, tip: str, signal) -> QPushButton:
        out = button(text, "", tip)
        out.clicked.connect(lambda: signal.emit())
        return out

    @staticmethod
    def _text(box: QVBoxLayout, title: str, text: str, muted: bool = False) -> None:
        if title:
            box.addWidget(heading(title))
        label = QLabel(text)
        label.setTextFormat(Qt.TextFormat.PlainText)
        label.setWordWrap(True)
        label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        label.setProperty("muted", muted)
        box.addWidget(label)

    def _figure(self, figure: dict) -> Optional[QWidget]:
        """The picture with its caption. ``wide``: beside the text it would be too small to read."""
        picture = QPixmap()
        if not picture.loadFromData(base64.b64decode(figure["picture"])):
            return None
        out = QWidget()
        out.wide = picture.width() > 1.7 * picture.height()
        widest = WIDEST if out.wide else BESIDE
        if picture.width() > widest or picture.height() > HIGHEST:
            picture = picture.scaled(widest, HIGHEST, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
        box, label = QVBoxLayout(out), QLabel()
        box.setContentsMargins(0, 0, 0, 0)
        label.setPixmap(picture)
        box.addWidget(label)
        self._text(box, "", f"{figure['caption']} (page {figure['page']})", muted=True)
        if not out.wide:
            out.setFixedWidth(max(300, picture.width()))
        return out

    def _points(self, box: QVBoxLayout, cells: dict) -> None:
        read = {c: name for c, name in COLUMNS.items() if c in cells and cells[c]["state"] != "unread"}
        if read:
            fill(box, (heading("Main points"), rule()))
        for column, name in read.items():
            title = heading(name, "fieldTitle")
            title.setFixedWidth(90)
            values = QVBoxLayout()
            values.setSpacing(6)
            for e in cells[column]["entries"] or [None]:
                text = QLabel("Not stated" if e is None else e["value"] if e["page"] else entry_text(e))
                text.setTextFormat(Qt.TextFormat.PlainText)
                text.setWordWrap(True)
                text.setProperty("muted", e is None)
                row = line(text)
                row.setStretch(0, 1)
                if e and e["page"]:
                    go = button(f"page {e['page']}", "", f"“{e['quote']}”")
                    go.setProperty("passage", True)
                    go.clicked.connect(lambda _=False, e=e: self.source_requested.emit({"page": e["page"], "passage": e["passage"] or e["quote"], "sentence": e["quote"], "section": e["section"]}))
                    row.addWidget(go, 0, Qt.AlignmentFlag.AlignTop)
                values.addLayout(row)
            point = QHBoxLayout()
            point.addWidget(title, 0, Qt.AlignmentFlag.AlignTop)
            point.addLayout(values, 1)
            fill(box, (point, rule()))
        if len(read) < len(COLUMNS):
            box.addLayout(line(self._button("Read the main points (1 request)", "Problem, idea, results and limits, with links to the page. They are kept, also for comparisons",
                                            self.points_requested), None))

    # ------------------------------------------------------------------ after a decision
    def offer_undo(self, title: str, choice: str) -> None:
        short = title if len(title) <= 50 else title[:50].rsplit(" ", 1)[0] + "..."
        self.undo.offer(f"{SAID[choice]}: {short}", self.undo_requested.emit)

    def finished(self, count: int) -> None:
        self.title.setText("That was the last one")
        self.about.setText(f"{count} paper{'s' * (count != 1)} decided.")
        self.left.setText("")
        self.status.setText("")
        self.page.setWidget(QWidget())
        for b in (self.let_go, self.understand, self.deep, self.later):
            b.setEnabled(False)
