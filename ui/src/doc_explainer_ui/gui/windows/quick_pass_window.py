"""One page to decide whether a paper deserves more time (docs/design/d23-quick-pass.md). A pure view."""
from __future__ import annotations

import base64
from typing import Optional

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import QDialog, QFrame, QHBoxLayout, QLabel, QPushButton, QScrollArea, QVBoxLayout, QWidget

from ..widgets.common.undo_bar import UndoBar
from .compare_window import entry_text
from .research_window import COMPLETED, _flat

COLUMNS = {"problem": "Problem", "method": "Idea", "results": "Results", "limitations": "Limits"}
LET_GO, UNDERSTAND, DEEP = "let_go", "understand", "deep"
SAID = {LET_GO: "Let go", UNDERSTAND: "In your queue, to be understood", DEEP: "In your queue, to be studied deeply"}
WIDEST, HIGHEST = 860, 420                  # of the figure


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
        self.resize(960, 760)
        self.paper: dict = {}
        self.title, self.about = QLabel(""), QLabel("")
        self.title.setStyleSheet("font-size: 14pt; font-weight: 600;")
        self.about.setProperty("muted", True)
        for label in (self.title, self.about):
            label.setWordWrap(True)
            label.setTextFormat(Qt.TextFormat.PlainText)
        self.page = QScrollArea()
        self.page.setWidgetResizable(True)
        self.page.setFrameShape(QFrame.Shape.NoFrame)
        self.status = QLabel("")
        self.status.setWordWrap(True)
        self.let_go = _flat("Let it go", "Out of the queue; it stays in the list as skipped")
        self.understand = _flat("Understand it", "In the queue, with the normal depth")
        self.deep = _flat("Study it deeply", "In the queue, with the time for a deep reading")
        self.later = _flat("Decide later", "Change nothing and go on")
        for button, choice in ((self.let_go, LET_GO), (self.understand, UNDERSTAND), (self.deep, DEEP)):
            button.clicked.connect(lambda _=False, c=choice: self.decided.emit(c))
        self.later.clicked.connect(self.next_requested.emit)
        close = _flat("Close")
        close.clicked.connect(self.close)
        question = QLabel("What now?")
        question.setStyleSheet("font-weight: 600;")
        row = QHBoxLayout()
        row.addWidget(question)
        for b in (self.let_go, self.understand, self.deep, self.later):
            row.addWidget(b)
        row.addStretch()
        row.addWidget(close)
        for b in (self.let_go, self.understand, self.deep, self.later, close):
            b.setAutoDefault(False)                     # Enter decides nothing
        root = QVBoxLayout(self)
        root.addWidget(self.title)
        root.addWidget(self.about)
        root.addWidget(self.page, 1)
        root.addWidget(self.status)
        root.addLayout(row)
        self.undo = UndoBar(self.page)              # above the page, never above the buttons

    # ------------------------------------------------------------------ data in
    def show_paper(self, paper: dict, left: int) -> None:
        self.paper = paper
        self.title.setText(paper["title"])
        who = paper["authors"].split(",")[0].strip() + (" and others" if "," in paper["authors"] else "")
        self.about.setText(". ".join(t for t in (who, str(paper["year"] or ""), f"about {round(paper['estimated_minutes'])} min to read" if paper["estimated_minutes"] else "",
                                                 f"{left} more in this pass" if left else "") if t))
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
        body = QWidget()
        box = QVBoxLayout(body)
        opened = bool(self.paper["doc_id"])
        if glance is not None or abstract:
            self._text(box, "Abstract", abstract or glance["abstract"] or "No abstract was found.")
        if not opened:
            text = "You have not opened this paper yet." + ("" if abstract else " You can look at its abstract first." if self.paper["arxiv_id"] else "")
            self._text(box, "", text, muted=True)
            row = QHBoxLayout()
            if self.paper["arxiv_id"] and not abstract:
                row.addWidget(self._button("Get abstracts from arXiv", "For this paper and the next ones of this pass. Their arXiv ids are sent to arXiv", self.abstracts_requested, main=True))
            row.addWidget(self._button("Open the paper", "Then its figure, conclusion and main points can be shown here", self.open_requested))
            row.addStretch()
            box.addLayout(row)
        if glance is not None:
            if glance["figure"]:
                self._figure(box, glance["figure"])
            self._points(box, card or {})
            if glance["conclusion"]:
                self._text(box, "Conclusion", glance["conclusion"])
        box.addStretch()
        self.page.setWidget(body)

    def _button(self, text: str, tip: str, signal, main: bool = False) -> QPushButton:
        button = QPushButton(text) if main else _flat(text)
        button.setToolTip(tip)
        button.setAutoDefault(False)
        button.clicked.connect(lambda: signal.emit())
        return button

    @staticmethod
    def _text(box: QVBoxLayout, heading: str, text: str, muted: bool = False) -> None:
        if heading:
            title = QLabel(heading)
            title.setStyleSheet("font-size: 12pt; font-weight: 600; margin-top: 8px;")
            box.addWidget(title)
        label = QLabel(text)
        label.setTextFormat(Qt.TextFormat.PlainText)
        label.setWordWrap(True)
        label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        label.setProperty("muted", muted)
        box.addWidget(label)

    def _figure(self, box: QVBoxLayout, figure: dict) -> None:
        picture = QPixmap()
        if not picture.loadFromData(base64.b64decode(figure["picture"])):
            return
        if picture.width() > WIDEST or picture.height() > HIGHEST:
            picture = picture.scaled(WIDEST, HIGHEST, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
        self._text(box, "Main figure", "")
        label = QLabel()
        label.setPixmap(picture)
        box.addWidget(label)
        self._text(box, "", f"{figure['caption']} (page {figure['page']})", muted=True)

    def _points(self, box: QVBoxLayout, cells: dict) -> None:
        if any(c not in cells or cells[c]["state"] == "unread" for c in COLUMNS):
            row = QHBoxLayout()
            row.addWidget(self._button("Read the main points (1 request)", "Problem, idea, results and limits, with links to the page. They are kept, also for comparisons", self.points_requested))
            row.addStretch()
            box.addLayout(row)
        for column, name in COLUMNS.items():
            cell = cells.get(column)
            if cell is None or cell["state"] == "unread":
                continue
            self._text(box, name, "" if cell["entries"] else "Not stated")
            for e in cell["entries"]:
                row = QHBoxLayout()
                text = QLabel(e["value"] if e["page"] else entry_text(e))
                text.setTextFormat(Qt.TextFormat.PlainText)
                text.setWordWrap(True)
                row.addWidget(text, 1)
                if e["page"]:
                    go = _flat(f"Page {e['page']}", f"“{e['quote']}”")
                    go.setAutoDefault(False)
                    go.clicked.connect(lambda _=False, e=e: self.source_requested.emit({"page": e["page"], "passage": e["passage"] or e["quote"], "sentence": e["quote"], "section": e["section"]}))
                    row.addWidget(go)
                box.addLayout(row)

    # ------------------------------------------------------------------ after a decision
    def offer_undo(self, title: str, choice: str) -> None:
        short = title if len(title) <= 50 else title[:50].rsplit(" ", 1)[0] + "..."
        self.undo.offer(f"{SAID[choice]}: {short}", self.undo_requested.emit)

    def finished(self, count: int) -> None:
        self.title.setText("That was the last one")
        self.about.setText(f"{count} paper{'s' * (count != 1)} decided.")
        self.status.setText("")
        self.page.setWidget(QWidget())
        for b in (self.let_go, self.understand, self.deep, self.later):
            b.setEnabled(False)
