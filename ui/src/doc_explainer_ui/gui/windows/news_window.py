"""What happened in the reader's field: issues on the left, one of them on the right (docs/design/d22-news.md). A pure view."""
from __future__ import annotations

import datetime as dt
import html
from typing import Optional

from PySide6.QtCore import Qt, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (QDialog, QFrame, QGridLayout, QHBoxLayout, QLabel, QListWidget, QListWidgetItem, QPushButton, QScrollArea, QSplitter, QVBoxLayout, QWidget)

from .research_window import _flat

TRENDS = {"more": "more than usual", "fewer": "fewer than usual", "same": "about as many as usual"}


def days_text(start: str, end: str) -> str:
    a, b = dt.date.fromisoformat(start), dt.date.fromisoformat(end)
    first = f"{a.day}" if (a.year, a.month) == (b.year, b.month) else f"{a.day} {a:%B}" if a.year == b.year else f"{a.day} {a:%B %Y}"
    return f"{first} to {b.day} {b:%B %Y}"


def growth_text(g: dict) -> str:
    if g["new"] is None:
        return "arXiv did not answer"
    papers = f"{g['new']} new paper{'s' * (g['new'] != 1)}"
    return f"{papers}, {TRENDS[g['trend']]} ({g['usual']})" if g["trend"] else papers


def week_text(w: dict) -> str:
    hours, minutes = divmod(w["minutes"], 60)
    read = f"{hours} h {minutes} min of reading" if hours else f"{minutes} min of reading"
    n, titles = len(w["finished"]), ", ".join(f"“{t}”" for t in w["finished"][:3])
    done = f"finished {titles}{f' and {n - 3} more' if n > 3 else ''}" if n else "no paper finished"
    return f"{read}, {done}, {w['placed']} placed on the map."


class NewsWindow(QDialog):
    shown = Signal(str)                     # an issue the reader looks at now
    make_requested = Signal()
    summary_requested = Signal(str)
    delete_requested = Signal(str)
    open_requested = Signal(dict)           # a paper of an issue: {arxiv_id, title, paper_id}
    add_requested = Signal(dict)
    next_requested = Signal(str)            # a paper id

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("What happened in my field")
        self.setModal(False)
        self.resize(980, 720)
        self.news: dict = {"issues": [], "unread": 0, "due": None, "next_paper": None}
        self._busy = False
        self.list = QListWidget()
        self.list.setMaximumWidth(260)
        self.list.currentRowChanged.connect(lambda _: self._show())
        self.page = QScrollArea()
        self.page.setWidgetResizable(True)
        self.page.setFrameShape(QFrame.Shape.NoFrame)
        split = QSplitter()
        split.addWidget(self.list)
        split.addWidget(self.page)
        split.setStretchFactor(1, 1)
        split.setChildrenCollapsible(False)
        self.status = QLabel("")
        self.status.setWordWrap(True)
        self.make = QPushButton("Make the new issue (1 request)")
        self.write = QPushButton("Write the summary (1 request)")
        self.delete = _flat("Delete", "Take this issue away. Its days do not come again", "delete")
        close = _flat("Close")
        self.make.clicked.connect(self.make_requested.emit)
        self.write.clicked.connect(lambda: self.issue() and self.summary_requested.emit(self.issue()["id"]))
        self.delete.clicked.connect(lambda: self.issue() and self.delete_requested.emit(self.issue()["id"]))
        close.clicked.connect(self.close)
        bottom = QHBoxLayout()
        bottom.addWidget(self.status, 1)
        for b in (self.make, self.write, self.delete, close):
            b.setAutoDefault(False)
            bottom.addWidget(b)
        root = QVBoxLayout(self)
        root.addWidget(split, 1)
        root.addLayout(bottom)
        self._show()

    # ------------------------------------------------------------------ data
    def set_news(self, news: dict) -> None:
        keep, place = (self.issue() or {}).get("id"), self.page.verticalScrollBar().value()
        self.news = news
        self.list.blockSignals(True)
        self.list.clear()
        for i in news["issues"]:
            item = QListWidgetItem(days_text(i["start"], i["end"]) + ("" if i["read"] else "\nNew"))
            if not i["read"]:
                font = item.font()
                font.setBold(True)
                item.setFont(font)
            self.list.addItem(item)
        ids = [i["id"] for i in news["issues"]]
        self.list.setCurrentRow(ids.index(keep) if keep in ids else 0 if ids else -1)
        self.list.blockSignals(False)
        self._show()
        if keep in ids:
            self.page.verticalScrollBar().setValue(place)

    def issue(self) -> Optional[dict]:
        row = self.list.currentRow()
        return self.news["issues"][row] if 0 <= row < len(self.news["issues"]) else None

    def set_status(self, text: str, busy: bool = False) -> None:
        self._busy = busy
        self.status.setText(text)
        self._buttons()

    def _buttons(self) -> None:
        issue = self.issue()
        self.make.setVisible(self.news["due"] is not None)
        self.write.setVisible(issue is not None and issue["summary_state"] == "missing")
        self.delete.setVisible(issue is not None)
        for b in (self.make, self.write, self.delete):
            b.setEnabled(not self._busy)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self._tell()

    def _tell(self) -> None:
        issue = self.issue()
        if self.isVisible() and issue is not None and not issue["read"]:
            self.shown.emit(issue["id"])

    # ------------------------------------------------------------------ one issue
    @staticmethod
    def _label(text: str, kind: str = "", rich: bool = False) -> QLabel:
        label = QLabel(text)
        label.setTextFormat(Qt.TextFormat.RichText if rich else Qt.TextFormat.PlainText)
        label.setWordWrap(True)
        label.setTextInteractionFlags(Qt.TextInteractionFlag.TextBrowserInteraction)
        if kind == "muted":
            label.setProperty("muted", True)
        elif kind:
            label.setStyleSheet({"title": "font-size: 15pt; font-weight: 600;", "heading": "font-size: 12pt; font-weight: 600; margin-top: 10px;", "name": "font-weight: 600;"}[kind])
        return label

    def _show(self) -> None:
        issue, body = self.issue(), QWidget()
        box = QVBoxLayout(body)
        if issue is None:
            box.addWidget(self._label("Nothing yet", "title"))
            box.addWidget(self._label("Once a week (or twice, see Settings > General) a short page appears here: what the most discussed papers were about, how much was written in each of "
                                      "your areas, and which new papers are close to yours. Weeks you miss are not made up for."))
        else:
            self._fill(box, issue)
        box.addStretch()
        self.page.setWidget(body)
        self._buttons()
        self._tell()

    def _fill(self, box: QVBoxLayout, i: dict) -> None:
        box.addWidget(self._label(days_text(i["start"], i["end"]), "title"))
        for s in i["summary"]:
            links = " ".join(f"<a href='https://arxiv.org/abs/{html.escape(p)}' title='{html.escape(i['titles'].get(p, p), quote=True)}'>[{html.escape(p)}]</a>" for p in s["papers"])
            line = self._label(f"{html.escape(s['text'])} <small>{links}</small>", rich=True)
            line.setOpenExternalLinks(True)
            box.addWidget(line)
        if i["summary_state"] == "missing":
            box.addWidget(self._label("The summary could not be written. The rest does not need the model.", "muted"))
        if "papers" in i["missing"]:
            box.addWidget(self._label("Hugging Face did not answer, so the discussed papers are missing.", "muted"))
        if i["discussed"]:
            box.addWidget(self._label("Most discussed", "heading"))
            box.addWidget(self._card(i["discussed"]))
        if i["close"]:
            box.addWidget(self._label("Close to your papers", "heading"))
            for p in i["close"]:
                box.addWidget(self._card(p))
        grown = [g for g in i["growth"] if g["new"] is not None]
        if grown:
            box.addWidget(self._label("New papers in your areas", "heading"))
            grid = QGridLayout()
            grid.setColumnStretch(1, 1)
            grid.setHorizontalSpacing(20)
            for row, g in enumerate(i["growth"]):
                name = self._label(g["name"], "name" if g["trend"] in ("more", "fewer") else "")
                name.setWordWrap(False)
                grid.addWidget(name, row, 0)
                grid.addWidget(self._label(growth_text(g)), row, 1)
            box.addLayout(grid)
        elif "growth" in i["missing"]:
            box.addWidget(self._label("arXiv did not answer, so the growth of your areas is missing.", "muted"))
        box.addWidget(self._label("Your days", "heading"))
        box.addWidget(self._label(week_text(i["week"])))
        if self.news["next_paper"]:
            row, following = QHBoxLayout(), self.news["next_paper"]
            open_ = _flat("Open it", "The first paper of your reading queue that can be read now")
            open_.clicked.connect(lambda: self.next_requested.emit(following["id"]))
            row.addWidget(self._label(f"Next in your queue: “{following['title']}”"), 1)
            row.addWidget(open_)
            box.addLayout(row)
        box.addWidget(self._label("The sentences are written by the language model from titles and abstracts. Votes and comments are those of Hugging Face. They show attention, not quality. New papers are counted on arXiv by the search words of your areas "
                                  "(Research > Map > Edit areas) and compared with the same days of the four weeks before.", "muted"))

    def _card(self, p: dict) -> QFrame:
        card = QFrame()
        card.setObjectName("noteCard")
        box = QVBoxLayout(card)
        box.addWidget(self._label(p["title"], "name"))
        if p["why"]:
            box.addWidget(self._label(p["why"]))
        votes = f"{p['votes']} vote{'s' * (p['votes'] != 1)}, {p['comments']} comment{'s' * (p['comments'] != 1)}"
        box.addWidget(self._label(f"Close to “{p['near_title']}”. {votes}" if p["near_title"] else votes, "muted"))
        row = QHBoxLayout()
        open_ = _flat("Open", "Read it here", "open")
        open_.clicked.connect(lambda: self.open_requested.emit(p))
        page = _flat("arXiv page", "Open its page in the browser", "external")
        page.clicked.connect(lambda: QDesktopServices.openUrl(QUrl(f"https://arxiv.org/abs/{p['arxiv_id']}")))
        add = _flat("In your papers" if p["paper_id"] else "Add to my papers", "Put it at the end of your reading queue", "check" if p["paper_id"] else "add")
        add.setEnabled(not p["paper_id"])
        add.clicked.connect(lambda: (add.setEnabled(False), self.add_requested.emit(p)))
        abstract, own = self._label(p["abstract"]), _flat("Abstract", "The authors' own words")
        abstract.hide()
        own.setCheckable(True)
        own.toggled.connect(abstract.setVisible)
        own.setVisible(bool(p["abstract"]))
        for b in (open_, page, add, own):
            b.setAutoDefault(False)
            row.addWidget(b)
        row.addStretch()
        box.addLayout(row)
        box.addWidget(abstract)
        return card
