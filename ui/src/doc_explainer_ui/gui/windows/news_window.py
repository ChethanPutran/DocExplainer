"""What happened in the reader's field: issues on the left, one of them on the right (docs/design/d22-news.md). A pure view."""
from __future__ import annotations

import datetime as dt
import html
from typing import Optional

from PySide6.QtCore import Qt, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QDialog, QFrame, QHBoxLayout, QLabel, QListWidget, QListWidgetItem, QScrollArea, QVBoxLayout, QWidget

from ..widgets.common.page import button, fill, heading, line, page, rule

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
        self.setWindowTitle("News of my field")
        self.setModal(False)
        self.resize(1180, 760)
        self.news: dict = {"issues": [], "unread": 0, "due": None, "next_paper": None}
        self._busy = False
        self.list = QListWidget()
        self.list.setObjectName("plainList")
        self.list.setFixedWidth(230)
        self.list.setWordWrap(True)
        self.list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.list.currentRowChanged.connect(lambda _: self._show())
        self.page = QScrollArea()
        self.page.setWidgetResizable(True)
        self.page.setFrameShape(QFrame.Shape.NoFrame)
        both = line(self.list, self.page, spacing=28)
        both.setStretch(1, 1)
        self.status = QLabel("")
        self.status.setWordWrap(True)
        self.status.hide()
        self.make = button("Make the new issue (1 request)", "bell", main=True)
        self.write = button("Write the summary (1 request)", "edit")
        self.delete = button("Delete", "delete", "Take this issue away. Its days do not come again", quiet=True)
        self.make.clicked.connect(self.make_requested.emit)
        self.write.clicked.connect(lambda: self.issue() and self.summary_requested.emit(self.issue()["id"]))
        self.delete.clicked.connect(lambda: self.issue() and self.delete_requested.emit(self.issue()["id"]))
        page(self, "News of my field", [self.status, (both, 1)], (self.delete, self.write, self.make))
        self._show()

    # ------------------------------------------------------------------ data
    def set_news(self, news: dict) -> None:
        keep, place = (self.issue() or {}).get("id"), self.page.verticalScrollBar().value()
        self.news = news
        self.list.blockSignals(True)
        self.list.clear()
        for i in news["issues"]:
            item = QListWidgetItem(days_text(i["start"], i["end"]) + ("\nRead" if i["read"] else "\nNew"))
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
        self.status.setVisible(bool(text))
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
            label.setObjectName({"title": "bigTitle", "heading": "sectionTitle", "name": "fieldTitle"}[kind])
        return label

    def _show(self) -> None:
        issue, body = self.issue(), QWidget()
        if issue is None:
            box = QVBoxLayout(body)
            box.setContentsMargins(0, 0, 0, 0)
            text = self._label("Once a week (or twice, see Settings > General) a short page appears here: what the most discussed papers were about, how much was written in each of "
                               "your areas, and which new papers are close to yours. Weeks you miss are not made up for.")
            text.setMaximumWidth(680)
            fill(box, (self._label("Nothing yet", "title"), text))
            box.addStretch()
        else:
            main, side = QWidget(), QWidget()
            main.setMaximumWidth(720)                   # (longer lines are hard to read)
            side.setFixedWidth(290)
            boxes = QVBoxLayout(main), QVBoxLayout(side)
            for box in boxes:
                box.setContentsMargins(0, 0, 0, 0)
                box.setSpacing(10)
            self._fill(*boxes, issue)
            for box in boxes:
                box.addStretch()
            row = QHBoxLayout(body)
            row.setContentsMargins(0, 0, 12, 0)
            row.setSpacing(36)
            row.addWidget(main, 1)
            row.addWidget(side)
            row.addStretch()
        self.page.setWidget(body)
        self._buttons()
        self._tell()

    def _fill(self, box: QVBoxLayout, side: QVBoxLayout, i: dict) -> None:
        box.addWidget(self._label(days_text(i["start"], i["end"]), "title"))
        for s in i["summary"]:
            links = " ".join(f"<a href='https://arxiv.org/abs/{html.escape(p)}' title='{html.escape(i['titles'].get(p, p), quote=True)}'>[{html.escape(p)}]</a>" for p in s["papers"])
            text = self._label(f"{html.escape(s['text'])} <small>{links}</small>", rich=True)
            text.setOpenExternalLinks(True)
            box.addWidget(text)
        if i["summary_state"] == "missing":
            box.addWidget(self._label("The summary could not be written. The rest does not need the model.", "muted"))
        if "papers" in i["missing"]:
            box.addWidget(self._label("Hugging Face did not answer, so the discussed papers are missing.", "muted"))
        for name, papers in (("Most discussed", [i["discussed"]] if i["discussed"] else []), ("Close to your papers", i["close"])):
            if papers:
                box.addSpacing(10)
                fill(box, (self._label(name, "heading"), rule()))
            for p in papers:
                box.addWidget(self._card(p))
        box.addSpacing(10)
        box.addWidget(self._label("The sentences are written by the language model from titles and abstracts. Votes and comments are those of Hugging Face. They show attention, not quality. New papers are counted on arXiv by the search words of your areas "
                                  "(Research > Map > Edit areas) and compared with the same days of the four weeks before.", "muted"))

        if any(g["new"] is not None for g in i["growth"]):
            fill(side, (self._label("New papers in your areas", "heading"), rule()))
            for g in i["growth"]:
                fill(side, (self._label(g["name"], "name"), self._label(growth_text(g), "muted"), rule()))
        elif "growth" in i["missing"]:
            side.addWidget(self._label("arXiv did not answer, so the growth of your areas is missing.", "muted"))
        side.addSpacing(10)
        fill(side, (self._label("Your days", "heading"), self._label(week_text(i["week"]))))
        if self.news["next_paper"]:
            following = self.news["next_paper"]
            open_ = button("Open it", "", "The first paper of your reading queue that can be read now")
            open_.clicked.connect(lambda: self.next_requested.emit(following["id"]))
            side.addSpacing(10)
            fill(side, (self._label("Next in your queue", "heading"), self._label(following["title"]), line(open_, None)))

    def _card(self, p: dict) -> QWidget:
        card = QWidget()
        box = QVBoxLayout(card)
        box.setContentsMargins(0, 2, 0, 10)
        box.setSpacing(6)
        box.addWidget(self._label(p["title"], "name"))
        if p["why"]:
            box.addWidget(self._label(p["why"]))
        votes = f"{p['votes']} vote{'s' * (p['votes'] != 1)}, {p['comments']} comment{'s' * (p['comments'] != 1)}"
        box.addWidget(self._label(f"Close to “{p['near_title']}”. {votes}" if p["near_title"] else votes, "muted"))
        open_ = button("Open", "open", "Read it here")
        open_.clicked.connect(lambda: self.open_requested.emit(p))
        web = button("arXiv page", "external", "Open its page in the browser", quiet=True)
        web.clicked.connect(lambda: QDesktopServices.openUrl(QUrl(f"https://arxiv.org/abs/{p['arxiv_id']}")))
        add = button("In your papers" if p["paper_id"] else "Add to my papers", "check" if p["paper_id"] else "add", "Put it at the end of your reading queue", quiet=True)
        add.setEnabled(not p["paper_id"])
        add.clicked.connect(lambda: (add.setEnabled(False), self.add_requested.emit(p)))
        abstract, own = self._label(p["abstract"]), button("Abstract", "", "The authors' own words", quiet=True)
        abstract.hide()
        own.setCheckable(True)
        own.toggled.connect(abstract.setVisible)
        own.setVisible(bool(p["abstract"]))
        box.addLayout(line(open_, web, add, own, None))
        box.addWidget(abstract)
        return card
