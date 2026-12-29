"""Settings > Usage: what the language model cost, on what it was spent, and what is left. The server keeps the figures."""
from __future__ import annotations

import datetime as dt
from typing import Any, List, Optional

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (QComboBox, QFrame, QHBoxLayout, QHeaderView, QInputDialog, QLabel, QPushButton, QTreeWidget, QTreeWidgetItem,
                               QVBoxLayout, QWidget)

from ..styles.icons import icon
from ..utils import clock
from ..utils.background import Background
from ..widgets.common.bar_chart import BarChart

PERIODS = (("Last 7 days", 7), ("Last 30 days", 30), ("Last 12 months", 365), ("Everything", 0))
VIEWS = (("By document", "documents"), ("By activity", "activities"), ("By model", "models"))
ACTIVITIES = {"chat": "Questions and explanations", "library": "Questions to several documents", "summary": "Conversation summaries", "knowledge": "Knowledge graph", "quiz": "Quizzes", "synthesis": "Comparing and reviewing papers", "news": "News of my field", "placement": "Placing papers",
              "speech": "Speech online", "ocr": "Reading scanned pages", "embeddings": "Embedding documents again", "settings": "Testing a model", "other": "Other"}
MOST_BARS = 31


def money(value: float) -> str:
    if value <= 0:
        return "$0"
    return f"${value:,.2f}" if value >= 1 else f"${value:.4f}" if value >= 0.0001 else "under $0.0001"


def count(n: int) -> str:
    return f"{n / 1_000_000:.1f}M" if n >= 999_950 else f"{n / 1000:.1f}K" if n >= 1000 else str(n)


def cost_of(amount: Any) -> str:
    """With "about" when a part is an estimate, and never "$0" for what is simply not known."""
    if amount.unpriced and not amount.cost:
        return "not known"
    return ("about " if amount.estimated or amount.unpriced else "") + money(amount.cost)


def plural(n: int, word: str) -> str:
    return f"{n:,} {word}{'s' * (n != 1)}"


class SpendingChart(BarChart):
    LEFT = 64
    EMPTY = "Nothing was spent in this period."

    def __init__(self):
        super().__init__()
        self._names: List[str] = []
        self._short: List[str] = []

    def set_days(self, days: List[Any]) -> None:
        """A bar for each day, or for as many days together as it takes to stay readable. The last bar ends today."""
        size = -(-len(days) // MOST_BARS) or 1
        size = 1 if size == 1 else 7 if size <= 7 else 30 if size <= 30 else size
        parts = [days[max(0, end - size):end] for end in range(len(days), 0, -size)][::-1]

        def name(part) -> str:
            first, last = (dt.date.fromisoformat(d.day) for d in (part[0], part[-1]))
            return f"{first:%d %b}" if first == last else f"{first:%d %b} to {last:%d %b}"
        self._names = [name(p) for p in parts]
        self._short = [n.split(" to ")[0] for n in self._names]
        self.set_values([sum(d.cost for d in p) for p in parts])

    def label(self, i: int) -> str:
        return self._names[i]

    def under(self, i: int) -> str:
        return self._short[i]

    def text(self, value: float) -> str:
        return money(value)


class UsagePage(QWidget):
    def __init__(self, client, parent=None):
        super().__init__(parent)
        self.client, self._bg, self.report, self._asked = client, Background(), None, 0
        self.period, self.view = QComboBox(), QComboBox()
        for text, days in PERIODS:
            self.period.addItem(text, days)
        self.period.setCurrentIndex(1)
        for text, name in VIEWS:
            self.view.addItem(text, name)
        self.reload = self._flat("Refresh", "reload")
        self.total = QLabel("")
        self.total.setStyleSheet("font-size: 20pt; font-weight: 600;")
        self.details, self.left, self.status = QLabel(""), QLabel(""), QLabel("")
        for label in (self.details, self.left, self.status):
            label.setWordWrap(True)
        self.status.setProperty("muted", True)
        self.set_balance = self._flat("Enter my balance...", "edit")
        self.set_balance.setToolTip("The provider does not tell programs the balance. Type what its website shows; the app then subtracts what it spends.")
        self.forget = self._flat("Forget it")
        self.credits_page, self.logs_page = self._flat("Balance on the website", "external"), self._flat("All requests on the website", "external")
        self.chart = SpendingChart()
        self.tree = QTreeWidget()
        self.tree.setHeaderLabels(("Spent on", "Cost", "Requests", "Tokens read", "Tokens written"))
        self.tree.setAlternatingRowColors(True)
        self.tree.setMinimumHeight(200)
        self.tree.header().setStretchLastSection(False)
        self.tree.header().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for column in range(1, 5):
            self.tree.header().setSectionResizeMode(column, QHeaderView.ResizeMode.ResizeToContents)

        balance = QFrame()
        balance.setObjectName("noteCard")
        balance.setProperty("kind", "summary")
        card = QVBoxLayout(balance)
        card.addWidget(self.left)
        card.addLayout(self._row(self.set_balance, self.forget, self.credits_page, None))
        root = QVBoxLayout(self)
        root.addLayout(self._row(self.period, self.reload, None, self.logs_page))
        for w in (self.total, self.details, balance, self.chart):
            root.addWidget(w)
        root.addLayout(self._row(self.view, None))
        root.addWidget(self.tree, 1)
        root.addWidget(self.status)
        self.period.currentIndexChanged.connect(self.load)
        self.reload.clicked.connect(self.load)
        self.view.currentIndexChanged.connect(self._fill_tree)
        self.set_balance.clicked.connect(self._ask_balance)
        self.forget.clicked.connect(lambda: self._save_balance(None))
        self.credits_page.clicked.connect(lambda: self._open(self.report.credits_url))
        self.logs_page.clicked.connect(lambda: self._open(self.report.logs_url))
        for w in (self.set_balance, self.forget, self.credits_page, self.logs_page):
            w.hide()

    @staticmethod
    def _flat(text: str, sign: str = "") -> QPushButton:
        button = QPushButton(text)
        button.setProperty("flat", True)
        if sign:
            button.setIcon(icon(sign))
        return button

    @staticmethod
    def _row(*widgets: Optional[QWidget]) -> QHBoxLayout:
        row = QHBoxLayout()
        for w in widgets:
            row.addStretch() if w is None else row.addWidget(w)
        return row

    @staticmethod
    def _open(url: str) -> None:
        QDesktopServices.openUrl(QUrl(url))

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if self.report is None and not self._asked:                 # only when somebody looks
            self.load()

    # ------------------------------------------------------------------ the server
    def load(self, *_) -> None:
        self._run(lambda: None)

    def _run(self, change) -> None:
        """Make ``change``, then show the period afresh. An answer that was overtaken by a newer request is dropped."""
        self._asked += 1
        mine, days = self._asked, self.period.currentData()
        self.status.setText("Adding up...")

        def work(emit, cancel):
            change()
            return self.client.usage(days, clock.zone_name() or None)

        def failed(error):
            if mine == self._asked:
                self.status.setText(f"The figures could not be loaded: {getattr(error, 'message', None) or error}")
        self._bg.run(work, on_done=lambda report: self.show_report(report) if mine == self._asked else None, on_error=failed)

    def _ask_balance(self) -> None:
        now = self.report.balance
        amount, ok = QInputDialog.getDouble(self, "My balance", f"What {self.report.provider} shows as your balance now, in US dollars:",
                                            max(0.0, now.left) if now else 0.0, 0.0, 1_000_000.0, 4)
        if ok:
            self._save_balance(amount)

    def _save_balance(self, amount: Optional[float]) -> None:
        self._run(lambda: self.client.set_balance(amount))

    # ------------------------------------------------------------------ showing it
    def show_report(self, report: Any) -> None:
        self.report = report
        t = report.total
        self.total.setText(cost_of(t) if t.requests else "$0")
        parts = [f"{plural(t.requests, 'request')}, {count(t.input_tokens)} tokens read and {count(t.output_tokens)} written."]
        if t.estimated:
            parts.append(f"{money(t.estimated)} of it is estimated from listed prices, because the provider did not report the cost.")
        if t.unpriced:
            parts.append(f"The cost of {plural(t.unpriced, 'request')} is not known and is missing here.")
        self.details.setText(" ".join(parts) if t.requests else "No requests in this period.")
        self._show_balance(report.balance)
        self.credits_page.setVisible(bool(report.credits_url))
        self.logs_page.setVisible(bool(report.logs_url))
        self.chart.set_days(report.days)
        self._fill_tree()
        since = f"Recorded since {self._date(report.since)}. Earlier requests are only on the provider's website." if report.since else (
            "Recording starts with your next question. What was spent before is only on the provider's website.")
        self.status.setText(since)

    @staticmethod
    def _date(seconds: float) -> str:
        when = clock.at(seconds)
        return f"{when.day} {when:%b %Y, %H:%M}"

    def _show_balance(self, b: Any) -> None:
        self.set_balance.show()
        self.forget.setVisible(b is not None)
        self.set_balance.setText("Enter my balance..." if b is None else "Correct it...")
        if b is None:
            self.left.setText("What is left? The provider does not tell programs your balance. Enter it once and the app keeps count from there.")
            return
        words = [f"<b>About {money(b.left)} left.</b>" if b.left > 0 else "<b>Nothing should be left.</b> Enter the balance again if you added credits."]
        if b.left > 0 and b.days_left is not None:
            days = int(b.days_left)
            words.append(f"At your recent pace of {money(b.a_day)} a day it lasts " + (
                "more than a year." if days > 365 else f"about {plural(days, 'day')}." if days else "less than a day."))
        if b.left > 0 and b.questions_left is not None:
            words.append(f"That is about {plural(b.questions_left, 'question')} at {money(b.a_question)} each.")
        words.append(f"Counted from the {money(b.given)} you entered on {self._date(b.given_at)}; credits added since and other programs are not seen.")
        if b.elsewhere is not None and b.elsewhere >= 0.0001:
            words.append(f"Before that, {money(b.elsewhere)} was spent outside this app.")
        self.left.setText(" ".join(words))

    def _fill_tree(self, *_) -> None:
        if self.report is None:
            return
        self.tree.clear()
        kind = self.view.currentData()
        for entry in getattr(self.report, kind):
            if kind == "documents":
                name = {"deleted": "Deleted documents", "none": "Not for a document"}.get(entry.kind, entry.title)
                item = self._item(self.tree, name, entry)
                for part in entry.parts:
                    self._item(item, {"session": f"Conversation: {part.title}", "deleted_session": "Deleted conversations"}.get(
                        part.kind, ACTIVITIES.get(part.activity, part.activity)), part)
            else:
                self._item(self.tree, ACTIVITIES.get(entry.activity, entry.activity) if kind == "activities" else f"{entry.model}  ({entry.provider})", entry)
        if self.tree.topLevelItemCount() == 1:
            self.tree.expandAll()

    @staticmethod
    def _item(parent, name: str, amount: Any) -> QTreeWidgetItem:
        item = QTreeWidgetItem(parent, [name, cost_of(amount), f"{amount.requests:,}", count(amount.input_tokens), count(amount.output_tokens)])
        item.setToolTip(0, name)
        for column in range(1, 5):
            item.setTextAlignment(column, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        return item
