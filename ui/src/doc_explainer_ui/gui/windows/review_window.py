"""The daily review: what the reader is about to forget, from all documents, one question at a time.

A pure view: it shows plain dicts and emits signals; the window manager talks to the service. The next questions are asked for while
the reader answers, so that there is nothing to wait for in between."""
from __future__ import annotations

from typing import List, Optional

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (QButtonGroup, QDialog, QFrame, QHBoxLayout, QLabel, QProgressBar, QPushButton, QRadioButton, QStackedWidget,
                               QVBoxLayout, QWidget)

from ..utils import clock
from ..widgets.common.buttons import plain

OVERVIEW, QUESTION = 0, 1
FETCH_AT = 2                    # this many questions left, the one on screen included: ask for the next ones


def _text(name: str = "", rich: bool = False) -> QLabel:
    label = QLabel("")
    label.setObjectName(name)
    label.setWordWrap(True)
    label.setTextFormat(Qt.TextFormat.RichText if rich else Qt.TextFormat.PlainText)
    return label


def _day(at: float) -> str:
    days = (clock.at(at).date() - clock.today()).days
    return "today" if days <= 0 else "tomorrow" if days == 1 else f"on {clock.at(at).strftime('%A')}" if days < 7 else f"on {clock.at(at).strftime('%d %B').lstrip('0')}"


class ReviewWindow(QDialog):
    questions_wanted = Signal(list, bool)       # ids of the questions still to be answered; also when nothing is due
    answered = Signal(str, str, int)            # document, question, choice
    source_requested = Signal(str, dict)        # document, {page, passage}
    export_requested = Signal()
    finished_session = Signal()                 # the numbers have changed

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Review")
        self.setModal(False)
        self.resize(560, 460)
        self._questions: List[dict] = []        # to be answered; the first one is on screen
        self._result: Optional[dict] = None     # of the one on screen, once it is answered
        self._total = self._done = self._right = 0
        self._anyway = self._waiting = self._no_more = False
        self.stack = QStackedWidget()
        self.stack.addWidget(self._overview_page())
        self.stack.addWidget(self._question_page())
        QVBoxLayout(self).addWidget(self.stack)
        for n in range(4):
            QShortcut(QKeySequence(str(n + 1)), self, activated=lambda n=n: self._pick(n))
        for key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            QShortcut(QKeySequence(key), self, activated=self._enter)

    # ------------------------------------------------------------------ building
    def _overview_page(self) -> QWidget:
        page = QWidget()
        box = QVBoxLayout(page)
        self.headline, self.details, self.message = _text("reviewHeadline"), _text(), _text("panelError")
        self.start_button, self.anyway_button = QPushButton("Start"), QPushButton("Practise anyway")
        self.export_button = QPushButton("Export for Anki...")
        plain(self.anyway_button, self.export_button)
        self.export_button.setToolTip("Concepts and their definitions as a text file. It contains text from your documents.")
        for b in (self.start_button, self.anyway_button, self.export_button):
            b.setAutoDefault(False)                                 # Enter is ours
        for w in (self.headline, self.details, self.message):
            box.addWidget(w)
        box.addStretch()
        row = QHBoxLayout()
        row.addWidget(self.export_button)
        row.addStretch()
        row.addWidget(self.anyway_button)
        row.addWidget(self.start_button)
        box.addLayout(row)
        self.start_button.clicked.connect(lambda: self._begin(False))
        self.anyway_button.clicked.connect(lambda: self._begin(True))
        self.export_button.clicked.connect(self.export_requested.emit)
        return page

    def _question_page(self) -> QWidget:
        page = QWidget()
        box = QVBoxLayout(page)
        self.bar = QProgressBar()
        self.bar.setFormat("%v of %m")
        self.source, self.question, self.verdict, self.explanation = _text("reviewSource"), _text("reviewQuestion"), _text(rich=True), _text()
        self.options = QVBoxLayout()
        self.group = QButtonGroup(self)
        box.addWidget(self.bar)
        box.addWidget(self.source)
        box.addWidget(self.question)
        box.addLayout(self.options)
        line = QFrame()
        line.setFrameShape(QFrame.Shape.HLine)
        box.addWidget(line)
        box.addWidget(self.verdict)
        box.addWidget(self.explanation)
        box.addStretch()
        self.stop_button, self.where_button, self.next_button = QPushButton("Stop"), QPushButton("Show me where"), QPushButton("Answer")
        plain(self.stop_button, self.where_button)
        self.stop_button.setToolTip("What you have answered counts; the rest waits for you")
        row = QHBoxLayout()
        row.addWidget(self.stop_button)
        row.addStretch()
        row.addWidget(self.where_button)
        row.addWidget(self.next_button)
        box.addLayout(row)
        for b in (self.stop_button, self.where_button, self.next_button):
            b.setAutoDefault(False)
        self.stop_button.clicked.connect(self._finish)
        self.where_button.clicked.connect(self._show_source)
        self.next_button.clicked.connect(self._enter)
        return page

    # ------------------------------------------------------------------ before
    def set_review(self, review: dict) -> None:
        """What is due (``DailyReview`` as a dict). A session that is running stays as it is."""
        self._review = review
        if self.stack.currentIndex() == QUESTION:
            return
        due, today, following = review["due"], review["today"], review.get("next_due_at")
        self.message.setText("")
        self.start_button.setVisible(bool(today))
        self.anyway_button.setVisible(not today)
        self.anyway_button.setEnabled(bool(due or following))
        if today:
            self.headline.setText(f"{today} of {due} due" if today < due else f"{due} due today")
            self.details.setText("The others wait for the next days." if today < due else "")
        elif due:
            self.headline.setText("That was today's review")
            self.details.setText(f"{due} more wait for the next days.")
        elif following:
            self.headline.setText("Nothing is due")
            self.details.setText(f"The next review is {_day(following)}.")
        else:
            self.headline.setText("Nothing to review yet")
            self.details.setText("Concepts come here after your first quiz answers or questions about them. "
                                 "This needs documents with a knowledge graph.")
        if self._done:
            self.details.setText(f"{self._right} of {self._done} right. {self.details.text()}".strip())

    def fetch_failed(self, message: str) -> None:
        self._waiting = False
        if not self._questions:                                 # else there is something to do, and it is tried again later
            self.set_error(message)

    def set_error(self, message: str) -> None:
        if self.stack.currentIndex() == QUESTION and self._questions:
            self.explanation.setText(message)
            self.next_button.setEnabled(True)
        else:
            self._leave()
            self.message.setText(message)

    def set_exported(self, name: str, cards: int, left_out: int) -> None:
        text = f"{cards} card{'s' * (cards != 1)} saved in {name}. In Anki: File, Import."
        self.details.setText(text + (f" {left_out} concept{'s' * (left_out != 1)} without a definition left out." if left_out else ""))

    # ------------------------------------------------------------------ the session
    def _begin(self, anyway: bool) -> None:
        self._questions, self._result = [], None
        self._done = self._right = 0
        self._anyway, self._no_more, self._total = anyway, False, 0 if anyway else self._review["today"]
        self.message.setText("")
        self.stack.setCurrentIndex(QUESTION)
        self._show()

    def _open(self) -> List[dict]:
        """Those still to be answered: not the one on screen once it has its result."""
        return self._questions[1:] if self._result is not None else self._questions

    def _fetch(self) -> None:
        left = self._open()
        enough = bool(self._total) and self._done + len(left) >= self._total
        if self._waiting or self._no_more or enough or len(left) > FETCH_AT:
            return
        self._waiting = True
        self.questions_wanted.emit([q["id"] for q in left], self._anyway)

    def add_questions(self, questions: List[dict]) -> None:
        if self.stack.currentIndex() != QUESTION:           # stopped meanwhile: the service keeps them
            self._waiting = False
            return
        self._waiting = False
        waited = not self._questions
        self._questions += questions
        self._no_more = not questions or self._anyway       # (one round of practice is five questions)
        there = self._done + len(self._open())
        self._total = there if self._no_more else max(self._total, there)
        self.bar.setRange(0, max(self._total, 1))
        if waited:
            self._show()

    def _show(self) -> None:
        for b in list(self.group.buttons()):
            self.group.removeButton(b)
            self.options.removeWidget(b)
            b.deleteLater()
        self._result = None
        self.verdict.setText("")
        self.explanation.setText("")
        self.where_button.hide()
        self.next_button.setText("Answer")
        self.bar.setRange(0, max(self._total, 1))
        self.bar.setValue(self._done)
        if not self._questions:
            self._fetch()                                       # (also if asking for them failed before)
            if not self._waiting:
                self._finish()
                return
            self.source.setText("")
            self.question.setText("Preparing your questions...")
            self.next_button.setEnabled(False)
            return
        q = self._questions[0]
        self.source.setText(f"{q['concept']}  -  {q['title']}" + (f", page {q['page']}" if q.get("page") else ""))
        self.question.setText(q["question"])
        for n, option in enumerate(q["options"]):
            button = QRadioButton(f"{n + 1}.  {option}".replace("&", "&&"))
            self.group.addButton(button, n)
            self.options.addWidget(button)
        self.next_button.setEnabled(True)

    def _pick(self, n: int) -> None:
        button = self.group.button(n)
        if self.stack.currentIndex() == QUESTION and button and self._result is None and button.isEnabled():
            button.setChecked(True)

    def _enter(self) -> None:
        """Enter: start, answer, or go on, whatever is next."""
        if self.stack.currentIndex() == OVERVIEW:
            if not self.start_button.isHidden():
                self._begin(False)
        elif self._result is not None:
            self._questions.pop(0)
            self._show()
        elif self._questions and self.next_button.isEnabled():
            if self.group.checkedId() < 0:
                self.explanation.setText("Choose an answer first: 1 to 4.")
                return
            q = self._questions[0]
            self.next_button.setEnabled(False)
            self.answered.emit(q["doc_id"], q["id"], self.group.checkedId())

    def show_result(self, question_id: str, result: dict) -> None:
        if not self._questions or self._questions[0]["id"] != question_id or self._result is not None:
            return                                                          # stopped meanwhile
        self._result = result
        self._done += 1
        self._right += result["correct"]
        for b in self.group.buttons():
            b.setEnabled(False)
            if self.group.id(b) == result["correct_index"]:
                b.setProperty("right", True)
                b.style().unpolish(b)
                b.style().polish(b)
        self.verdict.setText("<b>Right.</b>" if result["correct"] else "<b>Not quite.</b> It comes again tomorrow.")
        self.explanation.setText(result.get("explanation", ""))
        self.where_button.setVisible(bool(result.get("passage") or result.get("page")))
        self.bar.setValue(self._done)
        self.next_button.setEnabled(True)
        left = self._questions[1:]
        self.next_button.setText("Next" if left or (self._done < self._total and not self._no_more) else "Finish")
        self._fetch()

    def _show_source(self) -> None:
        if self._result:
            self.source_requested.emit(self._questions[0]["doc_id"], {"page": self._result.get("page"), "passage": self._result.get("passage", "")})

    def _finish(self) -> None:
        self._leave()
        self.headline.setText("Done for now" if self._done else self.headline.text())
        self.finished_session.emit()

    def _leave(self) -> None:
        self._questions, self._result = [], None
        self.stack.setCurrentIndex(OVERVIEW)

    def closeEvent(self, event) -> None:
        if self.stack.currentIndex() == QUESTION:
            self._finish()
        super().closeEvent(event)
