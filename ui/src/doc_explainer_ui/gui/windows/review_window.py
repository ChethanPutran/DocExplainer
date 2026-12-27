"""The daily review: what the reader is about to forget, from all documents, one question at a time.

A pure view: it shows plain dicts and emits signals; the window manager talks to the service. The next questions are asked for while
the reader answers, so that there is nothing to wait for in between."""
from __future__ import annotations

from typing import List, Optional

from PySide6.QtCore import QRect, QSize, Qt, Signal
from PySide6.QtGui import QColor, QKeySequence, QPainter, QShortcut
from PySide6.QtWidgets import (QButtonGroup, QDialog, QHBoxLayout, QLabel, QProgressBar, QPushButton, QScrollArea, QFrame, QStackedWidget, QVBoxLayout,
                               QWidget)

from ..styles.theme import now
from ..utils import clock
from ..widgets.common.page import button, fill, heading, line, page, rule

OVERVIEW, QUESTION = 0, 1
SHOWN = 6                       # concepts named before the session; the others are only counted
FETCH_AT = 2                    # this many questions left, the one on screen included: ask for the next ones


def _text(name: str = "", muted: bool = False) -> QLabel:
    label = QLabel("")
    label.setObjectName(name)
    label.setWordWrap(True)
    label.setTextFormat(Qt.TextFormat.PlainText)
    label.setProperty("muted", muted)
    return label


def _day(at: float) -> str:
    days = (clock.at(at).date() - clock.today()).days
    return "today" if days <= 0 else "tomorrow" if days == 1 else f"on {clock.at(at).strftime('%A')}" if days < 7 else f"on {clock.at(at).strftime('%d %B').lstrip('0')}"


def _ago(at: float) -> str:
    days = max(0, (clock.today() - clock.at(at).date()).days)
    return "today" if not days else "yesterday" if days == 1 else f"{days} days ago"


class Steps(QProgressBar):
    """One piece for each question of the session."""

    def __init__(self):
        super().__init__()
        self.setTextVisible(False)
        self.setFixedHeight(6)

    def paintEvent(self, _event) -> None:
        p, t, count = QPainter(self), now(), max(1, self.maximum())
        gap = 5 if self.width() > 12 * count else 0
        for n in range(count):
            left, right = (round(self.width() * k / count) for k in (n, n + 1))
            p.fillRect(QRect(left, 0, right - left - (gap if n < count - 1 else 0), self.height()), QColor(t.accent_primary if n < self.value() else t.border_color))


class Share(QWidget):
    """How much of a concept is still remembered."""

    def __init__(self, share: float):
        super().__init__()
        self.share = share
        self.setFixedSize(108, 8)

    def paintEvent(self, _event) -> None:
        p, t = QPainter(self), now()
        p.fillRect(self.rect(), QColor(t.border_color))
        p.fillRect(QRect(0, 0, round(self.width() * min(1.0, self.share)), self.height()), QColor(t.accent_primary))


class Option(QPushButton):
    """An answer to choose: its number, its text over as many lines as it needs, and afterwards what it was."""

    def __init__(self, number: int, text: str):
        super().__init__()
        self.setObjectName("option")
        self.setCheckable(True)
        self.setAutoDefault(False)
        self.setAccessibleName(f"{number}. {text}")
        self.words, self.note, first = _text(), _text("fieldTitle"), _text("fieldTitle", muted=True)
        self.words.setText(text)
        first.setText(str(number))
        first.setWordWrap(False)
        self.note.setWordWrap(False)
        self.note.hide()
        row = QHBoxLayout(self)
        row.setContentsMargins(18, 13, 18, 13)
        row.setSpacing(12)
        row.addWidget(first)
        row.addWidget(self.words, 1)
        row.addWidget(self.note)
        for part in (first, self.words, self.note):
            part.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)

    def show_result(self, right: bool) -> None:
        self.setEnabled(False)
        kind = "right" if right else "wrong" if self.isChecked() else ""
        if kind:
            self.setProperty(kind, True)
            self.note.setText("Right answer" if right else "Your answer")
            self.note.show()
            self.style().unpolish(self)
            self.style().polish(self)

    def sizeHint(self) -> QSize:
        return self.layout().sizeHint()

    def minimumSizeHint(self) -> QSize:
        return self.layout().minimumSize()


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
        self.resize(980, 640)
        self._questions: List[dict] = []        # to be answered; the first one is on screen
        self._result: Optional[dict] = None     # of the one on screen, once it is answered
        self._total = self._done = self._right = 0
        self._anyway = self._waiting = self._no_more = False
        self.count = _text(muted=True)
        self.count.setWordWrap(False)
        self.stack = QStackedWidget()
        self.stack.addWidget(self._overview_page())
        self.stack.addWidget(self._question_page())
        page(self, "Review", [(self.stack, 1)], (self.count,))
        for n in range(4):
            QShortcut(QKeySequence(str(n + 1)), self, activated=lambda n=n: self._pick(n))
        for key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            QShortcut(QKeySequence(key), self, activated=self._enter)

    # ------------------------------------------------------------------ building
    def _overview_page(self) -> QWidget:
        out, left = QWidget(), QWidget()
        self.headline, self.details, self.message = heading("", "bigTitle"), _text(), _text("panelError")
        self.start_button, self.anyway_button = button("Start", main=True), button("Practise anyway")
        self.export_button = button("Export for Anki", "export", "Concepts and their definitions as a text file. It contains text from your documents.")
        self.start_button.clicked.connect(lambda: self._begin(False))
        self.anyway_button.clicked.connect(lambda: self._begin(True))
        self.export_button.clicked.connect(self.export_requested.emit)
        box = QVBoxLayout(left)
        box.setContentsMargins(0, 24, 0, 0)
        box.setSpacing(14)
        fill(box, (self.headline, self.details, line(self.start_button, self.anyway_button, self.export_button, None), self.message))
        box.addStretch()
        left.setMinimumWidth(320)
        left.setMaximumWidth(500)
        self.coming = QScrollArea()
        self.coming.setFrameShape(QFrame.Shape.NoFrame)
        self.coming.setWidgetResizable(True)
        self.coming.setMaximumWidth(660)
        row = QHBoxLayout(out)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(48)
        row.addWidget(left, 4)
        row.addWidget(self.coming, 5)
        row.addStretch()
        return out

    def _question_page(self) -> QWidget:
        ground, column = QWidget(), QWidget()
        column.setMaximumWidth(800)
        self.bar = Steps()
        self.source, self.question = _text("reviewSource"), _text("reviewQuestion")
        self.verdict, self.explanation = heading(), _text()
        self.options = QVBoxLayout()
        self.options.setSpacing(10)
        self.group = QButtonGroup(self)
        self.stop_button = button("Stop", "", "What you have answered counts; the rest waits for you", quiet=True)
        self.where_button, self.next_button = button("Show me where", "mode"), button("Answer", main=True)
        self.keys = _text(muted=True)
        self.keys.setText("Keys 1 to 4, then Enter")
        self.keys.setWordWrap(False)
        self.stop_button.clicked.connect(self._finish)
        self.where_button.clicked.connect(self._show_source)
        self.next_button.clicked.connect(self._enter)
        box = QVBoxLayout(column)
        box.setContentsMargins(0, 14, 0, 14)
        box.setSpacing(14)
        fill(box, (self.bar, self.source, self.question, self.options, self.verdict, self.explanation,
                   line(self.stop_button, self.where_button, None, self.keys, self.next_button)))
        box.addStretch()
        row = QHBoxLayout(ground)
        row.setContentsMargins(0, 0, 0, 0)
        row.addStretch(1)
        row.addWidget(column, 1000)
        row.addStretch(1)
        area = QScrollArea()                    # a long question with long answers
        area.setFrameShape(QFrame.Shape.NoFrame)
        area.setWidgetResizable(True)
        area.setWidget(ground)
        return area

    def _show_coming(self) -> None:
        """What the session is about, before it starts."""
        body = QWidget()
        concepts = QVBoxLayout(body)
        concepts.setContentsMargins(0, 24, 12, 0)
        concepts.setSpacing(10)
        self.coming.setWidget(body)                     # (deletes the list before)
        today = self._review["today"]
        items = self._review.get("items", ())[:today]
        self.coming.setVisible(bool(items))
        if not items:
            return
        fill(concepts, (heading("What comes back today"), rule()))
        for i in items[:SHOWN]:
            name, where, share = _text("fieldTitle"), _text(muted=True), _text()
            name.setText(i["name"])
            where.setText(f"{i['title']}. Last practised {_ago(i['last_seen'])}")
            share.setText(f"{round(100 * i['retention'])}%")
            share.setWordWrap(False)
            both, bar = QVBoxLayout(), Share(i["retention"])
            both.setSpacing(2)
            fill(both, (name, where))
            for w in (bar, share):
                w.setToolTip("How much of it you still remember, worked out from your answers and the time since then")
            row = line(both, bar, share, spacing=12)
            row.setStretch(0, 1)
            fill(concepts, (row, rule()))
        if today > SHOWN:
            more = _text(muted=True)
            more.setText(f"and {today - SHOWN} more")
            concepts.addWidget(more)
        concepts.addStretch()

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
            documents = len({i["doc_id"] for i in review.get("items", ())[:today]})
            self.headline.setText(f"{today} question{'s' * (today != 1)} for today")
            self.details.setText(" ".join(t for t in ((f"From {documents} document{'s' * (documents != 1)}: what you are about to forget." if documents else ""),
                                                      f"{due - today} more wait for the next days." if today < due else "") if t))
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
        self._show_coming()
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

    def _count(self) -> None:
        self.count.setText(f"{min(self._done + (self._result is None), self._total)} of {self._total}" if self._questions else "")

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
        self._count()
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
        self.keys.show()
        self._count()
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
        self.source.setText(f"{q['concept']}, from “{q['title']}”" + (f", page {q['page']}" if q.get("page") else ""))
        self.question.setText(q["question"])
        for n, option in enumerate(q["options"]):
            choice = Option(n + 1, option)
            self.group.addButton(choice, n)
            self.options.addWidget(choice)
        self.next_button.setEnabled(True)

    def _pick(self, n: int) -> None:
        choice = self.group.button(n)
        if self.stack.currentIndex() == QUESTION and choice and self._result is None and choice.isEnabled():
            choice.setChecked(True)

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
            b.show_result(self.group.id(b) == result["correct_index"])
        self.verdict.setText("Right." if result["correct"] else "Not quite. It comes again tomorrow.")
        self.explanation.setText(result.get("explanation", ""))
        self.where_button.setVisible(bool(result.get("passage") or result.get("page")))
        self.bar.setValue(self._done)
        self.keys.hide()
        self._count()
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
        self.count.setText("")
        self.stack.setCurrentIndex(OVERVIEW)

    def closeEvent(self, event) -> None:
        if self.stack.currentIndex() == QUESTION:
            self._finish()
        super().closeEvent(event)
