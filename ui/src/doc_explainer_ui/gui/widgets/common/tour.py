"""A tour of a window: one card after the other, each beside the part it is about, with the rest dimmed.

A step can press a button and explain what opens; the tour closes it again. A window that opened gets the card inside it; what opened as a
part of the toured window is framed like any other part.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, List, Optional

from PySide6.QtCore import QEvent, QObject, QPoint, QRect, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QPainter, QRegion
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

DIM, DIM_OPENED = QColor(0, 0, 0, 130), QColor(0, 0, 0, 45)     # what a button opened must stay readable
CARD_WIDTH, SCREEN_WIDTH = 380, 480
GAP, EDGE = 12, 8                       # between the card and what it is about; between the card and the window
AROUND = 4                              # the frame stands this far outside


@dataclass
class TourStep:
    title: str
    text: str
    targets: List[QWidget] = field(default_factory=list)        # none = a card on its own
    press: bool = False                                         # the next step shows what the button does; a click on it goes there too
    show: Optional[Callable[[], Optional[QWidget]]] = None      # when the step begins; returns the window it opened, if any
    undo: Optional[Callable[[], None]] = None                   # when the step is left (an opened window is closed by the tour)


class _Cover(QWidget):
    """Lies over a window, so that neither clicks nor shortcuts change what a step points at."""

    def __init__(self, tour: "Tour", host: QWidget, dim: QColor):
        super().__init__(host)
        self._tour, self._dim, self.hole = tour, dim, QRect()
        self.setAttribute(Qt.WidgetAttribute.WA_NoMousePropagation)
        self.setContextMenuPolicy(Qt.ContextMenuPolicy.PreventContextMenu)      # else the window offers to hide its toolbar

    def cover(self, hole: QRect) -> None:
        self.hole = hole
        self.setGeometry(self.parentWidget().rect())
        self.raise_()
        self.update()

    def event(self, event) -> bool:
        if event.type() == QEvent.Type.ShortcutOverride:
            event.accept()                              # Ctrl+B and the others do nothing until the tour is over
            return True
        return super().event(event)

    def keyPressEvent(self, event) -> None:
        if event.key() == Qt.Key.Key_Escape:
            self._tour.finish()

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self.hole.contains(event.position().toPoint()):
            self._tour.target_clicked()

    def focusNextPrevChild(self, forward: bool) -> bool:
        """Tab stays on the card."""
        buttons = [b for b in self._tour.buttons if b.isVisible()]
        now = next((i for i, b in enumerate(buttons) if b.hasFocus()), -1)
        if buttons:
            buttons[(now + (1 if forward else -1)) % len(buttons)].setFocus(Qt.FocusReason.TabFocusReason)
        return True

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setClipRegion(QRegion(self.rect()) - QRegion(self.hole))
        painter.fillRect(self.rect(), self._dim)


class Tour(QObject):
    finished = Signal()                 # at the end, or skipped; not when the window is closed

    def __init__(self, window: QWidget, steps: List[TourStep]):
        super().__init__(window)
        self.window, self.steps, self.index = window, steps, -1
        self.base = _Cover(self, window, DIM)
        self.base.hide()
        self.opened: Optional[QWidget] = None           # what a step opened: a window, or a part of this one
        self._over: Optional[_Cover] = None             # the cover of an opened window; a part of this one lies under ``base``
        self._watched: List[QWidget] = []

        self.ring = QFrame(self.base)
        self.ring.setObjectName("tourRing")             # the colours are in the style sheet
        self.ring.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.card = QFrame(self.base)
        self.card.setObjectName("tourCard")
        self.title, self.text, self.count = QLabel(), QLabel(), QLabel()
        self.title.setObjectName("tourTitle")
        self.count.setProperty("muted", True)
        for label in (self.title, self.text):
            label.setWordWrap(True)
        self.skip_button, self.previous_button, self.next_button = QPushButton("Skip tour"), QPushButton("Previous"), QPushButton("Next")
        self.buttons = [self.skip_button, self.previous_button, self.next_button]
        self.skip_button.setProperty("flat", True)
        self.previous_button.setProperty("flat", True)
        self.skip_button.clicked.connect(self.finish)
        self.previous_button.clicked.connect(lambda: self.go(self.index - 1))
        self.next_button.clicked.connect(self.next)

        row = QHBoxLayout()
        row.addWidget(self.skip_button)
        row.addStretch()
        for button in (self.previous_button, self.next_button):
            row.addWidget(button)
        for button in self.buttons:
            button.setAutoDefault(True)                 # Return presses the one with the focus
        column = QVBoxLayout(self.card)
        column.setContentsMargins(20, 16, 20, 16)
        column.setSpacing(10)
        for part in (self.count, self.title, self.text):
            column.addWidget(part)
        column.addSpacing(6)
        column.addLayout(row)

    # ------------------------------------------------------------------ going through the steps
    def start(self) -> None:
        self.window.installEventFilter(self)
        self.base.show()
        self.go(0)

    def go(self, index: int) -> None:
        if not 0 <= index < len(self.steps):
            return
        self._leave()
        self.index = index
        step, last = self.steps[index], len(self.steps) - 1
        if step.show is not None:
            self._cover_opened(step.show())
        self._watched = list(step.targets)
        for widget in self._watched:
            widget.installEventFilter(self)             # a panel gets its place only after it was opened

        screen = index in (0, last)
        self.count.setText(f"Step {index} of {last - 1}")
        self.count.setVisible(not screen)
        self.title.setText(step.title)
        self.title.setProperty("screen", screen)
        self.title.style().unpolish(self.title)
        self.title.style().polish(self.title)
        self.text.setText(step.text)
        self.skip_button.setVisible(index != last)
        self.previous_button.setVisible(index != 0)
        self.next_button.setText("Start the tour" if index == 0 else "Finish" if index == last else "Show me" if step.press else "Next")
        self.next_button.setAccessibleDescription(f"{step.title}. {step.text}")     # read out with the button that has the focus
        self._place()
        self.next_button.setFocus()

    def next(self) -> None:
        if self.index == len(self.steps) - 1:
            self.finish()
        else:
            self.go(self.index + 1)

    def target_clicked(self) -> None:
        if self.steps[self.index].press:
            self.next()

    def finish(self) -> None:
        self._let_go()
        self.base.hide()
        self.base.deleteLater()
        self.deleteLater()
        self.finished.emit()

    def _let_go(self) -> None:
        self._leave()
        self.window.removeEventFilter(self)

    def _leave(self) -> None:
        for widget in self._watched:
            widget.removeEventFilter(self)
        self._watched = []
        if self.opened is not None:
            opened, self.opened = self.opened, None
            opened.removeEventFilter(self)
            if self._over is not None:
                self._carry_card(self.base)             # before its window goes
                self._over.hide()
                self._over.deleteLater()
                self._over = None
            opened.close()
        if self.index >= 0 and self.steps[self.index].undo is not None:
            self.steps[self.index].undo()

    # ------------------------------------------------------------------ what a step opened
    def _cover_opened(self, opened: Optional[QWidget]) -> None:
        if opened is None:
            return
        self.opened = opened
        opened.installEventFilter(self)
        if opened.window() is self.window:
            return
        self._over = _Cover(self, opened, DIM_OPENED)
        self._over.show()
        self._carry_card(self._over)
        opened.activateWindow()

    def _carry_card(self, cover: _Cover) -> None:
        self.card.setParent(cover)
        self.card.show()                                # a new parent hides it

    def _closed_by_reader(self, opened: QWidget) -> None:
        if opened is self.opened:
            self.next()

    # ------------------------------------------------------------------ where things are
    def _target(self) -> QRect:
        """What the step points at, in the window. Empty when none of it can be seen."""
        rect = QRect()
        for widget in self._watched + ([self.opened] if self.opened is not None else []):
            if widget.isVisible() and widget.window() is self.window:
                rect = rect.united(QRect(widget.mapTo(self.window, QPoint(0, 0)), widget.size()))
        return rect.adjusted(-AROUND, -AROUND, AROUND, AROUND).intersected(self.window.rect()) if not rect.isEmpty() else rect

    def _place(self) -> None:
        target = self._target()
        self.base.cover(target)
        self.ring.setVisible(not target.isEmpty())
        self.ring.setGeometry(target)
        cover = self._over or self.base
        if self._over is not None:
            self._over.cover(QRect())
        width = min(SCREEN_WIDTH if self.index in (0, len(self.steps) - 1) else CARD_WIDTH, max(1, cover.width() - 2 * EDGE))
        self.card.setFixedWidth(width)
        self.card.layout().activate()
        self.card.resize(width, self.card.layout().totalHeightForWidth(width))
        self.card.move(self._card_place(cover.rect(), target))
        self.card.raise_()

    def _card_place(self, area: QRect, target: QRect) -> QPoint:
        """Below, right, left or above the target, where it fits; else in the middle of it, or of the window.
        Over something that was opened: in the corner, where it hides least."""
        w, h = self.card.width(), self.card.height()
        room = area.adjusted(EDGE, EDGE, -EDGE, -EDGE)

        def inside(x: int, y: int) -> QPoint:
            return QPoint(max(room.left(), min(x, room.right() - w + 1)), max(room.top(), min(y, room.bottom() - h + 1)))

        if self.opened is not None:
            return inside(room.right(), room.bottom())
        if target.isEmpty():
            return inside((area.width() - w) // 2, (area.height() - h) // 2)
        middle = target.center() - QPoint(w // 2, h // 2)
        for x, y in ((middle.x(), target.bottom() + GAP), (target.right() + GAP, middle.y()),
                     (target.left() - GAP - w, middle.y()), (middle.x(), target.top() - GAP - h)):
            place = inside(x, y)
            if not QRect(place, self.card.size()).intersects(target):
                return place
        return inside(middle.x(), middle.y())

    def eventFilter(self, watched, event) -> bool:
        kind = event.type()
        if kind == QEvent.Type.Close and watched is self.window:
            self._let_go()                              # the parts of the window are deleted next, in any order
        elif kind == QEvent.Type.Hide and watched is self.opened and not event.spontaneous():
            QTimer.singleShot(0, self, lambda: self._closed_by_reader(watched))
        elif kind in (QEvent.Type.Resize, QEvent.Type.Move, QEvent.Type.Show, QEvent.Type.Hide):
            self._place()
        return False
