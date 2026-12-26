"""Bars over time: one measure, one colour. The numbers are also in the tooltip and on the bars that matter."""
from __future__ import annotations

import math
from typing import List

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QToolTip, QWidget


class BarChart(QWidget):
    """Subclasses say what a bar is called and how a value is written."""
    TOP, BOTTOM, LEFT = 22, 22, 44
    LABEL_WIDTH = 56                    # room for one name under the bars; when they do not all fit, some are left out
    EMPTY = "Nothing yet."

    def __init__(self):
        super().__init__()
        self.values: List[float] = []
        self.setMinimumHeight(180)
        self.setMouseTracking(True)

    def label(self, i: int) -> str:
        raise NotImplementedError

    def under(self, i: int) -> str:
        """The name as it stands under the bar, where room is short."""
        return self.label(i)

    def text(self, value: float) -> str:
        raise NotImplementedError

    def axis_text(self, value: float) -> str:
        return self.text(value)

    def set_values(self, values: List[float]) -> None:
        self.values = list(values)
        self.setAccessibleDescription("; ".join(f"{self.label(i)}: {self.text(v)}" for i, v in enumerate(self.values)))
        self.update()

    def _step(self) -> float:
        return (self.width() - self.LEFT) / max(1, len(self.values))

    def bar(self, i: int) -> QRectF:
        step, high = self._step(), self.height() - self.TOP - self.BOTTOM
        width = min(44.0, step * 0.6)
        tall = high * self.values[i] / (max(self.values) or 1)
        return QRectF(self.LEFT + step * i + (step - width) / 2, self.TOP + high - tall, width, tall)

    def paintEvent(self, _) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        text, grid, accent = self.palette().windowText().color(), self.palette().mid().color(), self.palette().highlight().color()
        grid.setAlpha(110)
        base = self.height() - self.BOTTOM
        if not any(self.values):
            p.setPen(text)
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, self.EMPTY)
            return
        top, last = max(self.values), len(self.values) - 1
        for share in (0, 0.5, 1):
            y = base - share * (base - self.TOP)
            p.setPen(QPen(grid, 1))
            p.drawLine(self.LEFT, int(y), self.width(), int(y))
            p.setPen(text)
            p.drawText(QRectF(0, y - 9, self.LEFT - 8, 18), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, self.axis_text(share * top))
        every = max(1, math.ceil(self.LABEL_WIDTH / self._step()))
        for i, value in enumerate(self.values):
            bar = self.bar(i)
            if value:
                path, round_by = QPainterPath(), min(4.0, bar.height(), bar.width() / 2)
                path.setFillRule(Qt.FillRule.WindingFill)
                path.addRoundedRect(bar, round_by, round_by)
                path.addRect(bar.adjusted(0, round_by, 0, 0))               # flat where it stands on the axis
                p.fillPath(path, accent)
            p.setPen(text)
            wide = max(self._step(), self.LABEL_WIDTH + 24.0)
            slot = QRectF(min(max(bar.center().x() - wide / 2, 0.0), self.width() - wide), base + 3, wide, 18)
            if (last - i) % every == 0:                                     # counted from the latest
                right = every > 1 and i == last
                p.drawText(slot, (Qt.AlignmentFlag.AlignRight if right else Qt.AlignmentFlag.AlignHCenter) | Qt.AlignmentFlag.AlignVCenter, self.under(i))
            if value and (value == top and i == self.values.index(top) or i == last and every == 1):
                p.drawText(QRectF(slot.x(), bar.top() - 19, slot.width(), 17), Qt.AlignmentFlag.AlignCenter, self.text(value))

    def mouseMoveEvent(self, event) -> None:
        i = int((event.position().x() - self.LEFT) // self._step())
        if 0 <= i < len(self.values) and event.position().x() >= self.LEFT:
            QToolTip.showText(event.globalPosition().toPoint(), f"{self.label(i)}: {self.text(self.values[i])}", self)
        else:
            QToolTip.hideText()
