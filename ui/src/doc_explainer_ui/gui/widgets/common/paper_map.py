"""The map of papers: boxes and lines, drawn from a ``Layout``. It shows and selects; changes are made elsewhere."""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QFontMetricsF, QPainter, QPainterPath, QPalette, QPen
from PySide6.QtWidgets import QGraphicsItem, QGraphicsObject, QGraphicsScene, QGraphicsView

from ...utils.map_layout import GAP_X, HEIGHT, WIDTH, Layout

FEW_LINES = 12              # up to here every line has its text
_TEXT = GAP_X - 46          # width of such a text
_LEFT, _TOP = 170, 40       # room for the headings


def _lines(text: str, metrics: QFontMetricsF, width: float, most: int) -> List[str]:
    out, words = [], text.split()
    while words and len(out) < most:
        line = words.pop(0)
        while words and metrics.horizontalAdvance(f"{line} {words[0]}") <= width:
            line += " " + words.pop(0)
        if len(out) == most - 1 and words:
            line = f"{line} {' '.join(words)}"
            words = []
        out.append(metrics.elidedText(line, Qt.TextElideMode.ElideRight, width))
    return out


class _Paper(QGraphicsObject):
    def __init__(self, view: "PaperMap", paper: dict, state: str):
        super().__init__()
        self.view, self.paper, self.state = view, paper, state
        self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIsSelectable)
        self.setToolTip(f"{paper['title']}\n{state}")
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setZValue(2)

    def boundingRect(self) -> QRectF:
        return QRectF(-2, -2, WIDTH + 4, HEIGHT + 4)

    def paint(self, p: QPainter, _option, _widget=None) -> None:
        colours = self.view.palette()
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        near = self.view.near(self.paper["id"])
        p.setOpacity(1.0 if near else 0.4)
        p.setBrush(colours.color(QPalette.ColorRole.Base))
        p.setPen(QPen(colours.color(QPalette.ColorRole.Highlight if self.isSelected() else QPalette.ColorRole.Mid), 2.5 if self.isSelected() else 1))
        p.drawRoundedRect(QRectF(0, 0, WIDTH, HEIGHT), 6, 6)
        p.setPen(colours.color(QPalette.ColorRole.Text))
        font = QFont(self.view.font())
        font.setPixelSize(12)
        p.setFont(font)
        metrics = QFontMetricsF(font)
        for i, line in enumerate(_lines(self.paper["title"], metrics, WIDTH - 16, 2)):
            p.drawText(QPointF(8, 17 + i * 15), line)
        font.setPixelSize(11)
        font.setItalic(True)
        p.setFont(font)
        p.drawText(QPointF(8, HEIGHT - 8), QFontMetricsF(font).elidedText(self.state, Qt.TextElideMode.ElideRight, WIDTH - 16))

    def mouseDoubleClickEvent(self, _event) -> None:
        self.view.opened.emit(self.paper["id"])


class PaperMap(QGraphicsView):
    selected = Signal(str)          # a paper id; "" = none
    opened = Signal(str)            # double click

    def __init__(self):
        super().__init__()
        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setRenderHint(QPainter.RenderHint.Antialiasing)
        self.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setViewportUpdateMode(QGraphicsView.ViewportUpdateMode.FullViewportUpdate)
        self.papers: Dict[str, _Paper] = {}
        self.lines: List[Tuple[str, str, str]] = []             # from, to, text
        self._layout, self._chosen = Layout(), ""
        self._scene.selectionChanged.connect(self._changed)

    def set_map(self, layout: Layout, papers: Dict[str, dict], lines: Sequence[Tuple[str, str, str]], states: Dict[str, str]) -> None:
        """``lines``: (from, to, text), from what was earlier to what came of it."""
        keep = self._chosen
        self._scene.blockSignals(True)
        self._scene.clear()
        self._layout, self.papers = layout, {}
        self.lines = [x for x in lines if x[0] in layout.at and x[1] in layout.at]
        for i, (x, y) in layout.at.items():
            item = self.papers[i] = _Paper(self, papers[i], states.get(i, ""))
            item.setPos(x, y)
            self._scene.addItem(item)
        width = max((x for _, x in layout.columns), default=0) + WIDTH
        height = max((y + h for _, y, h in layout.rows), default=0)
        self._scene.setSceneRect(-_LEFT, -_TOP, width + _LEFT + 60, height + _TOP + 60)
        self._chosen = keep if keep in self.papers else ""
        if self._chosen:
            self.papers[self._chosen].setSelected(True)
        self._scene.blockSignals(False)
        if keep != self._chosen:
            self.selected.emit("")
        self.viewport().update()

    # ------------------------------------------------------------------ selecting
    def select(self, paper_id: str) -> None:
        if paper_id in self.papers:
            self._scene.clearSelection()
            self.papers[paper_id].setSelected(True)
            self.ensureVisible(self.papers[paper_id], 60, 60)

    def selected_id(self) -> str:
        return self._chosen

    def _changed(self) -> None:
        self._chosen = next((i for i, item in self.papers.items() if item.isSelected()), "")
        self.viewport().update()
        self.selected.emit(self._chosen)

    def near(self, paper_id: str) -> bool:
        """Itself or one line away from the selected paper; everything when none is selected."""
        return not self._chosen or paper_id == self._chosen or any({paper_id, self._chosen} == {a, b} for a, b, _ in self.lines)

    def has_text(self, line: Tuple[str, str, str]) -> bool:
        return bool(line[2]) and (self._chosen in line[:2] if self._chosen else len(self.lines) <= FEW_LINES)

    # ------------------------------------------------------------------ drawing
    def drawBackground(self, p: QPainter, rect: QRectF) -> None:
        colours = self.palette()
        p.fillRect(rect, colours.color(QPalette.ColorRole.Window))
        font = QFont(self.font())
        font.setPixelSize(13)
        font.setBold(True)
        p.setFont(font)
        band = QColor(colours.color(QPalette.ColorRole.AlternateBase))
        for i, (name, y, height) in enumerate(self._layout.rows):
            if name and i % 2 == 0:
                p.fillRect(QRectF(self.sceneRect().left(), y - 14, self.sceneRect().width(), height + 28), band)
        p.setPen(colours.color(QPalette.ColorRole.Text))
        for name, x in self._layout.columns:
            p.drawText(QRectF(x, -_TOP, WIDTH, 24), Qt.AlignmentFlag.AlignCenter, name)
        for name, y, height in self._layout.rows:
            p.drawText(QRectF(-_LEFT + 8, y, _LEFT - 24, max(height, HEIGHT)), int(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft) | int(Qt.TextFlag.TextWordWrap), name)
        for line in self.lines:
            self._draw_line(p, line)

    def _path(self, line: Tuple[str, str, str]) -> Tuple[QPainterPath, QPointF]:
        (ax, ay), (bx, by) = self._layout.at[line[0]], self._layout.at[line[1]]
        start = QPointF(ax + WIDTH, ay + HEIGHT / 2)
        path = QPainterPath(start)
        if bx > ax:                                             # forward: into the left side
            end = QPointF(bx, by + HEIGHT / 2)
            pull = min(90.0, (end.x() - start.x()) / 2)
            path.cubicTo(start + QPointF(pull, 0), end - QPointF(pull, 0), end)
        else:                                                   # the same year, or an earlier one: around the right side
            end = QPointF(bx + WIDTH, by + HEIGHT / 2)
            path.cubicTo(start + QPointF(60, 0), end + QPointF(60, 0), end)
        return path, end

    def _draw_line(self, p: QPainter, line: Tuple[str, str, str]) -> None:
        colours = self.palette()
        mine = self._chosen in line[:2]
        colour = colours.color(QPalette.ColorRole.Highlight if mine and self._chosen else QPalette.ColorRole.Text)
        path, end = self._path(line)
        p.setOpacity(1.0 if mine or not self._chosen else 0.15)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(colour, 2 if mine and self._chosen else 1.2))
        p.drawPath(path)
        angle = math.radians(-path.angleAtPercent(0.98))
        head = QPainterPath(end)
        for turn in (2.7, -2.7):
            head.lineTo(end + QPointF(math.cos(angle + turn) * 10, math.sin(angle + turn) * 10))
        head.closeSubpath()
        p.fillPath(head, colour)
        p.setOpacity(1.0)

    def texts(self) -> List[Tuple[QRectF, List[str]]]:
        """What the lines say: each text in the space before the paper that made the change, so that it covers no paper."""
        font = QFont(self.font())
        font.setPixelSize(11)
        metrics, out = QFontMetricsF(font), []
        for line in sorted((x for x in self.lines if self.has_text(x)), key=lambda x: self._layout.at[x[1]][::-1]):
            (ax, _), (bx, by) = self._layout.at[line[0]], self._layout.at[line[1]]
            words = _lines(line[2], metrics, _TEXT, 2)
            width = max(metrics.horizontalAdvance(w) for w in words) + 10
            left = bx - 18 - width if bx > ax else bx + WIDTH + 18
            box = QRectF(left, by + (HEIGHT - 14 * len(words) - 6) / 2, width, 14 * len(words) + 6)
            while hit := next((t for t, _ in out if box.intersects(t)), None):
                box.moveTop(hit.bottom() + 3)
            out.append((box, words))
        return out

    def drawForeground(self, p: QPainter, _rect: QRectF) -> None:
        colours, font = self.palette(), QFont(self.font())
        font.setPixelSize(11)
        p.setFont(font)
        for box, words in self.texts():
            p.setPen(QPen(colours.color(QPalette.ColorRole.Mid), 1))
            p.setBrush(colours.color(QPalette.ColorRole.Base))
            p.drawRoundedRect(box, 4, 4)
            p.setPen(colours.color(QPalette.ColorRole.Text))
            p.drawText(box, Qt.AlignmentFlag.AlignCenter, "\n".join(words))

    # ------------------------------------------------------------------ size
    def fit(self) -> None:
        """All of it, but never so small that it cannot be read, nor larger than drawn."""
        self.resetTransform()
        room, whole = self.viewport().size(), self.sceneRect()
        if whole.width() > 0 and whole.height() > 0:
            size = min(1.0, max(0.75, min(room.width() / whole.width(), room.height() / whole.height())))
            self.scale(size, size)
        self.horizontalScrollBar().setValue(self.horizontalScrollBar().minimum())
        self.verticalScrollBar().setValue(self.verticalScrollBar().minimum())

    def wheelEvent(self, event) -> None:
        if event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            now, step = self.transform().m11(), 1.15 if event.angleDelta().y() > 0 else 1 / 1.15
            if 0.2 <= now * step <= 3:
                self.scale(step, step)
            event.accept()
        else:
            super().wheelEvent(event)
