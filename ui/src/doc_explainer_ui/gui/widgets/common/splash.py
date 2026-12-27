"""The start-up picture: a highlighted passage in an open book grows into a graph of ideas, one for each step done.

Drawn in code, so it is sharp on every screen and shows real progress.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Tuple

from PySide6.QtCore import QPointF, QRect, QRectF, Qt
from PySide6.QtGui import QColor, QCursor, QFont, QGuiApplication, QLinearGradient, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import QApplication, QSplashScreen

WIDTH, HEIGHT, CORNER = 720, 420, 14


@dataclass(frozen=True)
class Look:
    field: Tuple[str, str]
    page: Tuple[str, str]
    cover: str
    shade: str
    text: str
    soft: str
    line: str
    node: str
    track: str


CLOTH = Look(("#1a6a5d", "#0f4a42"), ("#ffffff", "#e3ece9"), "#0a3630", "#0d4038", "#ffffff", "#cfe3de", "#c6d1ce", "#12564c", "#45ffffff")
PARCHMENT = Look(("#8a5130", "#5f3219"), ("#fffaf0", "#efe0c2"), "#40210f", "#4d2814", "#fff9ec", "#ecd9b8", "#cdbb98", "#6b3a1e", "#45ffffff")
HARBOUR = Look(("#2b62ab", "#183f74"), ("#ffffff", "#e1eaf6"), "#102b50", "#163a6b", "#ffffff", "#d0dff2", "#bfcbda", "#1d4a86", "#45ffffff")
NIGHT = Look(("#1e2d30", "#0f1a1c"), ("#eef4f2", "#c9d6d2"), "#7cc9b5", "#0a1214", "#eef4f2", "#a6b6b6", "#a9bab6", "#2f7d6b", "#26ffffff")
LOOKS = {"light": CLOTH, "harbour": HARBOUR, "sepia": PARCHMENT, "dark": NIGHT, "high_contrast": NIGHT}
MARK, RING = QColor("#ffd54a"), QColor("#ffffff")

PASSAGE = (486, 216)                                    # the end of the highlighted words
NODES = ((588, 206, 13), (654, 164, 10), (606, 112, 14), (540, 58, 10), (672, 74, 12), (694, 236, 9))       # x, y, radius
# to node n: (from which one, -1 = the passage; the point the line bends towards)
BRANCHES = ((-1, (528, 112)), (0, (610, 176)), (0, (576, 158)), (2, (590, 74)), (2, (628, 78)), (1, (690, 186)))
STEPS = len(NODES)


def _curve(points, start: float = 0.0, end: float = 1.0) -> QPainterPath:
    """The piece between two fractions of the curve that ``points`` (start, bends, end) describe."""
    def at(t):
        row = [QPointF(*xy) for xy in points]
        while len(row) > 1:
            row = [a * (1 - t) + b * t for a, b in zip(row, row[1:])]
        return row[0]

    path = QPainterPath(at(start))
    for i in range(1, 33):
        path.lineTo(at(start + (end - start) * i / 32))
    return path


def _ease(t: float) -> float:
    return 1 - (1 - max(0.0, min(1.0, t))) ** 3


def _pages(x: float, side: int) -> QPainterPath:
    """One page of the book, from its spine outwards (``side`` -1 = left, 1 = right)."""
    path = QPainterPath(QPointF(x, 156))
    path.cubicTo(x + side * 50, 122, x + side * 140, 120, x + side * 220, 142)
    path.lineTo(x + side * 220, 350)
    path.cubicTo(x + side * 140, 326, x + side * 50, 328, x, 360)
    path.closeSubpath()
    return path


def _shape(*steps) -> QPainterPath:
    path = QPainterPath(QPointF(*steps[0]))
    for s in steps[1:]:
        path.lineTo(*s) if len(s) == 2 else path.quadTo(*s) if len(s) == 4 else path.cubicTo(*s)
    path.closeSubpath()
    return path


def paint(p: QPainter, look: Look, done: float, message: str = "") -> None:
    """The whole picture on a 720 x 420 surface, with ``done`` (0 to ``STEPS``) steps finished."""
    p.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.TextAntialiasing)
    outline = QPainterPath()
    outline.addRoundedRect(QRectF(0, 0, WIDTH, HEIGHT), CORNER, CORNER)
    field = QLinearGradient(0, 0, WIDTH * 0.6, HEIGHT)
    field.setColorAt(0, QColor(look.field[0]))
    field.setColorAt(1, QColor(look.field[1]))
    p.fillPath(outline, field)

    def pen(colour, width):
        return QPen(QColor(colour), width, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)

    # the book, cut off by the right edge
    p.fillPath(_shape((262, 420), (300, 352), (380, 330, 470, 336, 520, 368), (570, 336, 660, 330, 740, 352), (740, 420)).intersected(outline),
               QColor(look.shade))
    p.fillPath(_shape((288, 150), (288, 362), (380, 338, 470, 342, 508, 368), (520, 378, 532, 368),
                           (570, 342, 660, 338, 752, 362), (752, 150)).intersected(outline), QColor(look.cover))
    for side in (-1, 1):
        paper = QLinearGradient(520 + side * 220, 0, 520, 0)
        for at, colour in ((0, look.page[0]), (0.72, look.page[0]), (1, look.page[1])):
            paper.setColorAt(at, QColor(colour))
        p.fillPath(_pages(520, side).intersected(outline), paper)

    def left(y):
        return (322, y), (380, y - 20), (450, y - 20), (500, y + 9)

    def right(y):
        return (540, y + 9), (590, y - 20), (660, y - 20), (712, y)

    highlight = pen(MARK, 17)
    highlight.setCapStyle(Qt.PenCapStyle.FlatCap)
    p.strokePath(_curve(left(216), 0.42, 0.94), highlight)
    for i, y in enumerate((176, 196, 216, 236, 256, 276, 296)):
        p.strokePath(_curve(left(y), 0, 0.62 if i == 5 else 1), pen(look.line, 5))
    for i, y in enumerate((262, 282, 302)):
        p.strokePath(_curve(right(y), 0, 0.55 if i == 2 else 1), pen(look.line, 5))

    # what grows out of it
    for n, (parent, bend) in enumerate(BRANCHES):
        grown = _ease((done - n) / 0.8)
        if grown > 0:
            start = PASSAGE if parent < 0 else NODES[parent][:2]
            branch = _curve((start, bend, NODES[n][:2]), 0, grown)
            p.strokePath(branch, pen(RING, 8))
            p.strokePath(branch, pen(look.node if n else MARK, 4))
    for n, (x, y, radius) in enumerate(NODES):
        grown = _ease((done - n - 0.55) / 0.45)
        if grown > 0:
            newest = n + 1 >= done
            p.setPen(QPen(RING, 3.5 * grown))
            p.setBrush(MARK if newest else QColor(look.node))
            p.drawEllipse(QPointF(x, y), radius * grown, radius * grown)

    def text(x, y, words, size, colour, weight=QFont.Weight.Normal):
        font = QFont()
        font.setFamilies(["Inter", "Segoe UI", "Noto Sans", "Helvetica Neue", "DejaVu Sans"])
        font.setPixelSize(size)
        font.setWeight(weight)
        if size > 30:
            font.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, -1.2)
        p.setFont(font)
        p.setPen(QColor(colour))
        p.drawText(QPointF(x, y), words)

    text(44, 104, "Doc", 44, look.text, QFont.Weight.Bold)
    text(44, 151, "Explainer", 44, look.text, QFont.Weight.Bold)
    text(45, 184, "A tutor for your documents", 16, look.soft)
    text(45, 356, message, 14, look.soft)
    p.setPen(Qt.PenStyle.NoPen)
    for colour, width in ((QColor(look.track), 190.0), (MARK, 190.0 * min(done / STEPS, 1))):
        p.setBrush(colour)
        p.drawRoundedRect(QRectF(45, 370, width, 4), 2, 2)


class Splash(QSplashScreen):
    GROW_S = 0.09                   # drawing one branch: long enough to see, too short to hold up the start

    def __init__(self, theme: str = "light"):
        ratio = QGuiApplication.primaryScreen().devicePixelRatio()
        surface = QPixmap(round(WIDTH * ratio), round(HEIGHT * ratio))
        surface.setDevicePixelRatio(ratio)
        surface.fill(Qt.GlobalColor.transparent)
        super().__init__(surface)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)      # round corners
        self.look = LOOKS.get(theme, CLOTH)
        self.done, self.message = 0.0, ""

    def show_centred(self) -> None:
        """Wayland desktops place windows themselves and ignore ``move``. There the window fills the desktop, see-through
        and open to clicks, and the picture is drawn in its middle."""
        if QGuiApplication.platformName().startswith("wayland"):
            self.setWindowFlag(Qt.WindowType.WindowTransparentForInput)
            self.showMaximized()
        else:
            screen = QGuiApplication.screenAt(QCursor.pos()) or QGuiApplication.primaryScreen()
            self.move(screen.availableGeometry().center() - self.rect().center())
            self.show()

    def picture_rect(self) -> QRect:
        """Where the picture is in the window."""
        return QRect((self.width() - WIDTH) // 2, (self.height() - HEIGHT) // 2, WIDTH, HEIGHT)

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.translate(self.picture_rect().topLeft())
        paint(painter, self.look, self.done, self.message)
        painter.end()

    def begin(self, message: str) -> None:
        """Say what is happening now."""
        self.message = message
        self._draw()

    def finished_step(self) -> None:
        """Grow the next branch."""
        start, began = self.done, time.monotonic()
        while self.done < start + 1:
            self.done = min(start + 1, start + (time.monotonic() - began) / self.GROW_S)
            self._draw()

    def _draw(self) -> None:
        self.repaint()
        QApplication.processEvents()
