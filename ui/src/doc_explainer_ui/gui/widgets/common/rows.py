"""Tables whose rows are read like a list: a title with a line below it, a state in a small box, a bar with its number."""
from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

from PySide6.QtCore import QEvent, QModelIndex, QPoint, QRect, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFont, QFontMetrics, QPainter
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QHeaderView, QStyle, QStyledItemDelegate, QStyleOptionViewItem, QTableWidget,
                               QTableWidgetItem)

from ...styles.theme import now

_ROLE = Qt.ItemDataRole.UserRole
BELOW, LEAD, TONE, SHARE, PARTS = _ROLE + 8, _ROLE + 9, _ROLE + 10, _ROLE + 11, _ROLE + 12
_WRAP = int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop) | int(Qt.TextFlag.TextWordWrap)
GRIP = "grip"                   # as LEAD: the row can be dragged
X, Y = 12, 11                   # room around the text of a cell, as in the style sheet


def tone_colours(tone: str) -> Tuple[str, str]:
    """(ground, text) of a small box."""
    t = now()
    return {"good": (t.accent_soft, t.accent_primary), "warn": (t.warning_soft, t.warning)}.get(tone, (t.background_tertiary, t.text_primary))


def empty_cell(delegate: QStyledItemDelegate, p: QPainter, option, index) -> QFont:
    """The ground of the cell without its text, which the caller draws. Returns the font."""
    o = QStyleOptionViewItem(option)
    delegate.initStyleOption(o, index)
    font, o.text = QFont(o.font), ""
    (o.widget.style() if o.widget else QApplication.style()).drawControl(QStyle.ControlElement.CE_ItemViewItem, o, p, o.widget)
    return font


def small(font: QFont) -> QFont:
    out = QFont(font)
    out.setPointSizeF(max(7.0, font.pointSizeF() - 1))
    return out


class TitleCell(QStyledItemDelegate):
    """The item's text in bold, below it ``BELOW``; before both a number or a grip (``LEAD``)."""

    def paint(self, p, option, index) -> None:
        font, t = empty_cell(self, p, option, index), now()
        font.setBold(True)
        room, metrics = option.rect.adjusted(X, Y, -X, 0), QFontMetrics(font)
        lead, below = index.data(LEAD), index.data(BELOW)
        p.save()
        if lead == GRIP:
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(t.text_disabled))
            for n in range(6):
                p.drawEllipse(QPoint(room.left() + 1 + 5 * (n % 2), room.top() + metrics.height() // 2 - 5 + 5 * (n // 2)), 1, 1)
        elif lead:
            p.setFont(index.data(Qt.ItemDataRole.FontRole) or option.font)
            p.setPen(QColor(t.text_primary))
            p.drawText(room, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop, str(lead))
        if lead:
            room.setLeft(room.left() + (18 if lead == GRIP else 34))
        p.setFont(font)
        p.setPen(QColor(t.text_primary))
        p.drawText(room, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop, metrics.elidedText(index.data() or "", Qt.TextElideMode.ElideRight, room.width()))
        if below:
            font = small(font)
            font.setBold(False)
            p.setFont(font)
            p.setPen(QColor(t.text_secondary))
            p.drawText(room.translated(0, metrics.height() + 2), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop,
                       QFontMetrics(font).elidedText(below, Qt.TextElideMode.ElideRight, room.width()))
        p.restore()

    def sizeHint(self, option, index) -> QSize:
        height = QFontMetrics(option.font).height()
        return QSize(160, 2 * Y + height + (2 + QFontMetrics(small(option.font)).height() if index.data(BELOW) else 0))


class TagCell(QStyledItemDelegate):
    """The item's text in a small box, coloured by ``TONE``: good | warn | nothing."""

    def paint(self, p, option, index) -> None:
        font, text = small(empty_cell(self, p, option, index)), index.data()
        if not text:
            return
        font.setBold(True)
        metrics, (ground, ink) = QFontMetrics(font), tone_colours(index.data(TONE))
        text = metrics.elidedText(text, Qt.TextElideMode.ElideRight, option.rect.width() - 2 * X - 16)
        box = QRect(option.rect.left() + X, option.rect.top() + Y - 2, metrics.horizontalAdvance(text) + 16, metrics.height() + 6)
        p.save()
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(ground))
        p.drawRoundedRect(QRectF(box), 3, 3)
        p.setFont(font)
        p.setPen(QColor(ink))
        p.drawText(box, Qt.AlignmentFlag.AlignCenter, text)
        p.restore()

    def sizeHint(self, option, index) -> QSize:
        font = small(option.font)
        font.setBold(True)
        metrics = QFontMetrics(font)
        return QSize(metrics.horizontalAdvance(index.data() or "") + 2 * X + 18, metrics.height() + 4 + 2 * Y)


def track_of(option, p: QPainter, text: str, font: QFont) -> QRect:
    """Where a bar lies in its cell, beside the first line of the row's title; draws ``text`` behind it."""
    font, line = small(font), QFontMetrics(font).height()
    p.setFont(font)
    p.setPen(QColor(now().text_secondary))
    room = option.rect.adjusted(X, Y, -X, 0)
    room.setHeight(line)
    p.drawText(room, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, text)
    width = QFontMetrics(font).horizontalAdvance("100%") + 8
    return QRect(room.left(), room.center().y() - 4, max(0, room.width() - width), 9)


class BarCell(QStyledItemDelegate):
    """``SHARE`` (0 to 1) as a bar, with the item's text behind it. Not the ribbon: this is work done, not what was read."""

    def paint(self, p, option, index) -> None:
        font, share = empty_cell(self, p, option, index), index.data(SHARE)
        if share is None:
            return
        p.save()
        track = track_of(option, p, index.data() or "", font)
        p.fillRect(track, QColor(now().border_color))
        p.fillRect(QRect(track.topLeft(), QSize(round(track.width() * min(1.0, share)), track.height())), QColor(now().text_secondary))
        p.restore()

    def sizeHint(self, option, index) -> QSize:
        return QSize(170, 2 * Y + QFontMetrics(option.font).height())


TITLE, SMALL, TEXT, MUTED, PLACE = "title", "small", "text", "muted", "place"       # the parts of a WrapCell


class WrapCell(QStyledItemDelegate):
    """``PARTS`` below each other, each over as many lines as it needs: a list of (words, kind). A PLACE is a link into a document:
    ``place_clicked`` says which part of the cell was pressed. The table must wrap its words, or the rows stay one line high."""
    place_clicked = Signal(QModelIndex, int)
    lead = 0                                        # room before the words, for what a subclass draws there

    def _laid_out(self, font: QFont, index, width: int) -> List[tuple]:
        """(font, kind, rect, words) for each part, from 0, 0 on."""
        out, y = [], 0
        for words, kind in index.data(PARTS) or ():
            f = small(font) if kind in (SMALL, PLACE) else QFont(font)
            f.setBold(kind in (TITLE, PLACE))
            m = QFontMetrics(f)
            if kind == PLACE:
                rect = QRect(0, y + 3, min(width, m.horizontalAdvance(words) + 12), m.height() + 4)
            else:
                rect = QRect(0, y, width, m.boundingRect(QRect(0, 0, width, 100000), _WRAP, words).height())
            out.append((f, kind, rect, words))
            y = rect.bottom() + 5
        return out

    def paint(self, p, option, index) -> None:
        t, font = now(), empty_cell(self, p, option, index)
        p.save()
        p.setClipRect(option.rect)
        p.translate(option.rect.left() + X + self.lead, option.rect.top() + Y)
        for f, kind, rect, words in self._laid_out(font, index, option.rect.width() - 2 * X - self.lead):
            p.setFont(f)
            if kind == PLACE:
                p.fillRect(rect, QColor(t.ribbon_soft))
                p.setPen(QColor(t.ribbon))
                p.drawText(rect, Qt.AlignmentFlag.AlignCenter, words)
            else:
                p.setPen(QColor(t.text_secondary if kind in (SMALL, MUTED) else t.text_primary))
                p.drawText(rect, _WRAP, words)
        p.restore()

    def sizeHint(self, option, index) -> QSize:
        parts = self._laid_out(index.data(Qt.ItemDataRole.FontRole) or option.font, index, max(80, option.rect.width() - 2 * X - self.lead))
        return QSize(160, 2 * Y + (parts[-1][2].bottom() + 1 if parts else QFontMetrics(option.font).height()))

    def place_at(self, at: QPoint, option, index) -> int:
        """The number of the part under the mouse, -1 = no place there."""
        at = at - option.rect.topLeft() - QPoint(X + self.lead, Y)
        parts = self._laid_out(index.data(Qt.ItemDataRole.FontRole) or option.font, index, option.rect.width() - 2 * X - self.lead)
        return next((n for n, (_, kind, rect, _w) in enumerate(parts) if kind == PLACE and rect.contains(at)), -1)

    def editorEvent(self, event, model, option, index) -> bool:
        if event.type() == QEvent.Type.MouseButtonRelease and event.button() == Qt.MouseButton.LeftButton:
            n = self.place_at(event.position().toPoint(), option, index)
            if n >= 0:
                self.place_clicked.emit(index, n)
                return True
        return super().editorEvent(event, model, option, index)


def make_rows(table: QTableWidget, columns: Sequence[str]) -> None:
    """Whole rows are selected, nothing is typed into them, and a thin line stands between them."""
    table.setProperty("rows", True)
    table.setColumnCount(len(columns))
    table.setHorizontalHeaderLabels(list(columns))
    table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
    table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    table.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
    table.setShowGrid(False)
    table.setWordWrap(False)
    table.verticalHeader().hide()
    table.verticalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
    table.horizontalHeader().setHighlightSections(False)
    table.horizontalHeader().setDefaultAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)


def cell(text: str, tip: Optional[str] = None, **data) -> QTableWidgetItem:
    """``data``: below, lead, tone, share, parts. The tip says everything, also what the column is too narrow for."""
    item = QTableWidgetItem(text)
    item.setTextAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
    item.setToolTip(text if tip is None else tip)
    for role, name in ((BELOW, "below"), (LEAD, "lead"), (TONE, "tone"), (SHARE, "share"), (PARTS, "parts")):
        if name in data:
            item.setData(role, data[name])
    if data.get("below"):
        item.setData(Qt.ItemDataRole.AccessibleTextRole, f"{text}, {data['below']}")
    return item
