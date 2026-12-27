"""The app's icons: small line drawings (SVG, 24x24), the same on every system. No icon theme or download needed."""
from __future__ import annotations

import base64
from functools import lru_cache

from PySide6.QtCore import QByteArray, QRectF, QSize, Qt
from PySide6.QtGui import QColor, QFont, QGuiApplication, QIcon, QIconEngine, QPainter, QPalette, QPixmap

from .theme import THEMES, now
from PySide6.QtSvg import QSvgRenderer

ON_ACCENT = "on accent"                         # as the colour of an icon: for a filled button
COLOUR, ALERT = "#5a6b8c", "#c0392b"            # for pictures made once; icon() follows the theme

_PAGE = '<path d="M6 3h8l4 4v14H6z"/><path d="M14 3v4h4"/>'
_GLASS = '<circle cx="10" cy="10" r="6"/><path d="M15 15l6 6"/>'
_SHAPES = {
    "settings": ('<circle cx="12" cy="12" r="3"/><path d="M12 2v4M12 18v4M2 12h4M18 12h4M5 5l3 3M16 16l3 3M19 5l-3 3'
                 'M8 16l-3 3"/>'),
    "mode": '<path d="M12 6C10 4 6 4 3 5v14c3-1 7-1 9 1 2-2 6-2 9-1V5c-3-1-7-1-9 1zM12 6v14"/>',
    "open": '<path d="M3 6h6l2 2h10v11H3z"/>',
    "link": '<path d="M10 14a4 4 0 0 0 6 0l3-3a4 4 0 0 0-6-6l-1 1"/><path d="M14 10a4 4 0 0 0-6 0l-3 3a4 4 0 0 0 6 6l1-1"/>',
    "recent": '<circle cx="12" cy="12" r="9"/><path d="M12 7v5l4 2"/>',
    "library": '<path d="M5 4v16M9 4v16M13 4v16M16 5l4 15"/>',
    "search": _GLASS,
    "zoom_in": _GLASS + '<path d="M7 10h6M10 7v6"/>',
    "zoom_out": _GLASS + '<path d="M7 10h6"/>',
    "pages": _PAGE + '<path d="M9 12h6M9 16h6"/>',
    "quiz": '<circle cx="12" cy="12" r="9"/><path d="M9.5 9.5a2.5 2.5 0 1 1 3.5 2.3c-.7.3-1 .9-1 1.7"/><path d="M12 17v.01"/>',
    "ask_library": '<path d="M4 5h16v11H11l-4 4v-4H4z"/><path d="M8 9h8M8 12h5"/>',
    "bell": '<path d="M6 10a6 6 0 0 1 12 0c0 5 2 6 2 7H4c0-1 2-2 2-7z"/><path d="M10 20a2 2 0 0 0 4 0"/>',
    "review": '<path d="M4 8h13v11H4z"/><path d="M8 8V5h12v11h-3"/><path d="M7.5 13.5l2 2 4-4"/>',
    "research": '<circle cx="6" cy="6" r="3"/><circle cx="18" cy="6" r="3"/><circle cx="12" cy="18" r="3"/><path d="M7.5 9l3 6M16.5 9l-3 6"/>',
    "progress": '<path d="M4 4v16h16"/><path d="M7 15l4-4 3 3 5-6"/>',
    "export": '<path d="M12 4v11M7 11l5 5 5-5M4 20h16"/>',
    "jobs": '<path d="M9 6h11M9 12h11M9 18h11M4 6h.01M4 12h.01M4 18h.01"/>',
    "sidebar": '<path d="M3 4h18v16H3z"/><path d="M15 4v16"/>',
    "contents": '<path d="M3 4h18v16H3z"/><path d="M9 4v16"/>',
    "grid": '<path d="M4 4h6v6H4zM14 4h6v6h-6zM4 14h6v6H4zM14 14h6v6h-6z"/>',
    "outline": '<path d="M4 6h.01M4 12h.01M4 18h.01M9 6h11M9 12h11M9 18h11"/>',
    "theme": '<circle cx="12" cy="12" r="9"/><path d="M12 3a9 9 0 0 1 0 18z" fill="currentColor"/>',
    "add": '<path d="M12 5v14M5 12h14"/>',
    "edit": '<path d="M4 20l4-1L19 8l-3-3L5 16z"/>',
    "delete": '<path d="M4 7h16M9 7V4h6v3M6 7l1 13h10l1-13"/>',
    "back": '<path d="M15 5l-7 7 7 7"/>',
    "forward": '<path d="M9 5l7 7-7 7"/>',
    "up": '<path d="M12 19V5M6 11l6-6 6 6"/>',
    "down": '<path d="M12 5v14M6 13l6 6 6-6"/>',
    "reload": '<path d="M19 12a7 7 0 1 1-2-5l2 2M19 4v5h-5"/>',
    "external": '<path d="M10 5H5v14h14v-5M14 4h6v6M20 4l-9 9"/>',
    "copy": '<path d="M9 9h11v11H9z"/><path d="M5 15H4V4h11v1"/>',
    "note": _PAGE + '<path d="M9 12h6M9 16h4"/>',
    "mic": '<path d="M9 6a3 3 0 0 1 6 0v5a3 3 0 0 1-6 0z"/><path d="M5 11a7 7 0 0 0 14 0M12 18v3"/>',
    "stop": '<path d="M7 7h10v10H7z" fill="currentColor"/>',
    "speaker": '<path d="M4 9v6h4l5 4V5L8 9z"/><path d="M16 9a4 4 0 0 1 0 6M18.5 6.5a8 8 0 0 1 0 11"/>',
    "summary": '<path d="M12 3l2 6 6 2-6 2-2 6-2-6-6-2 6-2z"/>',
    "chart": '<path d="M4 20h16M7 20v-7M12 20V5M17 20v-10"/>',
    "lock": '<path d="M5 11h14v10H5z"/><path d="M8 11V8a4 4 0 0 1 8 0v3"/>',
    "more": '<path d="M5 12h.01M12 12h.01M19 12h.01" stroke-width="3"/>',
    "check": '<path d="M5 12l5 5L20 7"/>',
    "snip": '<path d="M4 8V4h4M16 4h4v4M20 16v4h-4M8 20H4v-4"/><path d="M9 9h6v6H9z"/>',
    "close": '<path d="M6 6l12 12M18 6L6 18"/>',
    "wait": '<path d="M7 3h10M7 21h10M8 3c0 6 8 6 8 9s-8 3-8 9M16 3c0 6-8 6-8 9s8 3 8 9"/>',
    "pause": '<path d="M9 5v14M15 5v14"/>',
    "warning": '<path d="M12 3l10 18H2z"/><path d="M12 10v5M12 18v.01"/>',
    "cancelled": '<circle cx="12" cy="12" r="9"/><path d="M6 6l12 12"/>',
    "bookmark": '<path d="M7 3h10v18l-5-4-5 4z"/>',
}


@lru_cache(maxsize=None)
def pixmap(name: str, size: int = 24, colour: str = COLOUR) -> QPixmap:
    svg = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" '
           f'stroke-linecap="round" stroke-linejoin="round">{_SHAPES[name]}</svg>').replace("currentColor", colour)
    out = QPixmap(size, size)
    out.fill(Qt.GlobalColor.transparent)
    painter = QPainter(out)
    QSvgRenderer(QByteArray(svg.encode())).render(painter)
    painter.end()
    return out


class _Drawn(QIconEngine):
    """Drawn when it is shown, in the colour that text has then: an icon made under one theme is right under the next."""

    def __init__(self, name: str, colour: str = "", count: int = 0):
        super().__init__()
        self.name, self.colour, self.count = name, colour, count

    def paint(self, painter, rect, mode, state) -> None:
        colour = now().text_on_accent if self.colour == ON_ACCENT else self.colour or QGuiApplication.palette().color(QPalette.ColorRole.WindowText).name()
        side = min(rect.width(), rect.height())
        place = QRectF(rect.x() + (rect.width() - side) / 2, rect.y() + (rect.height() - side) / 2, side, side)
        painter.save()
        if mode == QIcon.Mode.Disabled:
            painter.setOpacity(painter.opacity() * 0.4)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        painter.drawPixmap(place, pixmap(self.name, 48, colour), QRectF(0, 0, 48, 48))
        if self.count:
            painter.translate(place.topLeft())
            painter.scale(side / 48, side / 48)
            self._badge(painter)
        painter.restore()

    def _badge(self, painter) -> None:
        text = str(self.count) if self.count < 100 else "99"
        width = 26 if len(text) == 1 else 36
        place = QRectF(48 - width, 0, width, 26)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(ALERT))
        painter.drawRoundedRect(place, 13, 13)
        font = QFont()
        font.setPixelSize(22)
        font.setBold(True)
        painter.setFont(font)
        painter.setPen(QColor("#ffffff"))
        painter.drawText(place, Qt.AlignmentFlag.AlignCenter, text)

    def pixmap(self, size: QSize, mode, state) -> QPixmap:
        out = QPixmap(size)
        out.fill(Qt.GlobalColor.transparent)
        painter = QPainter(out)
        self.paint(painter, out.rect(), mode, state)
        painter.end()
        return out

    def clone(self) -> QIconEngine:
        return _Drawn(self.name, self.colour, self.count)


def icon(name: str, colour: str = "") -> QIcon:
    """``colour`` only for a meaning (an alert) or a filled button (``ON_ACCENT``); without it the icon has the colour of the text."""
    _SHAPES[name]                                   # a wrong name fails here, not when it is painted
    return QIcon(_Drawn(name, colour))


def numbered(name: str, count: int) -> QIcon:
    """The icon with a small number in its corner, which is seen also where the toolbar has no room for names."""
    return QIcon(_Drawn(name, "", count))


def inline(name: str, size: int = 16) -> str:
    """The icon as an ``<img>`` for rich text in a label."""
    from PySide6.QtCore import QBuffer, QIODevice

    buffer = QBuffer()
    buffer.open(QIODevice.OpenModeFlag.WriteOnly)
    pixmap(name, size).save(buffer, "PNG")
    data = base64.b64encode(bytes(buffer.data())).decode("ascii")
    return f'<img src="data:image/png;base64,{data}" width="{size}" height="{size}" style="vertical-align: middle;">'


def swatch(name: str) -> QIcon:
    """A theme in small: its ground with its accent and its ribbon."""
    theme = next((t for t in THEMES if t.name == name), None)
    if theme is None:
        return QIcon()
    out = QPixmap(56, 40)
    out.fill(QColor(theme.background_primary))
    painter = QPainter(out)
    painter.fillRect(QRectF(0, 0, 14, 40), QColor(theme.background_tertiary))
    painter.fillRect(QRectF(22, 8, 26, 8), QColor(theme.accent_primary))
    painter.fillRect(QRectF(22, 24, 18, 8), QColor(theme.ribbon))
    painter.setPen(QColor(theme.text_secondary))
    painter.drawRect(QRectF(0, 0, 55, 39))
    painter.end()
    return QIcon(out)
