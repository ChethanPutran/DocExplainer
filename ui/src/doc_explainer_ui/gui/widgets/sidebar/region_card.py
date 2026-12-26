"""An equation, figure or table explained, as a card in the conversation (docs/design/d14-equations-and-figures.md).

It is not a message: the service keeps it with the document, so asking again shows it at once and costs nothing."""
from __future__ import annotations

import html
from typing import Callable, List, Optional

from PySide6.QtCore import QEvent, Qt, Signal
from PySide6.QtGui import QGuiApplication, QPixmap
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QSizePolicy, QToolButton, QVBoxLayout

from .math_render import typeset
from ...styles.icons import icon

NOT_STATED = "usual meaning, not stated here"
PICTURE_WIDTH, PICTURE_HEIGHT = 330, 260            # the sidebar is narrow


def region_name(region: dict) -> str:
    """"Equation (3)", "Figure 2", or "Equation" when it has no number."""
    label, kind = region.get("label", ""), region["kind"].capitalize()
    return kind if not label else f"{kind} ({label})" if region["kind"] == "equation" else f"{kind} {label}"


class RegionCard(QFrame):
    place_clicked = Signal(dict)
    again_requested = Signal()
    ask_requested = Signal()
    draw_requested = Signal()

    def __init__(self, region: dict, picture: Optional[bytes] = None):
        super().__init__()
        self.region, self.answer, self._picture, self._places = region, None, picture, []
        self.setObjectName("regionCard")
        box = QVBoxLayout(self)
        box.setContentsMargins(10, 6, 10, 6)
        self.title = QLabel(f"{region_name(region)}, page {region['page']}")
        self.title.setStyleSheet("font-weight: bold;")
        box.addWidget(self.title)
        self.shown = QLabel()                       # the part of the page
        self.shown.setAlignment(Qt.AlignmentFlag.AlignCenter)
        box.addWidget(self.shown)
        self.body = QLabel()
        self.body.setWordWrap(True)
        self.body.setTextFormat(Qt.TextFormat.RichText)
        self.body.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse | Qt.TextInteractionFlag.LinksAccessibleByMouse)
        self.body.linkActivated.connect(self._follow)
        self.body.linkHovered.connect(self._describe)
        box.addWidget(self.body)
        self.copy = self._button("Copy LaTeX", "copy", self._copy_latex)
        self.ask = self._button("Ask about it", "ask_library", self.ask_requested.emit, "Your next questions go with this picture")
        self.again = self._button("Explain again", "reload", self.again_requested.emit, "Ask the model once more")
        self.draw = self._button("Wrong frame? Draw it", "snip", self.draw_requested.emit, "Mark the area yourself and ask about it")
        for pair in ((self.copy, self.ask), (self.again, self.draw)):
            row = QHBoxLayout()
            for button in pair:
                row.addWidget(button)
            row.addStretch()
            box.addLayout(row)
        policy = QSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)
        policy.setHeightForWidth(True)
        self.setSizePolicy(policy)
        self.wait()

    def _button(self, text: str, picture: str, act: Callable, tip: str = "") -> QToolButton:
        button = QToolButton()
        button.setObjectName("saveReply")
        button.setText(text)
        button.setIcon(icon(picture))
        button.setToolTip(tip)
        button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        button.clicked.connect(lambda: act())
        return button

    # ------------------------------------------------------------------ what it shows
    def wait(self) -> None:
        self.answer = None
        self._show_picture(True)
        self.body.setText(f"Looking at the {self.region['kind']}...")
        self._offer(False)

    def fail(self, message: str) -> None:
        self.answer = None
        self._show_picture(True)
        self.body.setText(html.escape(message))
        self._offer(True)

    def show_answer(self, answer: dict) -> None:
        self.answer = answer
        self._offer(True)
        self._write()

    def _offer(self, finished: bool) -> None:
        self.copy.setVisible(bool(self.answer and self.answer.get("latex")))
        for button in (self.again, self.draw):
            button.setVisible(finished)
        self.ask.setVisible(finished and self._picture is not None)

    def _show_picture(self, on: bool) -> None:
        picture = QPixmap()
        on = on and self._picture is not None and picture.loadFromData(self._picture)
        if on:
            ratio = self.devicePixelRatioF()
            size = picture.size().scaled(int(PICTURE_WIDTH * ratio), int(PICTURE_HEIGHT * ratio), Qt.AspectRatioMode.KeepAspectRatio)
            if size.width() < picture.width():
                picture = picture.scaled(size, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
            picture.setDevicePixelRatio(ratio)
            self.shown.setPixmap(picture)
        self.shown.setVisible(bool(on))

    def changeEvent(self, e: QEvent) -> None:
        super().changeEvent(e)
        if e.type() == QEvent.Type.PaletteChange and getattr(self, "answer", None):
            self._write()                           # equations are pictures in the colour of the text

    def _write(self) -> None:
        a, e, self._places = self.answer, html.escape, []
        size = self.body.font().pointSizeF() if self.body.font().pointSizeF() > 0 else 10.0
        colour = self.body.palette().windowText().color().name()

        def link(place: Optional[dict], missing: str) -> str:
            if not place:
                return f"<i>{e(missing)}</i>"
            self._places.append(place)
            return f'<a href="place:{len(self._places) - 1}" style="color: {colour};">page {place["page"]}</a>'

        parts: List[str] = []
        if self.region["kind"] == "equation":
            drawn = typeset(a["latex"], size, colour, display=True)
            self._show_picture(drawn is None)
            if drawn is None:                       # what the page shows, and the LaTeX as it was written
                parts.append(f"<p><code>{e(a['latex'])}</code></p>")
            else:
                parts.append(f"<p>{drawn}</p>")
            if a.get("in_words"):
                parts.append(f"<p>{e(a['in_words'])}</p>")
            rows = "".join(f'<tr><td style="padding: 3px 10px 3px 0;">{typeset(s["symbol"], size, colour) or "<code>" + e(s["symbol"]) + "</code>"}</td>'
                           f'<td style="padding: 3px 0;">{e(s["meaning"])} ({link(s.get("place"), NOT_STATED)})</td></tr>' for s in a.get("symbols") or [])
            if rows:
                parts.append(f'<table cellspacing="0">{rows}</table>')
            if a.get("purpose"):
                parts.append(f"<p><b>What it is for:</b> {e(a['purpose'])}</p>")
        else:
            self._show_picture(True)
            parts.append(f"<p>{e(a['shows'])}</p>")
            rows = "".join(f'<tr><td style="padding: 3px 10px 3px 0;"><b>{e(p["name"])}</b></td><td style="padding: 3px 0;">{e(p["meaning"])}</td></tr>'
                           for p in a.get("parts") or [])
            if rows:
                parts.append(f'<table cellspacing="0">{rows}</table>')
            if a.get("finding"):
                parts.append(f"<p><b>What the authors conclude:</b> {e(a['finding'])} ({link(a.get('place'), 'not found in the text')})</p>")
            if a.get("caution"):
                parts.append(f"<p><b>Take care:</b> {e(a['caution'])}</p>")
        self.body.setText("".join(parts))

    # ------------------------------------------------------------------ what can be done with it
    def _place(self, link: str) -> Optional[dict]:
        number = link[len("place:"):] if link.startswith("place:") else ""
        return self._places[int(number)] if number.isdecimal() and int(number) < len(self._places) else None

    def _follow(self, link: str) -> None:
        if place := self._place(link):
            self.place_clicked.emit(place)

    def _describe(self, link: str) -> None:
        place = self._place(link)
        self.body.setToolTip(f"<p>{html.escape(place.get('sentence') or place.get('passage', '')[:300])}</p>" if place else "")

    def _copy_latex(self) -> None:
        QGuiApplication.clipboard().setText(self.answer["latex"])

    def picture(self) -> Optional[bytes]:
        return self._picture
