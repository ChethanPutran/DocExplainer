"""How every place and larger window is laid out: a band with its name and its main actions, below it the page (docs/design/d25-new-look.md, section 6)."""
from __future__ import annotations

from typing import Iterable, Optional

from PySide6.QtCore import QSize, Qt
from PySide6.QtWidgets import QDialog, QFrame, QHBoxLayout, QLabel, QLayout, QPushButton, QSizePolicy, QToolButton, QVBoxLayout, QWidget

from ...styles.icons import ON_ACCENT, icon


def tool(name: str, tip: str, slot) -> QToolButton:
    """A small button with a picture only; its tip is also its name for screen readers."""
    button = QToolButton()
    button.setIcon(icon(name))
    button.setIconSize(QSize(18, 18))
    button.setToolTip(tip)
    button.setAccessibleName(tip)
    button.clicked.connect(lambda: slot())
    return button


def line(*parts, spacing: int = 8) -> QHBoxLayout:
    """Next to each other; None = the free room."""
    row = QHBoxLayout()
    row.setSpacing(spacing)
    for part in parts:
        row.addStretch() if part is None else row.addLayout(part) if isinstance(part, QLayout) else row.addWidget(part)
    return row


def heading(text: str = "", name: str = "sectionTitle") -> QLabel:
    """``name``: pageTitle | bigTitle | sectionTitle | fieldTitle, from large to small; the sizes are in the style sheet."""
    label = QLabel(text)
    label.setObjectName(name)
    label.setTextFormat(Qt.TextFormat.PlainText)
    label.setWordWrap(True)
    return label


def rule() -> QFrame:
    """A thin line between two parts."""
    out = QFrame()
    out.setObjectName("rule")
    out.setFixedHeight(1)
    return out


def page(window: QDialog, title: str, body: Iterable, actions: Iterable[QWidget] = (), refresh=None, tabs: Optional[QWidget] = None) -> QLabel:
    """Lay ``window`` out and return the label of its title. ``body``: widgets and layouts, one (widget, stretch) for what takes the room.
    ``tabs``: a tab widget that is the page itself; its tabs stand in the band."""
    window.setProperty("page", True)
    name = heading(title, "pageTitle")
    name.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
    tools = ([tool("reload", "Refresh", refresh)] if refresh else []) + [tool("close", "Close", window.close)]
    band = line(name, *actions, *tools)
    band.setContentsMargins(28, 14, 16, 10)
    root = QVBoxLayout(window)
    root.setContentsMargins(0, 0, 0, 0)
    root.setSpacing(0)
    root.addLayout(band)
    if tabs is not None:
        tabs.setObjectName("pageTabs")
        root.addWidget(tabs, 1)
        return name
    ground = QFrame()
    ground.setObjectName("pageBody")
    box = QVBoxLayout(ground)
    box.setContentsMargins(28, 20, 28, 20)
    box.setSpacing(14)
    fill(box, body)
    root.addWidget(ground, 1)
    return name


def fill(box: QVBoxLayout, parts: Iterable) -> None:
    for part in parts:
        part, stretch = part if isinstance(part, tuple) else (part, 0)
        box.addLayout(part, stretch) if isinstance(part, QLayout) else box.addWidget(part, stretch)


class Note(QLabel):
    """One line that says what just happened. It takes no room while there is nothing to say."""

    def __init__(self, text: str = ""):
        super().__init__()
        self.setWordWrap(True)
        self.setText(text)

    def setText(self, text: str) -> None:
        super().setText(text)
        self.setVisible(bool(text))


class ActionBar(QFrame):
    """Under a list: what is selected in it, and what can be done with it."""

    def __init__(self, *buttons: QWidget, empty: str = ""):
        super().__init__()
        self.setObjectName("actionBar")
        self.empty = empty
        self.name = heading("", "fieldTitle")
        row = QHBoxLayout(self)
        row.setContentsMargins(16, 12, 16, 12)
        row.setSpacing(8)
        row.addWidget(self.name, 1)
        for button in buttons:
            row.addWidget(button)
        self.show_name("")

    def show_name(self, text: str) -> None:
        self.name.setText(text or self.empty)


def button(text: str, sign: str = "", tip: str = "", main: bool = False, quiet: bool = False) -> QPushButton:
    """``main``: the next step, filled. ``quiet``: seldom wanted, without a border. Enter presses none of them by itself."""
    out = QPushButton(text)
    out.setProperty("flat", not main)
    out.setProperty("quiet", quiet)
    out.setAutoDefault(False)
    out.setToolTip(tip)
    if sign:
        out.setIcon(icon(sign, ON_ACCENT if main else ""))
    return out
