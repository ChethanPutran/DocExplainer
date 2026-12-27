"""The Explanation tab as a conversation.

Messages stream in as the tutor writes them, with a status line ("Understanding your request", "Writing the
reply", ...). The reader can type (or speak) a question at the bottom, pick up an earlier session of the document,
keep notes and have the conversation summarised. With the speaker on, the reply is read aloud and its words
appear as they are spoken; with it off they appear as they are written. Every message shows its time and can be copied.

This is a view: it holds no service logic. The window manager feeds it (set_sessions, begin_reply, append_delta,
finish_reply, ...) and listens to its signals.
"""
from __future__ import annotations

import html
import re
import time
from datetime import datetime
from typing import Callable, Dict, List, Optional, Sequence

from PySide6.QtCore import QEvent, Qt, QTimer, Signal
from PySide6.QtGui import QGuiApplication, QKeyEvent, QPixmap
from PySide6.QtWidgets import (QCheckBox, QComboBox, QFrame, QGridLayout, QHBoxLayout, QInputDialog, QLabel, QMessageBox, QPlainTextEdit,
                               QPushButton, QScrollArea, QSizePolicy, QStackedWidget, QToolButton, QVBoxLayout, QWidget)

from .math_render import mark_links, rich_text
from .visual import render, split_visual
from ..common.language_box import LanguageBox
from ...styles.icons import ALERT, icon
from ...utils import clock
from ...utils.layouts import clear_layout
from ..common.buttons import plain

_SENTENCE_END = re.compile(r"(?<=[.!?।۔؟])\s+|(?<=[。！？])\s*|\n{1,}")         # also of Hindi, Urdu and Arabic; Chinese has no spaces
LEVEL_NAMES = {"beginner": "Beginner", "intermediate": "Intermediate", "advanced": "Advanced", "expert": "Expert"}
LEVELS = (("auto", "My level", "Match what I know: the tutor judges from your quizzes, questions and feedback"),
          ("beginner", "Beginner", "New to this topic: everyday words, an analogy, and every term explained"),
          ("intermediate", "Intermediate", "I know the basics: clear and direct; new terms are explained"),
          ("advanced", "Advanced", "I study or work in this field: technical terms; reasoning instead of basics"),
          ("expert", "Expert", "I do research in this field: short and rigorous; subtleties and edge cases"))
BACKGROUND_CHARS = 500              # what the server accepts
SHORT_TITLE = 32                    # letters of a document's title in a link
DIAGRAM_WIDTH = 330                 # the sidebar is narrow
COPIED_MS = 1500                    # how long the copy button shows its tick
REVEAL_MS = 50                      # how often the text catches up with the voice
AUTOSEND_PAUSE_MS = 1500            # silence after the last spoken phrase before an auto-send


def source_name(citation: dict) -> str:
    """The words of the link: the page, and the document if there are several."""
    page = f"p.&nbsp;{citation['page']}" if citation.get("page") else ""
    title = " ".join(citation.get("title", "").split())
    if not title:
        return page or "source"
    if len(title) > SHORT_TITLE:
        title = title[:SHORT_TITLE].rsplit(" ", 1)[0].rstrip(" ,:;-") + "..."
    return ", ".join(x for x in (html.escape(title), page) if x)


def coverage_text(coverage: Sequence[dict]) -> str:
    """One line: "Searched 3 of 9 documents. 6 are not opened yet."."""
    def count(*states):
        return sum(c["state"] in states for c in coverage)
    done, all_ = count("used", "searched"), len(coverage)
    lines = [f"Searched {done} of {all_} documents." if done < all_ else "Searched 1 document." if all_ == 1 else f"Searched all {all_} documents."]
    partly = sum(c["state"] in ("used", "searched") and c["searched_pages"] < c["pages"] for c in coverage)
    for n, one, more in ((partly, "is only partly processed", "are only partly processed"), (count("not_opened"), "is not opened yet", "are not opened yet"),
                         (count("not_ready"), "is not processed yet", "are not processed yet"), (count("not_read"), "you have not begun", "you have not begun")):
        if n:
            lines.append(f"{n} {one if n == 1 else more}.")
    return " ".join(lines)


def split_sentences(text: str):
    """(complete sentences each with its trailing whitespace, the unfinished rest)."""
    parts, last = [], 0
    for m in _SENTENCE_END.finditer(text):
        if text[:m.end()].count("$$") % 2 or text[:m.end()].count("```") % 2:   # never cut an equation or a block
            continue
        parts.append(text[last:m.end()])
        last = m.end()
    return parts, text[last:]


def spoken_so_far(sentence: str, fraction: float) -> str:
    """The words of ``sentence`` said after this part of its time. Never half a word or half an equation."""
    if fraction >= 1:
        return sentence
    if fraction <= 0:
        return ""
    end = re.compile(r"\s|$").search(sentence, int(fraction * len(sentence))).start()
    said = sentence[:end]
    for mark in ("$$", "$"):
        if sentence.count(mark) % 2 == 0 and said.count(mark) % 2:
            said = said[:said.rindex(mark)]
    if said.count("**") % 2:
        said = said.rstrip() + "**" if not said.endswith("**") else said[:-2]     # bold words are bold from the start
    return said


def time_label(when: datetime, now: Optional[datetime] = None) -> str:
    """"14:05" for today, with the day for earlier ones, and the year when it is another one."""
    now = now or clock.now()
    if when.date() == now.date():
        return f"{when:%H:%M}"
    return f"{when.day} {when:%b}, {when:%H:%M}" if when.year == now.year else f"{when.day} {when:%b %Y}, {when:%H:%M}"


def _label(text: str = "", style: str = "", markdown: bool = False, muted: bool = False) -> QLabel:
    """Colours come from the theme (``styles/style_sheet.py``), so that text and background always go together."""
    label = QLabel(text)
    label.setProperty("muted", muted)
    label.setWordWrap(True)
    label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
    if markdown:
        label.setTextFormat(Qt.TextFormat.MarkdownText)
    if style:
        label.setStyleSheet(style)
    return label


class FollowUp(QPushButton):
    """A suggested question. A plain button cannot break a long one into lines."""

    def __init__(self, question: str):
        super().__init__()
        self._question = question
        self.setObjectName("followUp")
        self.setAccessibleName(question)
        words = QLabel(question)
        words.setWordWrap(True)
        words.setTextFormat(Qt.TextFormat.PlainText)
        words.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        box = QVBoxLayout(self)
        box.setContentsMargins(9, 6, 9, 6)
        box.addWidget(words)
        policy = QSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Minimum)
        policy.setHeightForWidth(True)
        self.setSizePolicy(policy)

    def text(self) -> str:
        return self._question

    def sizeHint(self):
        return self.layout().sizeHint()

    def minimumSizeHint(self):
        return self.layout().minimumSize()


FOUND_MS = 6000                             # how long a message found by a search stays marked


class MessageBubble(QFrame):
    """One message. The assistant's grows while it streams and gets follow-up questions underneath when it is done."""
    follow_up_clicked = Signal(str)
    save_requested = Signal(str)
    citation_clicked = Signal(dict)
    coverage_clicked = Signal(list)

    def __init__(self, role: str, text: str = "", created_at: Optional[float] = None):
        super().__init__()
        self.role, self._text, self._citations = role, "", []
        user = role == "user"
        self.setProperty("speaker", "user" if user else "tutor")
        self._box = QVBoxLayout(self)
        self._box.setContentsMargins(10, 6, 10, 6)
        self.who = who = _label("You" if user else "Tutor", "font-size: 8pt; font-weight: bold;", muted=True)
        self.body = _label("", markdown=not user)
        self.body.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse | Qt.TextInteractionFlag.LinksAccessibleByMouse)
        self.body.linkActivated.connect(self._follow)
        self.body.linkHovered.connect(self._describe)
        who.setWordWrap(False)
        self._created = created_at or clock.now().timestamp()
        self.time = _label("", "font-size: 8pt;", muted=True)
        self.time.setWordWrap(False)
        self.show_time()
        self.copy_button = QToolButton()
        self.copy_button.setObjectName("copyMessage")
        self.copy_button.setAccessibleName("Copy this message")
        self.copy_button.clicked.connect(self._copy)
        self._copied = QTimer(self)
        self._copied.setSingleShot(True)
        self._copied.timeout.connect(self._show_copy)
        self._show_copy()
        head = QHBoxLayout()
        head.addWidget(who)
        head.addStretch()
        head.addWidget(self.time)
        head.addWidget(self.copy_button)
        self._box.addLayout(head)
        self._box.addWidget(self.body)
        self.diagram = QLabel()
        self.diagram.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.diagram.hide()
        self._diagram_source = None
        self._box.addWidget(self.diagram)
        self.rating = QVBoxLayout()                         # the feedback, for the newest answer only
        self._box.addLayout(self.rating)
        self.extras = QVBoxLayout()
        self._box.addLayout(self.extras)
        self._box.addStretch(1)                             # spare height goes below, not into the buttons
        policy = QSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)     # as high as its words, no higher
        policy.setHeightForWidth(True)
        self.setSizePolicy(policy)
        self.set_text(text)

    def changeEvent(self, e: QEvent) -> None:
        super().changeEvent(e)
        if e.type() == QEvent.Type.PaletteChange and hasattr(self, "extras") and ("$" in self._text or self._citations):
            self.set_text(self._text, self._citations)      # equations are pictures in the colour of the text

    @property
    def text(self) -> str:
        return self._text

    def show_level(self, level: str) -> None:
        """The level this answer was written for."""
        self.who.setText(f"Tutor, {LEVEL_NAMES[level].lower()} level" if level in LEVEL_NAMES else "Tutor")

    def _show_copy(self) -> None:
        self.copy_button.setIcon(icon("copy"))
        self.copy_button.setToolTip("Copy this message")

    def show_time(self) -> None:
        when = clock.at(self._created)
        self.time.setText(time_label(when))
        self.time.setToolTip(f"{when.day} {when:%B %Y, %H:%M:%S} {when:%Z}")

    def _copy(self) -> None:
        """The words as they were written (equations as LaTeX), without the data of a diagram."""
        QGuiApplication.clipboard().setText(split_visual(self._text)[0].strip())
        self.copy_button.setIcon(icon("check"))
        self.copy_button.setToolTip("Copied")
        self._copied.start(COPIED_MS)

    def _cited(self, link: str) -> Optional[dict]:
        number = link[len("cite:"):] if link.startswith("cite:") else ""
        return self._citations[int(number)] if number.isdecimal() and int(number) < len(self._citations) else None

    def _follow(self, link: str) -> None:
        citation = self._cited(link)
        if citation is not None:
            self.citation_clicked.emit(citation)

    def _describe(self, link: str) -> None:
        """What is behind the link the mouse is on."""
        citation = self._cited(link)
        words = [citation.get("section", ""), citation.get("sentence") or citation.get("passage", "")[:300]] if citation else []
        self.body.setToolTip("".join(f"<p>{html.escape(w)}</p>" for w in words if w))

    def set_text(self, text: str, citations: Sequence[dict] = ()) -> None:
        """``citations``: the passages the answer rests on, each with the position (``at``) its link goes to."""
        self._text, self._citations = text, list(citations) if text else []
        self.copy_button.setEnabled(bool(text.strip()))
        shown = text if text else ("" if self.role == "user" else "…")
        if self.role != "user":
            if self._citations:
                shown = mark_links(shown, [c["at"] for c in self._citations])
            shown, source, complete = split_visual(shown)
            self._show_diagram(source, complete)
            font = self.body.font()
            size = font.pointSizeF() if font.pointSizeF() > 0 else 10.0
            colour = self.body.palette().windowText().color().name()
            links = [f'&nbsp;<a href="cite:{i}" style="color: {colour}; font-size: {size * 0.85:.1f}pt;">'
                     f'{source_name(c)}</a>' for i, c in enumerate(self._citations)]
            typeset = rich_text(shown, size, colour, links)
            self.body.setTextFormat(Qt.TextFormat.RichText if typeset else Qt.TextFormat.MarkdownText)
            shown = typeset or shown
        self.body.setText(shown)

    def _show_diagram(self, source: Optional[str], complete: bool) -> None:
        if source is None:
            self.diagram.hide()
        elif not complete:                                  # still being written: no raw JSON on screen
            self.diagram.setText("Drawing the diagram...")
            self.diagram.show()
        elif source != self._diagram_source:
            png, picture = render(source), QPixmap()
            if png and picture.loadFromData(png):
                if picture.width() > DIAGRAM_WIDTH:
                    picture = picture.scaledToWidth(DIAGRAM_WIDTH, Qt.TransformationMode.SmoothTransformation)
                self.diagram.setPixmap(picture)
            else:
                self.diagram.setText("The diagram for this answer could not be drawn.")
            self._diagram_source = source
            self.diagram.show()

    def finish(self, follow_ups: List[str], known: List[str], learning: List[str], saveable: bool = True,
               coverage: Sequence[dict] = ()) -> None:
        """Everything that comes after the text: what the reader knows/learns, follow-up questions, save-to-notes."""
        self._clear_extras()
        if coverage:
            seen = _label("", "font-size: 8pt;", muted=True)
            seen.setObjectName("coverage")
            seen.setTextFormat(Qt.TextFormat.RichText)
            seen.setText(f'<a href="coverage" style="color: {seen.palette().windowText().color().name()};">{coverage_text(coverage)}</a>')
            seen.setToolTip("Show the documents")
            seen.linkActivated.connect(lambda _: self.coverage_clicked.emit(list(coverage)))
            self.extras.addWidget(seen)
        notes = []
        if known:
            notes.append(f"Known: {', '.join(known)}")
        if learning:
            notes.append(f"Learning: {', '.join(learning)}")
        if notes:
            self.extras.addWidget(_label("   ".join(notes), "font-size: 8pt;", muted=True))
        for q in follow_ups:
            b = FollowUp(q)
            b.clicked.connect(lambda _=False, question=q: self.follow_up_clicked.emit(question))
            self.extras.addWidget(b)
        if saveable and self._text.strip():
            save = QToolButton()
            save.setText("Save to notes")
            save.setIcon(icon("note"))
            save.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
            save.setObjectName("saveReply")
            save.clicked.connect(lambda: self.save_requested.emit(self._text))
            self.extras.addWidget(save, alignment=Qt.AlignmentFlag.AlignLeft)

    def _clear_extras(self) -> None:
        clear_layout(self.extras)

    def follow_up_buttons(self) -> List[QPushButton]:
        return self.findChildren(FollowUp)


class _InputBox(QPlainTextEdit):
    """Enter sends, Shift+Enter makes a new line."""
    submitted = Signal()

    def keyPressEvent(self, e: QKeyEvent) -> None:
        if e.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter) and not (e.modifiers() & Qt.KeyboardModifier.ShiftModifier):
            self.submitted.emit()
            return
        super().keyPressEvent(e)


class ChatPanel(QWidget):
    send_requested = Signal(str)
    stop_requested = Signal()
    new_session_requested = Signal()
    session_selected = Signal(str)
    rename_session_requested = Signal(str, str)
    delete_session_requested = Signal(str)
    note_add_requested = Signal(str)
    note_edit_requested = Signal(str, str)
    note_delete_requested = Signal(str)
    summarize_requested = Signal()
    mic_toggled = Signal(bool)
    speaker_toggled = Signal(bool)
    level_chosen = Signal(str)                 # auto | beginner | intermediate | advanced | expert
    background_changed = Signal(str)
    language_chosen = Signal(str)              # "document" or the name of a language
    citation_clicked = Signal(dict)            # the passage a statement of an answer rests on
    coverage_clicked = Signal(list)            # the documents an answer could rest on

    def __init__(self, parent=None, speaker=None, several: bool = False):
        """``several``: the conversation is about several documents, so what belongs to one is not offered."""
        super().__init__(parent)
        self._several = several
        self.speaker = speaker                     # SentenceSpeaker-like: enqueue/stop/speaking + sentence_started/idle signals
        self.session_id = ""
        self._sessions: List[dict] = []
        self._busy = False
        self._reply: Optional[MessageBubble] = None
        self._rating: Optional[QWidget] = None     # see show_rating
        self._buffer = ""                          # received, not yet turned into sentences
        self._awaiting: List[List[str]] = []       # [sentence given to the voice, silent text after it], not yet begun
        self._shown = ""                           # with the voice: the text it has passed
        self._now: Optional[tuple] = None          # (sentence, silent text after it, seconds, when it is first heard)
        self._reveal_timer = QTimer(self)
        self._reveal_timer.setInterval(REVEAL_MS)
        self._reveal_timer.timeout.connect(self._reveal)
        self._full = ""
        self._done_payload: Optional[dict] = None
        self._speaking_reply = False
        self._background = ""
        self.voice_for: Callable[[str], tuple] = lambda language: ("", "")      # (voice, why there is none) for a language
        self._unspoken = ""                        # why the answer is not read aloud
        self._image: Optional[bytes] = None        # a picture cut out of the document, asked about
        self._autosend_timer = QTimer(self)
        self._autosend_timer.setSingleShot(True)
        self._autosend_timer.timeout.connect(self._send)
        self._build()
        if speaker is not None:
            speaker.sentence_started.connect(self._on_sentence_started)
            speaker.idle.connect(self._on_speaker_idle)
            if hasattr(speaker, "unavailable"):
                speaker.unavailable.connect(self._on_speaker_unavailable)

    # ------------------------------------------------------------------ layout
    def context_mode(self) -> str:
        """``earlier`` or ``selection``: see the combo box."""
        return self.context_combo.currentData()

    def level(self) -> Optional[str]:
        """The level the reader chose; None = match what they know."""
        chosen = self.level_combo.currentData()
        return None if chosen == "auto" else chosen

    def set_level(self, level: str) -> None:
        """Show the level of the document on screen (not a choice of the reader: no signal)."""
        self.level_combo.setCurrentIndex(max(0, self.level_combo.findData(level)))

    def choose_level(self, level: str) -> None:
        self.set_level(level)
        self.level_chosen.emit(self.level_combo.currentData())

    def language(self) -> str:
        """Of the answers; "" = that of the document."""
        return self.language_box.language()

    def set_language(self, setting: str) -> None:
        self.language_box.set_language(setting)

    def background(self) -> str:
        return self._background

    def set_background(self, text: str) -> None:
        self._background = " ".join(text.split())[:BACKGROUND_CHARS]
        self.background_button.setToolTip(f"The tutor knows about you: {self._background}" if self._background else
                                          "Tell the tutor about yourself, so that its examples and explanations fit you")

    def _edit_background(self) -> None:
        text, ok = QInputDialog.getMultiLineText(
            self, "My background", "What should the tutor know about you? For example: \u201cPhysics student, comfortable with linear "
            "algebra, new to machine learning.\u201d\nIt is sent to the language model with every question.", self._background)
        if ok:
            self.set_background(text)
            self.background_changed.emit(self._background)

    def visualize_enabled(self) -> bool:
        return self.visualize_check.isChecked()

    def _build(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(4, 4, 4, 4)
        bar = QHBoxLayout()
        self.session_combo = QComboBox()
        self.session_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.session_combo.setMinimumContentsLength(12)
        self.session_combo.setToolTip("Conversations about this document")
        self.new_button = QToolButton(); self.new_button.setIcon(icon("add")); self.new_button.setToolTip("Start a new session")
        self.rename_button = QToolButton(); self.rename_button.setIcon(icon("edit")); self.rename_button.setToolTip("Rename this session")
        self.delete_button = QToolButton(); self.delete_button.setIcon(icon("delete")); self.delete_button.setToolTip("Delete this session")
        self.notes_button = QToolButton(); self.notes_button.setText("Notes"); self.notes_button.setIcon(icon("note")); self.notes_button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon); self.notes_button.setCheckable(True)
        self.notes_button.setToolTip("Notes and summaries of this session")
        bar.addWidget(self.session_combo, 1)
        for b in (self.new_button, self.rename_button, self.delete_button, self.notes_button):
            bar.addWidget(b)
        root.addLayout(bar)

        self.level_combo = QComboBox()
        self.level_combo.setAccessibleName("Level of explanation")
        self.level_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.level_combo.setMinimumContentsLength(7)
        for value, name, meaning in LEVELS:
            self.level_combo.addItem(name, value)
            self.level_combo.setItemData(self.level_combo.count() - 1, meaning, Qt.ItemDataRole.ToolTipRole)
        self.level_combo.setToolTip("Who the answers are written for. Kept for each document")
        self.level_combo.activated.connect(lambda _: self.level_chosen.emit(self.level_combo.currentData()))
        self.background_button = QToolButton()
        self.background_button.setText("My background")
        self.background_button.clicked.connect(self._edit_background)
        self.set_background("")

        self.context_combo = QComboBox()
        self.context_combo.addItem("Read so far", "earlier")
        self.context_combo.addItem("My selection", "selection")
        self.context_combo.setToolTip("What the tutor gets besides your question. Only your selection uses fewer tokens")
        self.context_combo.setAccessibleName("What the tutor gets besides your question")
        self.context_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.context_combo.setMinimumContentsLength(7)
        self.visualize_check = QToolButton()
        self.visualize_check.setCheckable(True)
        self.visualize_check.setAccessibleName("Visualize answers")
        self.visualize_check.setIcon(icon("chart"))
        self.visualize_check.setToolTip("Ask for a diagram or chart with each answer (uses a few more tokens)")
        self.language_box = LanguageBox()
        self.language_box.chosen.connect(self.language_chosen.emit)

        self.pages = QStackedWidget()
        root.addWidget(self.pages, 1)
        self.pages.addWidget(self._conversation_page())
        self.pages.addWidget(self._notes_page())

        self.status_label = _label("", "font-style: italic; font-size: 9pt;", muted=True)
        root.addWidget(self.status_label)

        self.picture_box = QFrame()
        self.picture_box.setFrameShape(QFrame.Shape.StyledPanel)
        chip = QHBoxLayout(self.picture_box)
        chip.setContentsMargins(4, 4, 4, 4)
        self.picture_label = QLabel()
        self.picture_note = _label("", "font-size: 9pt;")
        remove = QToolButton(); remove.setIcon(icon("close")); remove.setToolTip("Remove the picture")
        remove.clicked.connect(self.remove_image)
        chip.addWidget(self.picture_label)
        chip.addWidget(self.picture_note, 1)
        chip.addWidget(remove, alignment=Qt.AlignmentFlag.AlignTop)
        self.picture_box.hide()
        root.addWidget(self.picture_box)

        self.input = _InputBox()
        self.input.setPlaceholderText("Ask anything about this document...  (Enter to send, Shift+Enter for a new line)")
        self.input.setFixedHeight(64)
        self.mic_button = QToolButton(); self.mic_button.setIcon(icon("mic")); self.mic_button.setCheckable(True)
        self.mic_button.setToolTip("Speak your question: the words appear here so you can edit them, then send")
        self.speaker_button = QToolButton(); self.speaker_button.setIcon(icon("speaker")); self.speaker_button.setCheckable(True)
        self.speaker_button.setToolTip("Read the answer aloud (the text appears as it is spoken)")
        self.send_button = QPushButton("Send")
        self.autosend = QCheckBox("Auto-send when I pause speaking")
        self.autosend.setToolTip("After you stop talking for a moment, the question is sent without clicking Send")
        self.more_button = QToolButton(); self.more_button.setIcon(icon("more")); self.more_button.setCheckable(True)
        self.more_button.setToolTip("Language of the answers, your background, and sending what you speak")
        self.more_button.setAccessibleName("More choices for the answers")
        self.more = QWidget()                                   # seldom changed: out of the way until asked for
        extra = QGridLayout(self.more)
        extra.setContentsMargins(6, 0, 2, 4)
        extra.addWidget(QLabel("Answer in"), 0, 0)
        extra.addWidget(self.language_box, 0, 1)
        extra.addWidget(self.background_button, 0, 2)
        extra.addWidget(self.autosend, 1, 0, 1, 3)
        extra.setColumnStretch(1, 1)
        self.more.hide()
        self.more_button.toggled.connect(self.more.setVisible)

        composer = QFrame()
        composer.setObjectName("composer")
        inside = QVBoxLayout(composer)
        inside.setContentsMargins(6, 6, 6, 4)
        inside.setSpacing(2)
        row, line = QHBoxLayout(), QHBoxLayout()
        row.addWidget(self.input, 1)
        row.addWidget(self.send_button, alignment=Qt.AlignmentFlag.AlignBottom)
        line.setSpacing(0)
        line.addWidget(self.level_combo, 1)
        line.addWidget(self.context_combo, 1)
        for button in (self.visualize_check, self.mic_button, self.speaker_button, self.more_button):
            line.addWidget(button)
        inside.addLayout(row)
        inside.addLayout(line)
        inside.addWidget(self.more)
        root.addWidget(composer)

        self.session_combo.activated.connect(lambda i: self._select(i))
        self.new_button.clicked.connect(self.new_session_requested.emit)
        self.rename_button.clicked.connect(self._rename)
        self.delete_button.clicked.connect(self._delete)
        self.notes_button.toggled.connect(lambda on: self.pages.setCurrentIndex(1 if on else 0))
        self.send_button.clicked.connect(self._on_send_clicked)
        self.input.submitted.connect(self._on_send_clicked)
        self.mic_button.toggled.connect(self.mic_toggled.emit)
        self.speaker_button.toggled.connect(self._on_speaker_toggled)
        self._refresh_enabled()
        if self._several:
            self.context_combo.hide()
            self.session_combo.setToolTip("Conversations about these documents")
            self.level_combo.setToolTip("Who the answers are written for")
            self.input.setPlaceholderText("Ask these documents...  (Enter to send, Shift+Enter for a new line)")
            self.note_input.setPlaceholderText("Write a note for this conversation...")

    def _invitation(self) -> QLabel:
        return _label("Ask how these documents differ, what they say about something, or which one to read first. Each answer names its sources."
                      if self._several else "Ask a question below, or select text in the document and right-click.", "padding: 16px;", muted=True)

    def _conversation_page(self) -> QWidget:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        holder = QWidget()
        self.thread = QVBoxLayout(holder)
        self.thread.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.empty_label = self._invitation()
        self.thread.addWidget(self.empty_label)
        scroll.setWidget(holder)
        self.scroll = scroll
        return scroll

    def _notes_page(self) -> QWidget:
        page = QWidget()
        box = QVBoxLayout(page)
        top = QHBoxLayout()
        self.summarize_button = QPushButton(icon("summary"), "Summarize this session")
        top.addWidget(self.summarize_button)
        box.addLayout(top)
        self.note_input = QPlainTextEdit()
        self.note_input.setPlaceholderText("Write a note about this document...")
        self.note_input.setFixedHeight(60)
        self.add_note_button = QPushButton("Add note")
        plain(self.add_note_button)
        box.addWidget(self.note_input)
        box.addWidget(self.add_note_button)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        holder = QWidget()
        self.notes_scroll = scroll
        self.notes_layout = QVBoxLayout(holder)
        self.notes_layout.setAlignment(Qt.AlignmentFlag.AlignTop)
        scroll.setWidget(holder)
        box.addWidget(scroll, 1)
        self.summarize_button.clicked.connect(self.summarize_requested.emit)
        self.add_note_button.clicked.connect(self._add_note)
        return page

    # ------------------------------------------------------------------ a picture to ask about
    def attach_image(self, png: bytes, page: int) -> None:
        """Goes with every question typed from now on, until it is removed or replaced."""
        picture = QPixmap()
        if not picture.loadFromData(png):
            return
        self._image = png
        self.picture_label.setPixmap(picture.scaled(150, 80, Qt.AspectRatioMode.KeepAspectRatio,
                                                    Qt.TransformationMode.SmoothTransformation))
        self.picture_note.setText(f"Asking about this picture (page {page})")
        self.picture_box.show()
        self.input.setFocus()

    def prepare(self, words: str) -> None:
        """Put words into the question box, after what is there. The reader completes and sends them."""
        before = self.input.toPlainText().rstrip()
        self.input.setPlainText(f"{before}\n{words}" if before else words)
        self.input.moveCursor(self.input.textCursor().MoveOperation.End)
        self.input.setFocus()

    def remove_image(self) -> None:
        self._image = None
        self.picture_box.hide()

    def image(self) -> Optional[bytes]:
        return self._image

    # ------------------------------------------------------------------ sessions
    def set_sessions(self, sessions: List[dict], current_id: str) -> None:
        self._sessions = sessions
        self.session_id = current_id
        self.session_combo.blockSignals(True)
        self.session_combo.clear()
        for s in sessions:
            self.session_combo.addItem(f"{s['title']}  ({s.get('messages', 0) // 2})", s["id"])
        index = next((i for i, s in enumerate(sessions) if s["id"] == current_id), -1)
        self.session_combo.setCurrentIndex(index)
        self.session_combo.blockSignals(False)
        self._refresh_enabled()

    def _select(self, index: int) -> None:
        sid = self.session_combo.itemData(index)
        if sid and sid != self.session_id:
            self.session_selected.emit(sid)

    def _rename(self) -> None:
        if not self.session_id:
            return
        current = next((s["title"] for s in self._sessions if s["id"] == self.session_id), "")
        title, ok = QInputDialog.getText(self, "Rename session", "Name:", text=current)
        if ok and title.strip():
            self.rename_session_requested.emit(self.session_id, title.strip())

    def _delete(self) -> None:
        if not self.session_id:
            return
        if QMessageBox.question(self, "Delete session", "Delete this conversation and its notes?") == QMessageBox.StandardButton.Yes:
            self.delete_session_requested.emit(self.session_id)

    # ------------------------------------------------------------------ the conversation
    def show_history(self, messages: List[dict], notes: List[dict]) -> None:
        """Replace what is on screen with a stored session."""
        self._abort_reply()
        self._clear_thread()
        for m in messages:
            bubble = self._add_bubble(m["role"], m["text"], m.get("created_at"))
            bubble.item_id = str(m.get("id", ""))
            if m["role"] == "assistant":
                meta = m.get("meta") or {}
                bubble.set_text(m["text"], meta.get("citations") or [])
                bubble.show_level(meta.get("level", ""))
                bubble.finish(meta.get("follow_ups", []), [], [], coverage=meta.get("coverage") or [])
        self.set_notes(notes)
        self._scroll_down()

    def show_item(self, item_id: str) -> None:
        """Go to a message or note of the conversation on screen, and mark it for a while."""
        notes = self.note_cards()
        for widget in (*self.messages(), *notes):
            if getattr(widget, "item_id", None) == item_id:
                self.notes_button.setChecked(widget in notes)
                scroll = self.notes_scroll if widget in notes else self.scroll
                self._mark_found(widget, True)
                bar, count = scroll.verticalScrollBar(), len(self.messages())

                def go():
                    if len(self.messages()) == count:                       # (the reader goes on: follow the new message instead)
                        bar.setValue(widget.y())
                following = bar.rangeChanged.connect(go)                    # the messages above it get their height one after the other
                QTimer.singleShot(50, widget, go)                           # after the scrolling down of ``show_history``

                def leave():
                    bar.rangeChanged.disconnect(following)
                    self._mark_found(widget, False)
                QTimer.singleShot(FOUND_MS, widget, leave)
                return

    @staticmethod
    def _mark_found(widget: QWidget, on: bool) -> None:
        widget.setProperty("found", on)
        widget.style().unpolish(widget)
        widget.style().polish(widget)

    def clear(self) -> None:
        self._abort_reply()
        self.remove_image()                       # it belongs to the document that was open
        self._clear_thread()
        self.set_notes([])
        self.set_sessions([], "")
        self.set_status("")

    def show_rating(self, bar: QWidget) -> None:
        """Put ``bar`` directly under the text of the newest answer. There is one bar: it moves from answer to answer."""
        self._rating = bar
        answers = [m for m in self.messages() if m.role != "user"]
        (answers[-1].rating if answers else self.thread).addWidget(bar)
        self._scroll_down()

    def _clear_thread(self) -> None:
        if self._rating is not None:
            self._rating.setParent(self)              # or it would be deleted with its answer
            self._rating.hide()
        clear_layout(self.thread)
        self.empty_label = self._invitation()
        self.thread.addWidget(self.empty_label)
        self._reply = None

    def _add_bubble(self, role: str, text: str, created_at: Optional[float] = None) -> MessageBubble:
        if self.empty_label is not None and self.empty_label.parent() is not None:
            self.thread.removeWidget(self.empty_label)
            self.empty_label.deleteLater()
            self.empty_label = None
        bubble = MessageBubble(role, text, created_at)
        bubble.follow_up_clicked.connect(self._send_text)
        bubble.save_requested.connect(self.note_add_requested.emit)
        bubble.citation_clicked.connect(self.citation_clicked.emit)
        bubble.coverage_clicked.connect(self.coverage_clicked.emit)
        self.thread.addWidget(bubble)
        self._scroll_down()
        return bubble

    def add_card(self, card: QWidget) -> None:
        """Something that stands between the messages and is no part of the conversation."""
        if self.empty_label is not None and self.empty_label.parent() is not None:
            self.thread.removeWidget(self.empty_label)
            self.empty_label.deleteLater()
            self.empty_label = None
        self.thread.addWidget(card)
        self._scroll_down()

    def messages(self) -> List[MessageBubble]:
        return [self.thread.itemAt(i).widget() for i in range(self.thread.count())
                if isinstance(self.thread.itemAt(i).widget(), MessageBubble)]

    def show_times(self) -> None:
        """Again, after the time zone was changed."""
        for message in self.messages():
            message.show_time()

    def _scroll_down(self) -> None:
        QTimer.singleShot(0, lambda: self.scroll.verticalScrollBar().setValue(self.scroll.verticalScrollBar().maximum()))

    def add_user_message(self, text: str) -> None:
        self._add_bubble("user", text)

    # ------------------------------------------------------------------ a reply, as it is written
    @property
    def speaking_enabled(self) -> bool:
        return self.speaker_button.isChecked() and self.speaker is not None

    def begin_reply(self) -> None:
        self._abort_reply()
        self._reply = self._add_bubble("assistant", "")
        self._full = ""
        self._done_payload = None
        self._unspoken = ""
        self._speaking_reply = self.speaking_enabled and self._choose_voice()
        self.set_busy(True)

    def _choose_voice(self) -> bool:
        """False: there is no voice for the language of the answer. It is never read with the voice of another one."""
        language = self.language()
        voice, self._unspoken = self.voice_for(language) if language else ("", "")
        if not self._unspoken and hasattr(self.speaker, "use"):
            self.speaker.use(voice, language in ("", "English"))
        return not self._unspoken

    def set_status(self, text: str) -> None:
        self.status_label.setText(text)

    def append_delta(self, text: str) -> None:
        if self._reply is None:
            return
        self._full += text
        if not self._speaking_reply:
            self._reply.set_text(self._full)
            self._scroll_down()
            return
        self._buffer += text
        sentences, self._buffer = split_sentences(self._buffer)
        for s in sentences:
            self._speak(s)

    def _speak(self, sentence: str) -> None:
        if sentence.strip() and not sentence.lstrip().startswith("```visual"):
            self._awaiting.append([sentence, ""])
            self.speaker.enqueue(sentence)
        elif self._awaiting:                         # nothing to read out: it appears after the sentence before it
            self._awaiting[-1][1] += sentence
        elif self._now is not None:
            said, silent, seconds, start = self._now
            self._now = (said, silent + sentence, seconds, start)
        else:
            self._shown += sentence
            self._reply.set_text(self._shown)

    def finish_reply(self, payload: dict) -> None:
        """The complete answer arrived. What remains to be spoken is spoken; then the follow-ups appear."""
        if self._reply is None or self._done_payload is not None:
            return
        self._done_payload = payload
        if self._speaking_reply:
            tail, self._buffer = self._buffer, ""
            if tail:
                self._speak(tail)
            if self._awaiting or self.speaker.speaking:
                self.set_status("Speaking...")
                return
        self._end_turn()

    @property
    def _only_speaking(self) -> bool:
        """The answer is complete; only the voice is still busy with it."""
        return self._reply is not None and self._done_payload is not None

    def interrupt_voice(self) -> None:
        """Another question is about to be asked: do not finish reading the last answer."""
        if self._only_speaking:
            self._end_turn()

    def _end_turn(self) -> None:
        """Ready for the next question. An answer that is complete is shown whole, with what follows it."""
        reply, payload = self._reply, self._done_payload
        self._abort_reply()
        if reply is not None and payload is not None:
            reply.set_text(payload.get("text") or self._full, payload.get("citations") or [])   # the stored, complete text replaces the progressive one
            exp = payload.get("explanation") or {}
            reply.show_level((exp.get("style") or {}).get("level", ""))
            reply.finish(exp.get("follow_up_questions", []), exp.get("known_concepts_used", []), exp.get("unknown_concepts_explained", []),
                         coverage=payload.get("coverage") or [])
            self._scroll_down()
        self.set_status(self._unspoken)
        self.set_busy(False)

    def stop_reply(self) -> None:
        """The reader pressed Stop: keep what is on screen, stop the voice, and be ready for the next question."""
        if self._reply is not None and not self._only_speaking:
            self._reply.set_text((self._full + "\n\n" if self._full else "") + "_(stopped)_")
        self._end_turn()

    def fail_reply(self, message: str) -> None:
        if self._reply is not None:
            self._reply.set_text((self._full + "\n\n" if self._full else "") + f"Error: {message}")
        self._end_turn()

    def _abort_reply(self) -> None:
        if self.speaker is not None and self._speaking_reply:
            self.speaker.stop()
        self._reply = None
        self._reveal_timer.stop()
        self._buffer, self._awaiting, self._shown, self._now = "", [], "", None
        self._done_payload, self._speaking_reply = None, False

    # ---- the text follows the voice
    def _on_sentence_started(self, sentence: str, seconds: float, delay: float) -> None:
        if not self._speaking_reply or not self._awaiting or self._awaiting[0][0].strip() != sentence.strip():
            return                                          # a late word from a reply that was stopped
        self._pass_sentence()
        said, silent = self._awaiting.pop(0)
        self._now = (said, silent, seconds, time.monotonic() + delay)
        self._reveal_timer.start()
        self._reveal()

    def _reveal(self) -> None:
        """Show the words the voice has reached."""
        if self._reply is None or self._now is None:
            self._reveal_timer.stop()
            return
        said, _, seconds, start = self._now
        passed = time.monotonic() - start
        if passed >= seconds:
            self._pass_sentence()
        text = self._shown + (spoken_so_far(said, passed / seconds) if self._now is not None else "")
        if text != self._reply.text:
            self._reply.set_text(text)
            self._scroll_down()

    def _pass_sentence(self) -> None:
        """The voice is through with its sentence: all of it is on screen from now on."""
        if self._now is not None:
            self._shown += self._now[0] + self._now[1]
            self._now = None

    def _on_speaker_idle(self) -> None:
        if self._speaking_reply and not self._awaiting:
            self._pass_sentence()
            self._reveal_timer.stop()
            if self._only_speaking:
                self._end_turn()
            elif self._reply is not None:
                self._reply.set_text(self._shown)

    def _on_speaker_unavailable(self, why: str) -> None:
        """No voice: show the rest at once, and say so."""
        self.speaker_button.blockSignals(True)
        self.speaker_button.setChecked(False)
        self.speaker_button.blockSignals(False)
        self.speaker_button.setToolTip(f"Speech is not available on this computer ({why})")
        self.speaker_button.setEnabled(False)
        self._go_silent()

    def _on_speaker_toggled(self, on: bool) -> None:
        self.speaker_toggled.emit(on)
        if not on:
            if self.speaker is not None:
                self.speaker.stop()
            self._go_silent()

    def _go_silent(self) -> None:
        """Speaker turned off (or broke) mid-reply: show what is waiting, and carry on without the voice."""
        if self._reply is None or not self._speaking_reply:
            return
        self._speaking_reply = False
        self._reveal_timer.stop()
        self._awaiting, self._buffer, self._now = [], "", None
        if self._only_speaking:
            self._end_turn()
        else:
            self._reply.set_text(self._full)

    # ------------------------------------------------------------------ input
    def set_busy(self, busy: bool) -> None:
        self._busy = busy
        self.send_button.setText("Stop" if busy else "Send")
        self._refresh_enabled()

    def _refresh_enabled(self) -> None:
        self.session_combo.setEnabled(not self._busy)
        self.new_button.setEnabled(not self._busy)
        self.delete_button.setEnabled(bool(self.session_id) and not self._busy)
        self.rename_button.setEnabled(bool(self.session_id) and not self._busy)
        self.speaker_button.setVisible(self.speaker is not None)

    def set_enabled_for_document(self, ready: bool) -> None:
        self.input.setEnabled(ready)
        self.send_button.setEnabled(ready)
        self.mic_button.setEnabled(ready)

    def _on_send_clicked(self) -> None:
        if self._busy:
            self.stop_requested.emit()
            return
        self._send()

    def _send(self) -> None:
        self._autosend_timer.stop()
        if self._busy and not self._only_speaking:
            return
        text = self.input.toPlainText().strip()
        if not text and self._image is not None and self.input.isEnabled():
            text = "What does this picture show?"
        if not text:
            return
        self.input.clear()
        self._send_text(text)

    def _send_text(self, text: str) -> None:
        self.interrupt_voice()
        if not self._busy:
            self.send_requested.emit(text)

    # ---- the microphone feeds the input box
    def add_transcription(self, text: str) -> None:
        """Words from the microphone are put in the input box (never sent behind the reader's back, unless auto-send is on)."""
        if self.speaker is not None and self.speaker.speaking:
            return                                      # the tutor's own voice must not become a question
        text = text.strip()
        if not text:
            return
        current = self.input.toPlainText().rstrip()
        self.input.setPlainText((current + " " + text).strip())
        self.input.moveCursor(self.input.textCursor().MoveOperation.End)
        if self.autosend.isChecked():
            self._autosend_timer.start(AUTOSEND_PAUSE_MS)      # sends once no further phrase arrives

    def set_listening(self, on: bool) -> None:
        self.mic_button.blockSignals(True)
        self.mic_button.setChecked(on)
        self.mic_button.blockSignals(False)
        self.mic_button.setIcon(icon("stop", ALERT) if on else icon("mic"))
        self.mic_button.setProperty("listening", on)

    # ------------------------------------------------------------------ notes
    def set_notes(self, notes: List[dict]) -> None:
        clear_layout(self.notes_layout)
        if not notes:
            self.notes_layout.addWidget(_label("No notes yet. Write one above, save a reply with “Save to notes”, "
                                               "or summarize the session.", "padding: 12px;", muted=True))
        for n in notes:
            self.notes_layout.addWidget(self._note_card(n))
        self.notes_button.setText(f"Notes ({len(notes)})" if notes else "Notes")

    def _note_card(self, n: dict) -> QFrame:
        card = QFrame()
        card.setObjectName("noteCard")
        card.setProperty("kind", n["kind"])
        card.item_id = n["id"]
        box = QVBoxLayout(card)
        box.addWidget(_label("Summary" if n["kind"] == "summary" else "Note", "font-size: 8pt; font-weight: bold;", muted=True))
        box.addWidget(_label(n["text"], markdown=True))
        row = QHBoxLayout()
        edit, delete = QToolButton(), QToolButton()
        edit.setText("Edit"); delete.setText("Delete")
        edit.clicked.connect(lambda _=False, note=n: self._edit_note(note))
        delete.clicked.connect(lambda _=False, nid=n["id"]: self.note_delete_requested.emit(nid))
        row.addStretch(); row.addWidget(edit); row.addWidget(delete)
        box.addLayout(row)
        return card

    def _edit_note(self, n: dict) -> None:
        text, ok = QInputDialog.getMultiLineText(self, "Edit note", "Note:", n["text"])
        if ok and text.strip():
            self.note_edit_requested.emit(n["id"], text.strip())

    def _add_note(self) -> None:
        text = self.note_input.toPlainText().strip()
        if text:
            self.note_input.clear()
            self.note_add_requested.emit(text)

    def note_cards(self) -> List[QFrame]:
        return [self.notes_layout.itemAt(i).widget() for i in range(self.notes_layout.count())
                if isinstance(self.notes_layout.itemAt(i).widget(), QFrame)]
