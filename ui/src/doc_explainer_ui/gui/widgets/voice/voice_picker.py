"""Choosing the voice that reads answers aloud (D28): narrowed by language, accent and male or female, heard before it is chosen.

A voice not yet on this computer shows its size; Play or "Use this voice" downloads it first (``voice_catalog.download``, checked against
its SHA-256), on a thread. The widget only shows and asks: the settings window saves ``chosen()``.
"""
from __future__ import annotations

import logging
import threading
from typing import Callable, List, Optional

from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtWidgets import QComboBox, QHBoxLayout, QLabel, QListWidget, QListWidgetItem, QPushButton, QVBoxLayout, QWidget

from ...utils import voice_catalog as vc
from ..common.buttons import plain

logger = logging.getLogger(__name__)
SYSTEM = vc.Voice(id="system:", engine="system", name="", label="System voice (eSpeak on Linux)", language="English")
ID = Qt.ItemDataRole.UserRole


class _Hub(QObject):
    """Threads report here; Qt hands the signals to the GUI thread."""
    progress = Signal(str, int, int)          # voice id, bytes done, of
    finished = Signal(str, str, str)          # voice id, what was asked (play | use), error ("" = done)
    played = Signal(str)                      # error ("" = done)
    measured = Signal(str, float)             # voice id, seconds of sound made in a second of work


class VoicePicker(QWidget):
    changed = Signal(str)                     # the chosen voice's id

    def __init__(self, folder: str, chosen_id: str, voices: Optional[List[vc.Voice]] = None,
                 download: Callable = vc.download, speak: Optional[Callable[[vc.Voice, threading.Event], None]] = None,
                 measure: Optional[Callable[[vc.Voice], float]] = None, parent=None):
        """``speak(voice, stop)`` says the sample sentence and returns when it is done or ``stop`` is set."""
        super().__init__(parent)
        self.folder, self._download, self._speak, self._measure = folder, download, speak, measure
        self._voices = [SYSTEM, *vc.catalog(folder, voices)]
        self._chosen = chosen_id if any(v.id == chosen_id for v in self._voices) else self._add_unknown(chosen_id)
        self._busy = ""                       # the voice being downloaded or played
        self._cancel = threading.Event()
        self._hub = _Hub()
        self._hub.progress.connect(self._on_progress)
        self._hub.finished.connect(self._on_finished)
        self._hub.played.connect(self._on_played)
        self._hub.measured.connect(self._on_measured)

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        filters = QHBoxLayout()
        self.language, self.accent, self.gender = QComboBox(), QComboBox(), QComboBox()
        self.language.addItem("Any language", vc.ANY)
        for value in vc.values(self._voices, "language"):
            self.language.addItem(value, value)
        self.gender.addItem("Female or male", vc.ANY)
        self.gender.addItem("Female", "female")
        self.gender.addItem("Male", "male")
        for box in (self.language, self.accent, self.gender):
            filters.addWidget(box, 1)
        root.addLayout(filters)
        self.list = QListWidget()
        self.list.setMinimumHeight(180)
        self.list.currentItemChanged.connect(lambda *_: self._enable())
        self.list.itemDoubleClicked.connect(lambda _item: self.use())
        root.addWidget(self.list, 1)
        actions = QHBoxLayout()
        self.play_button = QPushButton("Play")
        plain(self.play_button)
        self.play_button.setToolTip(f'Say "{vc.SAMPLE}" with this voice (downloads it first if needed)')
        self.play_button.clicked.connect(self.play)
        self.use_button = QPushButton("Use this voice")
        plain(self.use_button)                # the window's own Save is its one filled button
        self.use_button.clicked.connect(self.use)
        self.status = QLabel("")
        self.status.setObjectName("muted")
        self.status.setWordWrap(True)
        actions.addWidget(self.play_button)
        actions.addWidget(self.use_button)
        actions.addWidget(self.status, 1)
        root.addLayout(actions)

        mine = next(v for v in self._voices if v.id == self._chosen)
        if mine.language:                     # open on the chosen voice's language, so it is in sight
            self.language.setCurrentIndex(max(0, self.language.findData(mine.language)))
        self.language.currentIndexChanged.connect(self._language_changed)
        self.accent.currentIndexChanged.connect(lambda _i: self._fill())
        self.gender.currentIndexChanged.connect(lambda _i: self._fill())
        self._language_changed()

    # ------------------------------------------------------------------ what the settings window reads
    def chosen(self) -> vc.Voice:
        return next(v for v in self._voices if v.id == self._chosen)

    def close_down(self) -> None:
        """The window closes: a download in progress stops and leaves nothing behind."""
        self._cancel.set()

    # ------------------------------------------------------------------ the list
    def _add_unknown(self, voice_id: str) -> str:
        engine, _, name = voice_id.partition(":")
        self._voices.append(vc.Voice(id=voice_id, engine=engine, name=name, label=f"{name} (not on this computer, not in the list)"))
        return voice_id

    def _language_changed(self) -> None:
        language = self.language.currentData()
        accents = vc.values(vc.choices(self._voices, language), "accent")
        self.accent.blockSignals(True)
        self.accent.clear()
        self.accent.addItem("Any accent", vc.ANY)
        for value in accents:
            self.accent.addItem(value, value)
        self.accent.blockSignals(False)
        self._fill()

    def shown(self) -> List[vc.Voice]:
        """What the filters let through; the chosen voice stays chosen when it is filtered out of sight."""
        return vc.choices(self._voices, self.language.currentData(), self.accent.currentData(), self.gender.currentData())

    def _line(self, v: vc.Voice) -> str:
        about = ", ".join(x for x in (v.language, v.accent, v.gender) if x)
        if v.engine == "system":
            where = "on this computer"
        else:
            where = "on this computer" if vc.installed(v, self.folder) else (vc.megabytes(v.size) + " to download" if v.listed else "missing")
        mark = "   (chosen)" if v.id == self._chosen else ""
        return f"{v.label}" + (f"  —  {about}" if about else "") + f"  —  {where}{mark}"

    def _fill(self) -> None:
        current = self.list.currentItem().data(ID) if self.list.currentItem() else self._chosen
        self.list.blockSignals(True)
        self.list.clear()
        for v in self.shown():
            item = QListWidgetItem(self._line(v))
            item.setData(ID, v.id)
            if v.id == self._chosen:
                font = item.font()
                font.setBold(True)
                item.setFont(font)
            self.list.addItem(item)
            if v.id == current:
                self.list.setCurrentItem(item)
        self.list.blockSignals(False)
        self._enable()

    def _selected(self) -> Optional[vc.Voice]:
        item = self.list.currentItem()
        return next((v for v in self._voices if v.id == item.data(ID)), None) if item else None

    def _enable(self) -> None:
        v = self._selected()
        ready = v is not None and (v.engine == "system" or vc.installed(v, self.folder) or v.listed)
        self.play_button.setEnabled(ready and (not self._busy or self._busy == v.id) and self._speak is not None)
        self.play_button.setText("Stop" if self._playing and v is not None and self._busy == v.id else "Play")
        self.use_button.setEnabled(ready and not self._busy and v.id != self._chosen)

    _playing = False

    # ------------------------------------------------------------------ actions
    def play(self) -> None:
        v = self._selected()
        if v is None:
            return
        if self._playing:                     # Stop
            self._cancel.set()
            return
        self._start(v, "play")

    def use(self) -> None:
        v = self._selected()
        if v is not None and not self._busy:
            self._start(v, "use")

    def _start(self, v: vc.Voice, what: str) -> None:
        if v.engine == "system" or vc.installed(v, self.folder):
            self._done(v, what)
            return
        self._busy = v.id
        self._cancel.clear()
        self.status.setText(f"Downloading {v.label} ({vc.megabytes(v.size)})...")
        self._enable()

        def work():
            try:
                self._download(v, self.folder, lambda done, total: self._hub.progress.emit(v.id, done, total), self._cancel.is_set)
                self._hub.finished.emit(v.id, what, "")
            except vc.DownloadCancelled:
                self._hub.finished.emit(v.id, what, "cancelled")
            except Exception as e:  # noqa: BLE001 - shown to the reader
                logger.warning("Voice download failed: %s", e)
                self._hub.finished.emit(v.id, what, str(e))

        threading.Thread(target=work, name="voice-download", daemon=True).start()

    def _on_progress(self, voice_id: str, done: int, total: int) -> None:
        if voice_id == self._busy and total:
            self.status.setText(f"Downloading... {100 * done // total} % of {vc.megabytes(total)}")

    def _on_finished(self, voice_id: str, what: str, error: str) -> None:
        self._busy = ""
        v = next(v for v in self._voices if v.id == voice_id)
        if error:
            self.status.setText("Download cancelled." if error == "cancelled" else error)
            self._fill()
            return
        self.status.setText(f"{v.label} is on this computer.")
        self._fill()
        self._done(v, what)

    def _done(self, v: vc.Voice, what: str) -> None:
        if what == "use":
            self._chosen = v.id
            self.status.setText(f"{v.label} reads the answers (saved when you press Save).")
            self._fill()
            self.changed.emit(v.id)
            if v.engine == "kokoro" and self._measure is not None:          # slow on many computers (D28 section 6a): say so
                self._time(v)
            return
        if self._speak is None:
            return
        self._busy, self._playing = v.id, True
        self._cancel.clear()
        self.status.setText(f"Playing {v.label}...")
        self._enable()

        def work():
            try:
                self._speak(v, self._cancel)
                self._hub.played.emit("")
            except Exception as e:  # noqa: BLE001 - shown to the reader
                logger.warning("Playing a voice failed: %s", e)
                self._hub.played.emit(str(e) or type(e).__name__)

        threading.Thread(target=work, name="voice-play", daemon=True).start()

    def _time(self, v: vc.Voice) -> None:
        self.status.setText(f"{v.label} reads the answers (saved when you press Save). Timing it on this computer...")

        def work():
            try:
                self._hub.measured.emit(v.id, float(self._measure(v)))
            except Exception as e:  # noqa: BLE001 - only a hint is lost
                logger.warning("Timing a Kokoro voice failed: %s", e)
                self._hub.measured.emit(v.id, -1.0)

        threading.Thread(target=work, name="voice-timing", daemon=True).start()

    def _on_measured(self, voice_id: str, speed: float) -> None:
        if voice_id != self._chosen:
            return
        from .kokoro_engine import SLOW
        label = self.chosen().label
        if speed < 0:
            self.status.setText(f"{label} reads the answers (saved when you press Save). It could not be timed here.")
        elif speed < SLOW:
            self.status.setText(f"This computer makes Kokoro's speech only just in time ({speed:.1f}x): answers will start late. "
                                "Piper is faster. You can keep it.")
        else:
            self.status.setText(f"{label} reads the answers (saved when you press Save); this computer makes its speech {speed:.1f}x as "
                                "fast as it is spoken.")

    def _on_played(self, error: str) -> None:
        self._busy, self._playing = "", False
        self.status.setText(f"Could not play it: {error}" if error else "")
        self._enable()
