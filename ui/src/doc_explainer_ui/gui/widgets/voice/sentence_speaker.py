"""Reads a reply aloud one sentence at a time and says when each sentence STARTS being spoken.

That is what lets the text on screen appear in step with the voice (a live transcript): the start is announced when
the sound begins, with how long it lasts. An engine with an ``on_audio`` attribute tells us both; for others the start
is when they are asked to speak, and the length is estimated from the rate. One worker thread
owns the speech engine for its whole life; sentences queue up while it speaks, and ``stop`` empties the queue and
interrupts the sentence in progress. If no speech engine can be started the speaker reports ``unavailable`` once
and everything else carries on silently.
"""
from __future__ import annotations

import logging
import queue
import threading
from typing import Callable, Optional

from PySide6.QtCore import QObject, Signal

from .speech_text import speakable

logger = logging.getLogger(__name__)
USUAL_WORDS_PER_MINUTE = 170         # for engines that do not say how long a sentence takes


def default_engine():
    import pyttsx3
    return pyttsx3.init()


class SentenceSpeaker(QObject):
    sentence_started = Signal(str, float, float)     # sentence, how many seconds it lasts, seconds until it is heard
    idle = Signal()                      # everything queued has been spoken (or was stopped)
    unavailable = Signal(str)            # no speech engine: why

    def __init__(self, engine_factory: Callable = default_engine, rate: Optional[int] = None, volume: Optional[float] = None):
        super().__init__()
        self._factory, self._rate, self._volume = engine_factory, rate, volume
        self._queue: "queue.Queue[Optional[str]]" = queue.Queue()
        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self._engine = None
        self._pending = 0               # sentences queued or being spoken
        self._epoch = 0                 # bumped by stop(): sentences from before it are dropped
        self._failed = False
        self._voice, self._english = "", True

    def use(self, voice: str = "", english: bool = True) -> None:
        """For the sentences from now on: a Piper voice ("" = that of the settings), and whether signs may be read as English words."""
        self._voice, self._english = voice, english

    @property
    def speaking(self) -> bool:
        with self._lock:
            return self._pending > 0

    def enqueue(self, sentence: str) -> None:
        sentence = sentence.strip()
        if not sentence or self._failed:
            return
        with self._lock:
            self._pending += 1
            epoch, how = self._epoch, (self._voice, self._english)
            if self._thread is None or not self._thread.is_alive():
                self._thread = threading.Thread(target=self._run, name="doc-explainer-speaker", daemon=True)
                self._thread.start()
        self._queue.put((epoch, sentence, how))

    def stop(self) -> None:
        """Drop what is queued and interrupt the sentence being spoken."""
        with self._lock:
            self._epoch += 1
            self._pending = 0
            engine = self._engine
        try:
            while True:
                self._queue.get_nowait()
        except queue.Empty:
            pass
        if engine is not None:
            try:
                engine.stop()
            except Exception:  # noqa: BLE001 - interrupting is best effort
                logger.debug("Could not interrupt the speech engine", exc_info=True)
        self.idle.emit()

    # ------------------------------------------------------------------ worker
    def _start(self, voice: str):
        engine = self._factory(voice) if voice else self._factory()
        if self._rate:
            engine.setProperty("rate", self._rate)
        if self._volume is not None:
            engine.setProperty("volume", self._volume)
        self._engine = engine
        return engine

    def _run(self) -> None:
        loaded = self._voice
        try:
            engine = self._start(loaded)
        except Exception as e:  # noqa: BLE001
            logger.warning("No speech engine available: %s", e)
            self._failed = True
            with self._lock:
                self._pending = 0
            self.unavailable.emit(str(e) or type(e).__name__)
            self.idle.emit()
            return
        while True:
            try:
                epoch, sentence, (voice, english) = self._queue.get(timeout=2.0)
            except queue.Empty:
                with self._lock:
                    if self._pending == 0:        # nothing more to say: let this thread end (a new one starts on demand)
                        self._thread = None
                        return
                continue
            if epoch != self._epoch:
                continue
            announced = threading.Event()

            def announce(seconds: float, delay: float = 0.0) -> None:
                if epoch == self._epoch and not announced.is_set():
                    announced.set()
                    self.sentence_started.emit(sentence, seconds, delay)

            try:
                spoken = speakable(sentence, english)
                if spoken:
                    if voice != loaded:
                        engine, loaded = self._start(voice), voice
                    if hasattr(engine, "on_audio"):
                        engine.on_audio = announce
                    else:
                        announce(len(spoken.split()) * 60 / (self._rate or USUAL_WORDS_PER_MINUTE))
                    engine.say(spoken)
                    engine.runAndWait()
            except Exception:  # noqa: BLE001
                logger.warning("Speech failed for a sentence", exc_info=True)
            announce(0.0)                         # nothing was heard of it: its text must appear all the same
            with self._lock:
                if epoch == self._epoch:
                    self._pending = max(0, self._pending - 1)
                    finished = self._pending == 0
                else:
                    finished = False
            if finished:
                self.idle.emit()
