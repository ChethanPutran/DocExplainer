"""Speech through the service (D27 section 4): the recorded question goes to ``POST /v1/speech/transcribe``, a sentence of an answer to
``POST /v1/speech/say``. The key stays on the server; the provider is the chat model's.

``OnlineModels`` looks like the Whisper ``ModelCache`` to ``ListeningThread``, so recording, the noise filter in front of it (silence is never
sent, never paid for) and the queue stay the same. ``OnlineEngine`` looks like Piper's, so the words still appear as they are spoken. Nothing here
falls back to a model on this computer: a failure is said, and the reader chooses.
"""
from __future__ import annotations

import io
import wave
from contextlib import contextmanager
from pathlib import Path
from typing import Callable, Iterator, Optional

from .piper_engine import SoundPlayer

ONLINE = "online"


class OnlineWhisper:
    """Answers as ``SpeechModel.transcribe`` does: ``{"text", "segments"}``; no segments, so nothing is filtered after the provider."""

    def __init__(self, transcribe: Callable[[bytes, Optional[str]], str], language: Optional[str] = None):
        self._transcribe, self._language = transcribe, language

    def transcribe(self, path: str, **_ignored) -> dict:
        return {"text": self._transcribe(Path(path).read_bytes(), self._language), "segments": []}


class OnlineModels:
    """The ``ModelCache`` shape that ``ListeningThread`` uses; there is nothing to load or unload."""

    def __init__(self, transcribe: Callable[[bytes, Optional[str]], str], language: Optional[str] = None):
        self._model = OnlineWhisper(transcribe, language)

    def start_loading(self, name: str) -> None:
        pass

    def is_ready(self, name: Optional[str] = None) -> bool:
        return True

    def wait_ready(self, name: str, timeout: Optional[float] = None) -> None:
        pass

    @contextmanager
    def use(self, name: str, timeout: Optional[float] = None) -> Iterator[OnlineWhisper]:
        yield self._model

    @contextmanager
    def session(self) -> Iterator[None]:
        yield


def read_wav(data: bytes):
    """(int16 mono samples, samples a second) of a WAV the service sent."""
    import numpy as np

    with wave.open(io.BytesIO(data)) as w:
        if w.getsampwidth() != 2:
            raise ValueError(f"The sound has {8 * w.getsampwidth()}-bit samples; 16-bit was asked for.")
        sound = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
        channels, rate = w.getnchannels(), w.getframerate()
    if channels > 1:
        sound = sound.reshape(-1, channels).mean(axis=1).astype(np.int16)
    return sound, rate


class OnlineEngine(SoundPlayer):
    """Reads a sentence with the provider's voice. Its speed is the provider's: the speech rate of the settings changes local voices only."""

    def __init__(self, say: Callable[[str], bytes]):
        super().__init__()
        self._say = say

    def _sound(self, text: str):
        import numpy as np

        sound, rate = read_wav(self._say(text))
        if self._stopped.is_set():
            return None, 0
        if self._volume < 1.0:
            sound = (sound.astype(np.float32) * self._volume).astype(np.int16)
        return sound, rate
