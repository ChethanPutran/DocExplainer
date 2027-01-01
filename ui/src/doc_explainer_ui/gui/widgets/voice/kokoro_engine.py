"""Kokoro: a neural voice more natural than Piper, and slower (D28 section 6a: about as fast as it speaks on an 8-core CPU, so Piper stays the
default). It looks like a pyttsx3 engine, as Piper's does, so ``SentenceSpeaker`` and the words shown while they are spoken need nothing else.

Needs the optional ``kokoro-onnx`` (pip install 'doc-explainer-ui[kokoro]'): on onnxruntime, with espeak-ng as its phonemizer. One model file
and one file of all voices, in the voices folder (``voice_catalog`` downloads them when a Kokoro voice is played or chosen).
"""
from __future__ import annotations

import logging
import time
from functools import lru_cache
from pathlib import Path
from typing import Callable, Optional

from .piper_engine import SoundPlayer

logger = logging.getLogger(__name__)
MODEL_FILE, VOICES_FILE = "kokoro-v1.0.int8.onnx", "voices-v1.0.bin"
SLOW = 1.5                   # seconds of sound made in a second of work, below which answers start late (D28 section 6a)
SAMPLE = "This is how your answers will sound, one sentence after another."


class KokoroUnavailable(RuntimeError):
    """Kokoro cannot speak here; the message says what to do."""


@lru_cache(maxsize=1)
def _load(model: str, voices: str):
    """Kept in memory: loading takes about 2 s."""
    from ...utils import web_pack
    web_pack.take_up()                        # the program without Python: its Kokoro pack (D28)
    try:
        from kokoro_onnx import Kokoro
    except ImportError as e:
        if "kokoro" in web_pack.packs():
            raise KokoroUnavailable("Kokoro voices are not in this program until they are downloaded once: Settings > Voice. "
                                    "Or choose a Piper voice there.") from e
        raise KokoroUnavailable("Kokoro voices need kokoro-onnx: pip install 'doc-explainer-ui[kokoro]', or choose a Piper voice in "
                                "Settings > Voice.") from e
    return Kokoro(model, voices)


def files_in(folder: str) -> tuple:
    base = Path(folder).expanduser()
    return base / MODEL_FILE, base / VOICES_FILE


class KokoroEngine(SoundPlayer):
    def __init__(self, folder: str, name: str, lang: str, load: Optional[Callable] = None):
        """``name``: a Kokoro voice (af_heart); ``lang``: its language code from the list of voices (en-us)."""
        super().__init__()
        model, voices = files_in(folder)
        if not (model.exists() and voices.exists()):
            raise KokoroUnavailable(f"The Kokoro files are not in {model.parent}. Choose a Kokoro voice again in Settings > Voice to "
                                    "download them, or choose a Piper voice.")
        self._kokoro, self.name, self._lang = (load or _load)(str(model), str(voices)), name, lang or "en-us"

    def _sound(self, text: str):
        import numpy as np

        speed = max(0.5, min(2.0, 1.0 / self._length_scale))           # the speech rate of the settings, as Piper takes it
        samples, rate = self._kokoro.create(text, voice=self.name, speed=speed, lang=self._lang)
        if self._stopped.is_set():
            return None, 0
        sound = np.clip(np.asarray(samples, dtype=np.float32) * self._volume, -1.0, 1.0)
        return (sound * 32767).astype(np.int16), int(rate)


def speed(engine: KokoroEngine, text: str = SAMPLE) -> float:
    """Seconds of sound made in a second of work on this computer (one sentence, after the model is loaded)."""
    started = time.monotonic()
    sound, rate = engine._sound(text)
    spent = max(time.monotonic() - started, 1e-6)
    return (len(sound) / rate if rate else 0.0) / spent
