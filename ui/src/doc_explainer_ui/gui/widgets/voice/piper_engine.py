"""Piper: a free, offline neural voice. It looks like a pyttsx3 engine (say / runAndWait / stop / setProperty) so
``SentenceSpeaker`` can use either. ``engine_factory`` follows the settings; only the choice "auto" replaces a missing Piper
with the system voice (eSpeak on Linux)."""
from __future__ import annotations

import logging
import threading
from functools import lru_cache
from pathlib import Path
from typing import Callable, List, Optional, Tuple

from ..common.language_box import LANGUAGES
from .audio_devices import speaker_index

logger = logging.getLogger(__name__)
BASE_WORDS_PER_MINUTE = 150          # the configured ``output_rate`` is in words/minute; this one is Piper's natural pace


@lru_cache(maxsize=2)                 # (the language of the answers can change back and forth)
def _load(model_path: str):
    """Kept in memory: loading takes seconds, and a new engine is made after every pause."""
    from piper import PiperVoice
    return PiperVoice.load(model_path)


def installed_voices(folder: str) -> List[str]:
    return sorted(f.stem for f in Path(folder).expanduser().glob("*.onnx"))


def voice_for(voice, language: str) -> Tuple[str, str]:
    """(the Piper voice for answers in ``language``, "") or ("", why there is none). ``voice`` is the UI's VoiceConfig."""
    if voice.output_where == "online":
        return "", ""                    # the provider's voice reads every language it is sent
    if voice.output_engine.lower() == "system":
        return ("", "") if language == "English" else ("", f"The system voice does not read {language}. Choose a Piper voice in Settings > Voice.")
    installed, code = installed_voices(voice.piper_voices_dir), LANGUAGES.get(language, "")
    wanted = {k.casefold(): v for k, v in voice.piper_voices.items()}.get(language.casefold(), "")
    if not wanted and code and voice.piper_voice.startswith(f"{code}_"):
        wanted = voice.piper_voice
    if not wanted:
        wanted = next((v for v in installed if code and v.startswith(f"{code}_")), "")
    if wanted in installed:
        return wanted, ""
    need = f"{wanted}.onnx and {wanted}.onnx.json" if wanted else f"the .onnx and .onnx.json files of one ({f'their names begin with {code}_' if code else 'and name it in voice.piper_voices'})"
    return "", f"There is no voice for {language}, so the answer is not read aloud. Put {need} into {voice.piper_voices_dir}."


class SoundPlayer:
    """What every engine that makes its own sound shares: pyttsx3's shape, and playing one sentence through the sound server."""

    def __init__(self):
        self._text = ""
        self._length_scale = 1.0
        self._volume = 1.0
        self._stopped = threading.Event()
        self._stream = None
        self.on_audio: Optional[Callable[[float, float], None]] = None     # (seconds of sound, seconds until it is heard)

    def setProperty(self, name: str, value) -> None:
        if name == "rate" and value:
            self._length_scale = max(0.6, min(1.6, BASE_WORDS_PER_MINUTE / float(value)))
        elif name == "volume":
            self._volume = max(0.0, min(1.0, float(value)))

    def say(self, text: str) -> None:
        self._text = text

    def runAndWait(self) -> None:
        text, self._text = self._text, ""
        self._stopped.clear()
        sound, rate = self._sound(text)
        if sound is not None and len(sound) and not self._stopped.is_set():
            self._play(sound, rate)

    def _sound(self, text: str):
        """(int16 samples, samples a second) of ``text``; (None, 0) when stopped meanwhile."""
        raise NotImplementedError

    def _play(self, sound, rate: int) -> None:
        import sounddevice as sd

        stream = None
        try:
            stream = sd.OutputStream(device=speaker_index(), samplerate=rate, channels=1, dtype="int16")
            self._stream = stream
            stream.start()
            if self._stopped.is_set():
                return
            if self.on_audio is not None:                               # only now: a headset can take seconds to open
                self.on_audio(len(sound) / rate, float(stream.latency))
            stream.write(sound.reshape(-1, 1))
        finally:
            self._stream = None
            if stream is not None:
                try:
                    stream.abort() if self._stopped.is_set() else stream.stop()
                    stream.close()
                except Exception:  # noqa: BLE001
                    logger.debug("Closing the audio stream failed", exc_info=True)

    def stop(self) -> None:
        self._stopped.set()
        stream = self._stream
        if stream is not None:
            try:
                stream.abort()
            except Exception:  # noqa: BLE001
                pass


class PiperEngine(SoundPlayer):
    def __init__(self, model_path: Path):
        super().__init__()
        self._voice = _load(str(model_path))

    def _sound(self, text: str):
        import numpy as np
        from piper import SynthesisConfig

        cfg = SynthesisConfig(length_scale=self._length_scale, volume=self._volume)
        pieces = []
        for chunk in self._voice.synthesize(text, cfg):                  # one sentence: usually a single piece
            if self._stopped.is_set():
                return None, 0
            pieces.append(np.frombuffer(chunk.audio_int16_bytes, dtype=np.int16))
        return (np.concatenate(pieces) if pieces else np.zeros(0, dtype=np.int16)), self._voice.config.sample_rate


def _system_engine():
    import pyttsx3
    return pyttsx3.init()


def sample_speaker(folder: str, rate: Callable[[], int], volume: Callable[[], float]) -> Callable:
    """For the voice picker: ``speak(voice, stop)`` says the sample sentence with that voice (a ``voice_catalog.Voice``) at the speed and
    volume the settings window shows now, and returns when it has been said or ``stop`` was set."""
    def speak(choice, stop: threading.Event) -> None:
        from ...utils.voice_catalog import SAMPLE
        engine = _system_engine() if choice.engine == "system" else PiperEngine(Path(folder).expanduser() / f"{choice.name}.onnx")
        engine.setProperty("rate", rate())
        engine.setProperty("volume", volume())
        done = threading.Event()

        def watch():
            while not done.wait(0.1):
                if stop.is_set():
                    engine.stop()
                    return

        threading.Thread(target=watch, name="voice-sample-stop", daemon=True).start()
        try:
            engine.say(SAMPLE)
            engine.runAndWait()
        finally:
            done.set()

    return speak


def engine_factory(voice, say: Optional[Callable[[str], bytes]] = None) -> Callable:
    """``voice`` is the UI's VoiceConfig. It is read each time an engine is made, so a changed setting applies. ``say``: the service's
    reading aloud (``client.say``), used when ``voice.output_where`` is online; never instead of a local voice that fails."""
    def make(name: str = ""):
        """``name``: of a Piper voice for another language; "" = the voice of the settings."""
        if voice.output_where == "online":
            if say is None:
                raise RuntimeError("Reading aloud online needs the service; it is not connected.")
            from .online_speech import OnlineEngine
            return OnlineEngine(say)
        choice = voice.output_engine.lower()
        if choice == "system":
            return _system_engine()
        model = Path(voice.piper_voices_dir).expanduser() / f"{name or voice.piper_voice}.onnx"
        try:
            if not model.exists():
                raise FileNotFoundError(f"The Piper voice {name or voice.piper_voice} is not in {model.parent}. Put its .onnx and "
                                        ".onnx.json files there, or choose another voice in Settings > Voice.")
            engine = PiperEngine(model)
            logger.info("Speaking with the Piper voice %s", name or voice.piper_voice)
            return engine
        except Exception as e:  # noqa: BLE001
            if choice != "auto" or name:                                 # (the system voice would read it as English)
                raise
            logger.warning("Piper is not available (%s); using the system voice", e)
        return _system_engine()

    return make
