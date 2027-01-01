"""A process-wide, resident Whisper model: loaded once, kept in memory, unloaded when idle.

Loading Whisper takes seconds and ~150 MB, so it must not happen on every "start listening". This
cache loads it in the background on first need and keeps it; it is released only after
``idle_unload_s`` seconds with nobody listening or transcribing (0 = never release). The next use
simply loads it again.

Framework-free on purpose (no Qt, no microphone): it can be tested on its own.
"""
from __future__ import annotations

import gc
import importlib.util
import logging
import os
import sys
import threading
import time
import types
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Iterator, Optional, Tuple

logger = logging.getLogger(__name__)

UNLOADED, LOADING, READY = "unloaded", "loading", "ready"


class ModelLoadError(RuntimeError):
    """The model could not be loaded."""


def pick_device() -> str:
    """"cuda" when ctranslate2 sees a GPU, else "cpu". Whether the GPU really works shows only when the model runs: the loader
    tries it and falls back to the CPU. Set DOC_EXPLAINER_WHISPER_DEVICE (cpu/cuda) to force a choice."""
    forced = os.getenv("DOC_EXPLAINER_WHISPER_DEVICE", "").strip().lower()
    if forced in ("cpu", "cuda"):
        return forced
    try:
        import ctranslate2
        return "cuda" if ctranslate2.get_cuda_device_count() > 0 else "cpu"
    except Exception:
        logger.warning("Could not ask for a GPU for voice input; using the CPU.", exc_info=True)
        return "cpu"


def compute_type(device: str) -> str:
    """The smallest number format this device runs well: int8 (with float16 where the GPU has it), float32 otherwise."""
    import ctranslate2
    supported = ctranslate2.get_supported_compute_types(device)
    return next((t for t in ("int8_float16", "int8", "float32") if t in supported), "default")


RATE = 16000                    # what Whisper listens at


def read_wav(path: str) -> Any:
    """A WAV the app wrote (16-bit PCM) as mono float32 at 16 kHz. Read here, not by faster-whisper: its decoder (PyAV) breaks
    between versions, and a microphone's WAV needs none of it. Higher rates are low-passed below 8 kHz before resampling."""
    import wave

    import numpy as np
    with wave.open(str(path)) as w:
        rate, channels, width, raw = w.getframerate(), w.getnchannels(), w.getsampwidth(), w.readframes(w.getnframes())
    if width != 2:
        raise ValueError(f"Expected 16-bit samples, got {8 * width}-bit")
    samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if channels > 1:
        samples = samples[: len(samples) // channels * channels].reshape(-1, channels).mean(axis=1)
    if rate == RATE or samples.size == 0:
        return samples
    if rate > RATE:                                      # windowed sinc, cut-off just under the new Nyquist frequency
        cut, taps = 0.95 * (RATE / 2) / rate, np.arange(-64, 65)
        kernel = 2 * cut * np.sinc(2 * cut * taps) * np.hamming(taps.size)
        samples = np.convolve(samples, kernel / kernel.sum(), mode="same").astype(np.float32)
    times = np.arange(0, samples.size * RATE / rate) * rate / RATE
    return np.interp(times, np.arange(samples.size), samples).astype(np.float32)


class SpeechModel:
    """faster-whisper behind the one call the app makes, answering as openai-whisper did (``{text, segments}``), so the
    transcriber and ``speech_filter.spoken_text`` need not know which runs."""

    def __init__(self, model: Any, device: str):
        self.model, self.device = model, device

    def transcribe(self, audio: Any, fp16: bool = False, condition_on_previous_text: bool = False, **_options: Any) -> dict:
        if isinstance(audio, (str, os.PathLike)):
            audio = read_wav(audio)
        segments, _info = self.model.transcribe(audio, condition_on_previous_text=condition_on_previous_text, vad_filter=False)
        parts = [{"text": s.text, "no_speech_prob": float(s.no_speech_prob), "avg_logprob": float(s.avg_logprob)} for s in segments]
        return {"text": "".join(p["text"] for p in parts), "segments": parts}


def without_pyav() -> None:
    """faster-whisper imports PyAV only for its decoder, which the app does not use (``read_wav``). The bundle leaves PyAV out (105 MB,
    D26), so an empty module stands in for it; nothing of it is ever called."""
    if sys.modules.get("av") is not None:
        return
    try:
        import av  # noqa: F401
    except ImportError:
        sys.modules["av"] = types.ModuleType("av")


class WhisperMissing(ModelLoadError):
    """The program without Python before its Whisper pack is downloaded (D26 X8)."""


def _load(name: str, device: str) -> SpeechModel:
    without_pyav()
    from ...utils import web_pack
    web_pack.take_up()                        # a pack downloaded since the start
    try:
        from faster_whisper import WhisperModel   # imported here: ctranslate2 loads native libraries
    except ImportError as e:
        pack = web_pack.packs().get("whisper")
        if pack is None:
            raise
        raise WhisperMissing(f"Whisper is not in this program until it is downloaded once ({round(pack['size'] / 1e6)} MB): Settings > Voice. "
                             "Or choose speech to text online there.") from e

    model = SpeechModel(WhisperModel(name, device=device, compute_type=compute_type(device)), device)
    if device == "cuda":                      # missing CUDA libraries, or a card too old, fail only on the first run
        import numpy as np
        model.transcribe(np.zeros(16000, dtype=np.float32))
    return model


MOONSHINE = "moonshine:"
MOONSHINE_SIZES = ("tiny", "small", "medium")         # Moonshine v2 streaming models of English (MIT); other languages are not offered:
                                                      # their models are under a non-commercial licence


class MoonshineModel:
    """Moonshine behind the same call as ``SpeechModel``: ``{text, segments}``. No segments: it says nothing about doubtful parts, and the
    filter in front (``speech_filter``) has already dropped clips without a voice."""

    def __init__(self, transcriber: Any):
        self.transcriber = transcriber

    def transcribe(self, audio: Any, **_options: Any) -> dict:
        if isinstance(audio, (str, os.PathLike)):
            audio = read_wav(audio)
        lines = self.transcriber.transcribe_without_streaming(list(map(float, audio)), sample_rate=16000).lines
        return {"text": " ".join(line.text.strip() for line in lines if line.text.strip()), "segments": []}


def moonshine_choice(voice: Any, answer_language: str) -> Tuple[str, str]:
    """(the model name for the speech-model cache, why Whisper is used instead or ""). Moonshine hears only English: when answers are
    asked for in another language, Whisper listens, and the reader is told so, never silently (D28 section 7)."""
    if getattr(voice, "input_engine", "whisper") != "moonshine":
        return voice.whisper_model, ""
    if answer_language not in ("document", "English", ""):
        return voice.whisper_model, f"Moonshine hears only English; Whisper listens while answers are in {answer_language}."
    if importlib.util.find_spec("moonshine_voice") is None:
        return voice.whisper_model, "Moonshine is not installed (pip install 'doc-explainer-ui[moonshine]'); Whisper listens."
    size = voice.moonshine_model if voice.moonshine_model in MOONSHINE_SIZES else MOONSHINE_SIZES[0]
    return MOONSHINE + size, ""


def _load_moonshine(size: str) -> MoonshineModel:
    from ...utils import web_pack
    web_pack.take_up()                        # the program without Python: its Moonshine pack (D28)
    from moonshine_voice import ModelArch, Transcriber, get_model_for_language   # downloads once, checks each file (CRC32C)

    arch = {"tiny": ModelArch.TINY_STREAMING, "small": ModelArch.SMALL_STREAMING, "medium": ModelArch.MEDIUM_STREAMING}[size]
    path, arch = get_model_for_language("en", arch, on_progress=lambda fraction, name: None)
    return MoonshineModel(Transcriber(path, arch))


def _sizes() -> dict:
    import yaml
    return yaml.safe_load((Path(__file__).resolve().parents[3] / "defaults" / "models.yaml").read_text(encoding="utf-8")) or {}


def _label(name: str) -> str:
    return f"Moonshine {name[len(MOONSHINE):]}" if name.startswith(MOONSHINE) else f"Whisper {name}"


def size_mb(name: str) -> Optional[int]:
    """The download size of a speech model, when it is known (``defaults/models.yaml``)."""
    engine, size = ("moonshine", name[len(MOONSHINE):]) if name.startswith(MOONSHINE) else ("whisper", name)
    found = (_sizes().get(engine) or {}).get(size)
    return int(found) if found else None


def downloaded(name: str) -> bool:
    """Whether the model is on this computer already, asked without any network call."""
    try:
        if name.startswith(MOONSHINE):
            from moonshine_voice.download import get_cache_dir
            folder = Path(get_cache_dir()) / "download.moonshine.ai" / "model" / f"{name[len(MOONSHINE):]}-streaming-en"
            return folder.is_dir() and any(folder.rglob("*"))
        if os.path.isdir(name):                                  # a folder of a converted model
            return True
        from huggingface_hub import try_to_load_from_cache
        return isinstance(try_to_load_from_cache(f"Systran/faster-whisper-{name}", "model.bin"), str)
    except Exception:  # noqa: BLE001 - unknown: say nothing about a download
        return True


def download_note(name: str) -> str:
    """What the reader is told while a model is fetched the first time; "" when it is here."""
    if downloaded(name):
        return ""
    size = size_mb(name)
    return f"downloading the speech model {_label(name)}" + (f", {size} MB" if size else "") + ", only this once"


def _not_downloaded(name: str, error: BaseException) -> ModelLoadError:
    size = size_mb(name)
    return ModelLoadError(f"The speech model {_label(name)}" + (f" ({size} MB)" if size else "") + " is not on this computer and could not be "
                          f"downloaded ({type(error).__name__}). Connect to the internet once and press the microphone again, or choose "
                          "speech to text online in Settings > Voice.")


def _default_loader(name: str) -> Any:
    here = downloaded(name)
    try:
        return _load_model(name)
    except Exception as e:
        if here or isinstance(e, WhisperMissing):
            raise
        raise _not_downloaded(name, e) from e


def _load_model(name: str) -> Any:
    if name.startswith(MOONSHINE):
        started = time.monotonic()
        model = _load_moonshine(name[len(MOONSHINE):])
        logger.info("Moonshine '%s' loaded in %.1fs", name, time.monotonic() - started)
        return model
    device = pick_device()
    started = time.monotonic()
    try:
        model = _load(name, device)
    except Exception as e:
        if device != "cuda" or not downloaded(name) or isinstance(e, WhisperMissing):     # (a failed download is no GPU problem)
            raise
        logger.warning("Voice input could not use the GPU (%s); using the CPU.", e)
        device, model = "cpu", _load(name, "cpu")
    logger.info("Whisper '%s' loaded on %s in %.1fs", name, device, time.monotonic() - started)
    return model


class WhisperModelCache:
    def __init__(self, loader: Optional[Callable[[str], Any]] = None, idle_unload_s: float = 600.0,
                 clock: Callable[[], float] = time.monotonic, poll_s: Optional[float] = None):
        self._loader = loader or _default_loader
        self._clock = clock
        self._poll_s = poll_s
        self._idle = float(idle_unload_s)
        self._cv = threading.Condition()
        self._infer = threading.Lock()        # one transcription at a time on the shared model
        self._model: Any = None
        self._name: Optional[str] = None
        self._state = UNLOADED
        self._error: Optional[BaseException] = None
        self._gen = 0                         # ignores the result of a superseded load
        self._in_use = 0                      # transcriptions in flight
        self._sessions = 0                    # open listening sessions
        self._last_used = clock()
        self._watcher: Optional[threading.Thread] = None
        self._closed = threading.Event()

    # ------------------------------------------------------------------ introspection
    @property
    def state(self) -> str:
        return self._state

    def is_ready(self, name: Optional[str] = None) -> bool:
        with self._cv:
            return self._state == READY and (name is None or name == self._name)

    # ------------------------------------------------------------------ configuration
    def configure(self, idle_unload_s: Optional[float] = None) -> None:
        if idle_unload_s is not None:
            self._idle = float(idle_unload_s)

    # ------------------------------------------------------------------ loading
    def start_loading(self, name: str) -> None:
        """Begin loading in the background. Returns at once; a no-op if already loaded or loading."""
        with self._cv:
            if self._name == name and self._state in (READY, LOADING):
                self._last_used = self._clock()
                return
            self._gen += 1
            gen = self._gen
            self._name, self._state, self._model, self._error = name, LOADING, None, None
        threading.Thread(target=self._load, args=(name, gen), name="whisper-load", daemon=True).start()

    def _load(self, name: str, gen: int) -> None:
        try:
            model = self._loader(name)
        except BaseException as e:  # noqa: BLE001 - handed to whoever is waiting
            logger.exception("Could not load Whisper '%s'", name)
            with self._cv:
                if gen == self._gen:
                    self._state, self._error = UNLOADED, e
                self._cv.notify_all()
            return
        with self._cv:
            if gen != self._gen:  # someone asked for a different model meanwhile: drop this one
                return
            self._model, self._state, self._last_used = model, READY, self._clock()
            self._cv.notify_all()
        self._ensure_watcher()

    def wait_ready(self, name: str, timeout: Optional[float] = None) -> None:
        """Block until ``name`` is loaded (starting the load if needed). Raises ``ModelLoadError``."""
        self.start_loading(name)
        deadline = None if timeout is None else self._clock() + timeout
        with self._cv:
            while True:
                if self._state == READY and self._name == name:
                    return
                if self._state == UNLOADED:
                    if isinstance(self._error, ModelLoadError):          # already says what to do
                        raise self._error
                    raise ModelLoadError(f"Could not load the speech model '{name}': "
                                         f"{self._error or 'it was unloaded'}") from self._error
                if self._state == READY:  # a different model won the race: ask for ours again
                    self.start_loading(name)
                    continue
                remaining = None if deadline is None else deadline - self._clock()
                if remaining is not None and remaining <= 0:
                    raise TimeoutError(f"Speech model '{name}' did not load in time")
                self._cv.wait(timeout=remaining)

    # ------------------------------------------------------------------ use
    @contextmanager
    def use(self, name: str, timeout: Optional[float] = None) -> Iterator[Any]:
        """Hold the model for one transcription. Waits for it to load if necessary."""
        self.wait_ready(name, timeout)
        with self._cv:
            if not (self._state == READY and self._name == name):
                raise ModelLoadError(f"The speech model '{name}' was unloaded before it could be used")
            self._in_use += 1
        try:
            with self._infer:
                yield self._model
        finally:
            with self._cv:
                self._in_use -= 1
                self._last_used = self._clock()

    @contextmanager
    def session(self) -> Iterator[None]:
        """While open (the microphone is on), the model counts as in use and is never unloaded."""
        with self._cv:
            self._sessions += 1
        try:
            yield
        finally:
            with self._cv:
                self._sessions -= 1
                self._last_used = self._clock()

    # ------------------------------------------------------------------ idle unload
    def unload_if_idle(self) -> bool:
        """Release the model if nobody has used it for ``idle_unload_s``. Returns True if released."""
        with self._cv:
            if (self._state != READY or self._idle <= 0 or self._in_use or self._sessions
                    or self._clock() - self._last_used < self._idle):
                return False
            self._model, self._state = None, UNLOADED
            self._gen += 1
            name = self._name
        gc.collect()
        torch = sys.modules.get("torch")
        if torch is not None:
            try:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass
        logger.info("Unloaded Whisper '%s' after %.0fs idle", name, self._idle)
        return True

    def _ensure_watcher(self) -> None:
        with self._cv:
            if self._watcher is not None or self._closed.is_set():
                return
            self._watcher = threading.Thread(target=self._watch, name="whisper-idle", daemon=True)
            self._watcher.start()

    def _watch(self) -> None:
        while not self._closed.wait(self._poll_s or max(1.0, self._idle / 10 if self._idle > 0 else 5.0)):
            self.unload_if_idle()

    def close(self) -> None:
        self._closed.set()


_cache: Optional[WhisperModelCache] = None
_cache_lock = threading.Lock()


def get_model_cache() -> WhisperModelCache:
    """The one cache shared by every voice widget in this process."""
    global _cache
    with _cache_lock:
        if _cache is None:
            _cache = WhisperModelCache()
        return _cache
