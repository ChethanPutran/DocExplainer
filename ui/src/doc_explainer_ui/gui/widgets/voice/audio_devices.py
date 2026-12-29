"""Which microphone and which speaker the app uses.

On Linux the audio library's own default device can be the laptop's sound chip itself, whatever is chosen in the system's
sound settings. Going through the sound server ("pulse") follows those settings, Bluetooth headsets included.
"""
from __future__ import annotations

import logging
import os
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
from typing import Iterable, Iterator, List, Optional

import speech_recognition as sr

logger = logging.getLogger(__name__)

SOUND_SERVERS = ("pulse", "pipewire")
RUMBLE_HZ = 100                 # below a voice: fans, desk knocks and the noise of a laptop's microphone amplifier


@dataclass(frozen=True)
class Device:
    id: str
    name: str


def microphones() -> List[Device]:
    from PySide6.QtMultimedia import QMediaDevices
    return [Device(bytes(d.id()).decode(), d.description()) for d in QMediaDevices.audioInputs()]


def choose_microphone(wanted: str = "auto") -> Optional[Device]:
    """``wanted``: a device id, ``default`` (the system's choice) or ``auto``: the microphone of the Bluetooth headset that
    sound is playing through, else the system's choice. A device that is not connected now counts as ``auto``."""
    from PySide6.QtMultimedia import QMediaDevices
    found = microphones()
    chosen = next((d for d in found if d.id == wanted), None)
    if chosen is None and wanted != "default":
        speaker = QMediaDevices.defaultAudioOutput()
        if bytes(speaker.id()).decode().startswith("bluez"):
            chosen = next((d for d in found if d.id.startswith("bluez") and d.name == speaker.description()), None)
    if chosen is None:
        default = bytes(QMediaDevices.defaultAudioInput().id()).decode()
        chosen = next((d for d in found if d.id == default), None)
    return chosen


def sound_server(names: Iterable[str]) -> Optional[int]:
    """The place of the sound server among the audio library's devices; None (its default) where there is none."""
    names = list(names)
    return next((names.index(s) for s in SOUND_SERVERS if s in names), None)


def speaker_index() -> Optional[int]:
    import sounddevice as sd
    return sound_server(d["name"] for d in sd.query_devices())


@contextmanager
def _recording_from(device: Optional[Device]) -> Iterator[None]:
    """The sound server's client library reads these when a stream is opened. They must not stay: playback would read them too."""
    if device is None:
        yield
        return
    names = ("PULSE_SOURCE", "PIPEWIRE_NODE")
    before = {n: os.environ.get(n) for n in names}
    os.environ.update({n: device.id for n in names})
    try:
        yield
    finally:
        for n, value in before.items():
            if value is None:
                os.environ.pop(n, None)
            else:
                os.environ[n] = value


class WithoutRumble:
    """The microphone's stream with the low rumble taken out: it sets off the recording and hides quiet voices.

    A 4th-order Butterworth high-pass at ``RUMBLE_HZ``, applied as its impulse response with numpy's FFT (no scipy, D26): a Python loop
    over the samples would cost a good part of a core at 48 kHz.
    """

    def __init__(self, stream, rate: int):
        self._stream, self._response = stream, rumble_response(rate)
        self._history = None                # the last len(response) - 1 samples, so that chunks join without a seam

    def read(self, size: int) -> bytes:
        import numpy as np
        x = np.frombuffer(self._stream.read(size), dtype=np.int16).astype(np.float64)
        if not len(x):
            return b""
        h = self._response
        if self._history is None:           # as if the first sample had always been there: no click at the start
            self._history = np.full(len(h) - 1, x[0])
        joined = np.concatenate([self._history, x])
        n = len(joined) + len(h) - 1
        size_fft = 1 << (n - 1).bit_length()
        y = np.fft.irfft(np.fft.rfft(joined, size_fft) * np.fft.rfft(h, size_fft), size_fft)[len(h) - 1:len(joined)]
        self._history = joined[-(len(h) - 1):]
        return y.clip(-32768, 32767).astype(np.int16).tobytes()

    def close(self) -> None:
        self._stream.close()


def rumble_sections(rate: int, cutoff: float = RUMBLE_HZ):
    """The two biquads (b, a) of a 4th-order Butterworth high-pass: the same filter as scipy's ``butter(4, cutoff, "high", fs=rate)``."""
    import math
    w = 2 * math.pi * cutoff / rate
    sections = []
    for q in (1 / (2 * math.cos(math.pi / 8)), 1 / (2 * math.cos(3 * math.pi / 8))):     # the Butterworth poles of order 4
        alpha, c = math.sin(w) / (2 * q), math.cos(w)
        a0 = 1 + alpha
        sections.append(([(1 + c) / 2 / a0, -(1 + c) / a0, (1 + c) / 2 / a0], [1.0, -2 * c / a0, (1 - alpha) / a0]))
    return sections


@lru_cache(maxsize=4)
def rumble_response(rate: int, tail: float = 1e-7):
    """The filter's impulse response, cut where what is left is below ``tail`` of its largest value."""
    import numpy as np
    n = int(rate * 0.5)                     # far longer than it lasts (tens of milliseconds)
    signal = np.zeros(n)
    signal[0] = 1.0
    for b, a in rumble_sections(rate):
        out, x1, x2, y1, y2 = np.empty(n), 0.0, 0.0, 0.0, 0.0
        for i, x in enumerate(signal.tolist()):
            y = b[0] * x + b[1] * x1 + b[2] * x2 - a[1] * y1 - a[2] * y2
            x2, x1, y2, y1 = x1, x, y1, y
            out[i] = y
        signal = out
    keep = np.nonzero(np.abs(signal) >= tail * np.abs(signal).max())[0][-1] + 1
    return signal[:keep]


def _microphone_index() -> Optional[int]:
    try:
        return sound_server(sr.Microphone.list_microphone_names())
    except Exception:  # noqa: BLE001 - the library's default still works
        logger.debug("Could not list the audio devices", exc_info=True)
        return None


@contextmanager
def open_microphone(device: Optional[Device] = None) -> Iterator[sr.AudioSource]:
    microphone = sr.Microphone(device_index=_microphone_index())
    with _recording_from(device):
        source = microphone.__enter__()
    if source.stream is None:                           # the library keeps the reason to itself
        raise OSError(f"{device.name if device else 'The microphone'} could not be opened. Is another program using it?")
    try:
        source.stream = WithoutRumble(source.stream, source.SAMPLE_RATE)
        yield source
    finally:
        microphone.__exit__(None, None, None)
