"""Which microphone and which speaker the app uses.

On Linux the audio library's own default device can be the laptop's sound chip itself, whatever is chosen in the system's
sound settings. Going through the sound server ("pulse") follows those settings, Bluetooth headsets included.
"""
from __future__ import annotations

import logging
import os
from contextlib import contextmanager
from dataclasses import dataclass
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
    """The microphone's stream with the low rumble taken out: it sets off the recording and hides quiet voices."""

    def __init__(self, stream, rate: int):
        from scipy.signal import butter
        self._stream, self._filter, self._state = stream, butter(4, RUMBLE_HZ, "high", fs=rate, output="sos"), None

    def read(self, size: int) -> bytes:
        import numpy as np
        from scipy.signal import sosfilt, sosfilt_zi
        x = np.frombuffer(self._stream.read(size), dtype=np.int16).astype(np.float64)
        if not len(x):
            return b""
        if self._state is None:
            self._state = sosfilt_zi(self._filter) * x[0]
        x, self._state = sosfilt(self._filter, x, zi=self._state)
        return x.clip(-32768, 32767).astype(np.int16).tobytes()

    def close(self) -> None:
        self._stream.close()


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
