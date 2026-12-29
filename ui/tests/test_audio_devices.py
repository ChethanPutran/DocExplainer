"""The app records from and speaks to the devices the reader is using, not the laptop's sound chip."""
import os
from types import SimpleNamespace

import numpy as np
import pytest
from PySide6 import QtMultimedia

from doc_explainer_ui.config import UIConfig
from doc_explainer_ui.gui.widgets.voice import audio_devices as ad, piper_engine

LAPTOP, BUDS = ("alsa_input.pci", "Built-in Audio"), ("bluez_input.9C", "My buds")


def _qt(device):
    return SimpleNamespace(id=lambda: device[0].encode(), description=lambda: device[1])


@pytest.fixture
def system(monkeypatch):
    state = SimpleNamespace(inputs=[LAPTOP, BUDS], input=LAPTOP, output=("bluez_output.9C", "My buds"))
    monkeypatch.setattr(QtMultimedia, "QMediaDevices", SimpleNamespace(
        audioInputs=lambda: [_qt(d) for d in state.inputs], defaultAudioInput=lambda: _qt(state.input),
        defaultAudioOutput=lambda: _qt(state.output)))
    return state


def test_the_microphone_of_the_headset_in_use_is_chosen(system):
    assert ad.choose_microphone("auto").name == "My buds"
    assert ad.choose_microphone("default").name == "Built-in Audio"         # the reader's explicit choice
    assert ad.choose_microphone(LAPTOP[0]).name == "Built-in Audio"
    system.output = ("alsa_output.pci", "Built-in Audio")
    assert ad.choose_microphone("auto").name == "Built-in Audio"
    assert ad.choose_microphone("bluez_input.gone").name == "Built-in Audio"
    system.inputs = []
    assert ad.choose_microphone("auto") is None


def test_the_sound_server_is_used_where_there_is_one():
    assert ad.sound_server(["HDA Intel (hw:0,0)", "pipewire", "pulse", "default"]) == 2
    assert ad.sound_server(["Speakers"]) is None


def test_piper_speaks_through_the_sound_server(monkeypatch):
    import sounddevice as sd
    opened = []

    class Stream:
        latency = 0.1
        def __init__(self, **options): opened.append(options)
        def __getattr__(self, name): return lambda *a: None

    monkeypatch.setattr(sd, "query_devices", lambda: [{"name": "HDA Intel (hw:0,0)"}, {"name": "pulse"}, {"name": "default"}])
    monkeypatch.setattr(sd, "OutputStream", Stream)
    voice = SimpleNamespace(config=SimpleNamespace(sample_rate=22050), synthesize=lambda text, cfg: [SimpleNamespace(audio_int16_bytes=b"\0\0")])
    monkeypatch.setattr(piper_engine, "_load", lambda path: voice)
    engine = piper_engine.PiperEngine("x")
    heard = []
    engine.on_audio = lambda seconds, delay: heard.append((len(opened), round(seconds * 22050), delay))
    engine.say("hello")
    engine.runAndWait()
    assert opened[0]["device"] == 1
    assert heard == [(1, 1, 0.1)]                    # after the device is open, with the length of the sound


def _microphone(stream, seen):
    class Microphone:
        SAMPLE_RATE = 44100
        def __init__(self, device_index=None): self.stream = None; seen["index"] = device_index
        def __enter__(self): self.stream = stream; seen["during"] = os.environ.get("PULSE_SOURCE"); return self
        def __exit__(self, *a): seen["closed"] = True
        list_microphone_names = staticmethod(lambda: ["hw", "pulse"])
    return Microphone


def test_the_choice_reaches_the_recording_and_nothing_else(monkeypatch):
    seen = {}
    monkeypatch.delenv("PULSE_SOURCE", raising=False)
    monkeypatch.setattr(ad.sr, "Microphone", _microphone(object(), seen))
    with ad.open_microphone(ad.Device(*BUDS)):
        assert "PULSE_SOURCE" not in os.environ                 # speech played meanwhile must not be sent to a microphone
    assert seen == {"index": 1, "during": BUDS[0], "closed": True}


def test_a_microphone_that_cannot_be_opened_is_named(monkeypatch):
    monkeypatch.setattr(ad.sr, "Microphone", _microphone(None, {}))
    with pytest.raises(OSError, match="My buds could not be opened"):
        with ad.open_microphone(ad.Device(*BUDS)):
            pass


def test_rumble_is_taken_out_and_a_voice_stays():
    rate, t = 44100, np.arange(44100) / 44100

    def level(hz):
        data = (3000 * np.sin(2 * np.pi * hz * t)).astype(np.int16).tobytes()
        at = iter(range(0, len(data), 2048))
        stream = ad.WithoutRumble(SimpleNamespace(read=lambda n: data[(i := next(at)):i + n * 2]), rate)
        out = np.frombuffer(b"".join(stream.read(1024) for _ in range(43)), np.int16)[rate // 2:]
        return np.sqrt((out.astype(float) ** 2).mean())

    assert level(30) < 50 and level(200) > 1800


def _filtered(x, rate, chunk=1024):
    data, at = x.astype(np.int16).tobytes(), [0]

    def read(n):
        part = data[at[0]:at[0] + n * 2]
        at[0] += n * 2
        return part
    stream = ad.WithoutRumble(SimpleNamespace(read=read), rate)
    return np.frombuffer(b"".join(iter(lambda: stream.read(chunk), b"")), np.int16)


@pytest.mark.parametrize("rate", [16000, 44100, 48000])
def test_the_filter_is_scipys_butterworth_high_pass(rate):
    """The same output as the scipy filter it replaces (D26, TODO X4), to the last step of rounding, chunk joins included."""
    signal = pytest.importorskip("scipy.signal")
    t = np.arange(rate) / rate
    x = (4000 * np.sin(2 * np.pi * 30 * t) + 2000 * np.sin(2 * np.pi * 440 * t)
         + np.random.default_rng(0).normal(0, 500, rate) + 3000).clip(-32768, 32767).astype(np.int16).astype(float)
    sos = signal.butter(4, ad.RUMBLE_HZ, "high", fs=rate, output="sos")
    expected, _ = signal.sosfilt(sos, x, zi=signal.sosfilt_zi(sos) * x[0])
    assert np.abs(_filtered(x, rate).astype(int) - expected.clip(-32768, 32767).astype(np.int16)).max() <= 1


def test_a_steady_level_at_the_start_makes_no_click():
    out = _filtered(np.full(8000, 5000.0), 16000)
    assert np.abs(out).max() <= 1


def test_the_filter_does_not_need_scipy(monkeypatch):
    import builtins
    real = builtins.__import__
    monkeypatch.setattr(builtins, "__import__", lambda name, *a, **k: (_ for _ in ()).throw(ImportError(name)) if name.startswith("scipy")
                        else real(name, *a, **k))
    ad.rumble_response.cache_clear()
    t = np.arange(16000) / 16000
    out = _filtered(3000 * np.sin(2 * np.pi * 1000 * t), 16000)[8000:]
    assert abs(np.sqrt((out.astype(float) ** 2).mean()) - 3000 / np.sqrt(2)) < 25      # a voice's frequencies pass unchanged


def test_the_microphone_is_chosen_in_the_settings(qapp, system, monkeypatch):
    from unittest.mock import MagicMock
    from doc_explainer_ui.gui.windows.settings_window import SettingsWindow
    monkeypatch.setattr(UIConfig, "save", lambda self, *a: None)
    config = UIConfig()
    window = SettingsWindow(config, MagicMock(get_theme_names=lambda: []))
    assert window.microphone.currentData() == "auto"
    window.microphone.setCurrentIndex(window.microphone.findText("My buds"))
    window._save()
    assert config.voice.input_device == BUDS[0]
