"""Kokoro (D28, Z3): a second engine for reading aloud, a voice for each language from either engine, old Piper settings unchanged, and
a warning when this computer makes Kokoro's speech too slowly."""
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from doc_explainer_ui.config import UIConfig
from doc_explainer_ui.gui.utils import voice_catalog as vc
from doc_explainer_ui.gui.widgets.voice import kokoro_engine, piper_engine
from doc_explainer_ui.gui.widgets.voice.kokoro_engine import KokoroEngine, KokoroUnavailable


class FakeKokoro:
    def __init__(self):
        self.asked = []

    def create(self, text, voice, speed, lang):
        self.asked.append((text, voice, speed, lang))
        return np.full(2400, 0.5, dtype=np.float32), 24000                    # 0.1 s


@pytest.fixture
def folder(tmp_path, monkeypatch):
    for name in (kokoro_engine.MODEL_FILE, kokoro_engine.VOICES_FILE, "de_DE-thorsten-medium.onnx", "en_US-lessac-medium.onnx"):
        (tmp_path / name).write_bytes(b"x")
    fake = FakeKokoro()
    monkeypatch.setattr(kokoro_engine, "_load", lambda model, voices: fake)
    monkeypatch.setattr(vc, "engine_ready", lambda engine: True)
    return tmp_path, fake


def voice(folder, **kw):
    v = UIConfig().voice
    v.piper_voices_dir = str(folder)
    for k, value in kw.items():
        setattr(v, k, value)
    return v


def test_kokoro_speaks_at_the_set_speed_and_volume_and_says_how_long_its_sound_is(folder):
    path, fake = folder
    engine = KokoroEngine(str(path), "bf_emma", "en-gb")
    engine.setProperty("rate", 300)                                         # twice the base pace
    engine.setProperty("volume", 0.5)
    played = []
    engine._play = lambda sound, rate: played.append((sound, rate))
    engine.say("Good morning.")
    engine.runAndWait()
    assert fake.asked == [("Good morning.", "bf_emma", pytest.approx(1 / 0.6), "en-gb")]     # Piper's limits, as speed
    sound, rate = played[0]
    assert rate == 24000 and len(sound) == 2400 and sound[0] == int(0.25 * 32767)
    engine._stopped.set()
    assert engine._sound("Stopped.") == (None, 0)
    assert kokoro_engine.speed(KokoroEngine(str(path), "af_heart", "en-us")) > 0


def test_without_its_files_or_its_package_kokoro_says_what_to_do(tmp_path, monkeypatch):
    with pytest.raises(KokoroUnavailable, match="Choose a Kokoro voice again"):
        KokoroEngine(str(tmp_path), "af_heart", "en-us")
    monkeypatch.setattr(vc, "engine_ready", lambda engine: engine != "kokoro")
    assert not any(v.engine == "kokoro" for v in vc.catalog(str(tmp_path)))           # not offered when it cannot speak
    with pytest.raises(KokoroUnavailable, match="not a Kokoro voice"):
        piper_engine.kokoro_engine(str(tmp_path), "af_heart")


def test_each_language_gets_a_voice_of_either_engine_or_silence_and_old_settings_still_work(folder):
    path, _ = folder
    k = voice(path, output_engine="kokoro", kokoro_voice="af_heart")
    assert piper_engine.voice_for(k, "English") == ("kokoro:af_heart", "")
    assert piper_engine.voice_for(k, "German") == ("de_DE-thorsten-medium", "")          # no German Kokoro voice: the Piper one here
    assert piper_engine.voice_for(k, "French") == ("kokoro:ff_siwis", "")                # no French Piper voice: Kokoro's
    name, why = piper_engine.voice_for(k, "Swahili")
    assert name == "" and "no voice for Swahili" in why
    k.piper_voices = {"French": "kokoro:missing_voice"}
    assert piper_engine.voice_for(k, "French")[0] == "" and "not on this computer" in piper_engine.voice_for(k, "French")[1]
    old = voice(path)                                                                     # piper, en_US-lessac-medium: as before
    assert piper_engine.voice_for(old, "English") == ("en_US-lessac-medium", "")
    old.piper_voices = {"Spanish": "kokoro:ef_dora"}
    assert piper_engine.voice_for(old, "Spanish") == ("kokoro:ef_dora", "")


def test_the_factory_makes_the_engine_each_name_asks_for(folder):
    path, fake = folder
    make = piper_engine.engine_factory(voice(path, output_engine="kokoro", kokoro_voice="am_adam"))
    assert make().name == "am_adam" and make("kokoro:ff_siwis")._lang == "fr-fr"
    assert isinstance(piper_engine.engine_factory(voice(path))("kokoro:hf_alpha"), KokoroEngine)


def test_choosing_kokoro_times_it_and_warns_when_this_computer_is_slow(qapp, folder, pump):
    from doc_explainer_ui.gui.widgets.voice.voice_picker import ID, VoicePicker
    path, _ = folder
    speeds = {"kokoro:af_heart": 1.1, "kokoro:am_adam": 3.0}
    p = VoicePicker(str(path), "piper:en_US-lessac-medium", [v for v in vc.listed() if v.engine == "kokoro"],
                    measure=lambda v: speeds[v.id])
    for voice_id, expected in (("kokoro:af_heart", "only just in time (1.1x)"), ("kokoro:am_adam", "3.0x as fast")):
        p.list.setCurrentRow(next(i for i in range(p.list.count()) if p.list.item(i).data(ID) == voice_id))
        p.use()
        assert pump(lambda: expected in p.status.text(), timeout=5)
    p.close()


def test_the_settings_window_saves_a_kokoro_voice_and_opens_on_it(qapp, folder, monkeypatch):
    from unittest.mock import MagicMock
    from doc_explainer_ui.gui.widgets.voice.voice_picker import ID
    from doc_explainer_ui.gui.windows.settings_window import SettingsWindow
    path, _ = folder
    monkeypatch.setattr(UIConfig, "save", lambda self, *a: None)
    config = UIConfig()
    config.voice.piper_voices_dir = str(path)
    window = SettingsWindow(config, MagicMock(get_theme_names=lambda: []))
    picker = window.tts_voice
    picker._measure = None
    picker.list.setCurrentRow(next(i for i in range(picker.list.count()) if picker.list.item(i).data(ID) == "kokoro:bm_george"))
    picker.use()
    window._save()
    assert (config.voice.output_engine, config.voice.kokoro_voice, config.voice.piper_voice) == ("kokoro", "bm_george", "en_US-lessac-medium")
    assert SettingsWindow(config, MagicMock(get_theme_names=lambda: [])).tts_voice.chosen().id == "kokoro:bm_george"
