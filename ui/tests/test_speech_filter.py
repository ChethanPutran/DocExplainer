"""Noise must not become words, and the voice that answers is the one that was chosen."""
from types import SimpleNamespace

import numpy as np
import pytest

from doc_explainer_ui.config import UIConfig, VoiceConfig
from doc_explainer_ui.gui.widgets.voice import piper_engine
from doc_explainer_ui.gui.widgets.voice.speech_filter import MIN_VOICED, spoken_text, voiced_seconds

RATE = 44100
T = np.arange(2 * RATE) / RATE
RANDOM = np.random.default_rng(0)
ROOM = RANDOM.normal(size=len(T)) * 60


def seconds(sound):
    return voiced_seconds(np.clip(sound + ROOM, -32767, 32767).astype(np.int16).tobytes(), RATE)


def vowel(pitch, start, length):
    """What a throat makes: a pitch and its overtones, for a moment."""
    wave = sum(np.sin(2 * np.pi * pitch * k * T) / k for k in range(1, 12))
    return wave * 3000 * ((T > start) & (T < start + length))


def typing():
    out = np.zeros(len(T))
    for at in range(RATE // 2, 3 * RATE // 2, RATE // 9):
        out[at:at + 800] += RANDOM.normal(size=800) * np.exp(-np.arange(800) / 150) * 9000
    return out


@pytest.mark.parametrize("sound", [np.zeros(len(T)), typing(), RANDOM.normal(size=len(T)) * 2000,
                                   RANDOM.normal(size=len(T)) * 3000 * np.sin(np.pi * T / 2) ** 2,
                                   sum(np.sin(2 * np.pi * 50 * k * T) / k for k in range(1, 7)) * 3000],
                         ids=["silence", "typing", "fan", "breathing", "mains hum"])
def test_noises_have_no_voice_in_them(sound):
    assert seconds(sound) < MIN_VOICED


@pytest.mark.parametrize("pitch", [90, 130, 220, 320])
def test_a_voice_is_found_even_in_a_short_word(pitch):
    assert seconds(vowel(pitch, 0.6, 0.2)) >= MIN_VOICED


def test_a_clip_too_short_to_judge_is_no_voice():
    assert voiced_seconds(b"", RATE) == voiced_seconds(b"\0" * 100, RATE) == 0.0


def test_words_the_model_doubts_are_dropped_and_the_others_kept():
    doubt = {"text": " Thank you.", "no_speech_prob": 0.73}
    sure = {"text": " What is a Hopfield network?", "no_speech_prob": 0.11}
    assert spoken_text({"text": "...", "segments": [doubt]}) == ""
    assert spoken_text({"text": "...", "segments": [sure, doubt]}) == "What is a Hopfield network?"
    assert spoken_text({"text": " Yes. "}) == "Yes."


# ----------------------------------------------------------------------------- the voice that answers
def test_piper_is_the_default_and_its_absence_is_said_not_covered_up_by_the_system_voice(tmp_path, monkeypatch):
    monkeypatch.setattr(piper_engine, "_system_engine", lambda: "espeak")
    voice = VoiceConfig(piper_voices_dir=str(tmp_path))
    assert voice.output_engine == "piper"
    with pytest.raises(FileNotFoundError, match="Settings > Voice"):
        piper_engine.engine_factory(voice)()
    voice.output_engine = "auto"
    assert piper_engine.engine_factory(voice)() == "espeak"


def test_a_voice_is_loaded_once_and_a_changed_setting_applies(tmp_path, monkeypatch):
    loads = []
    monkeypatch.setattr("piper.PiperVoice.load", lambda path: loads.append(path) or SimpleNamespace())
    monkeypatch.setattr(piper_engine, "_system_engine", lambda: "espeak")
    piper_engine._load.cache_clear()
    (tmp_path / "en.onnx").touch()
    voice = VoiceConfig(piper_voices_dir=str(tmp_path), piper_voice="en")
    make = piper_engine.engine_factory(voice)
    assert isinstance(make(), piper_engine.PiperEngine) and make() and len(loads) == 1
    voice.output_engine = "system"
    assert make() == "espeak"
    piper_engine._load.cache_clear()


def test_the_speaking_voice_is_chosen_in_the_settings(qapp, tmp_path, monkeypatch):
    from unittest.mock import MagicMock
    from doc_explainer_ui.gui.windows.settings_window import SettingsWindow

    for name in ("en_A", "en_B"):
        (tmp_path / f"{name}.onnx").touch()
    config = UIConfig()
    config.voice.piper_voices_dir, config.voice.piper_voice = str(tmp_path), "en_A"
    monkeypatch.setattr(UIConfig, "save", lambda self, *a: None)

    def choose(voice_id):
        window = SettingsWindow(config, MagicMock(get_theme_names=lambda: []))
        picker = window.tts_voice
        picker.list.setCurrentRow(next(i for i in range(picker.list.count()) if picker.list.item(i).data(ID) == voice_id))
        picker.use()                                             # on this computer already: nothing to download
        window._save()
        return config.voice.output_engine, config.voice.piper_voice

    from doc_explainer_ui.gui.widgets.voice.voice_picker import ID
    assert choose("piper:en_B") == ("piper", "en_B")
    assert choose("system:") == ("system", "en_B")
    assert choose("piper:en_A") == ("piper", "en_A")
