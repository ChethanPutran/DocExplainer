"""Moonshine (D28 section 7, Z5): a second engine for the microphone. English only; when answers are in another language, or Moonshine is
not installed, Whisper listens and the reader is told so. It is loaded through the same cache as Whisper."""
import wave
from types import SimpleNamespace

import numpy as np
import pytest

from doc_explainer_ui.config import UIConfig
from doc_explainer_ui.gui.widgets.voice import speech_model
from doc_explainer_ui.gui.widgets.voice.speech_model import MoonshineModel, WhisperModelCache, moonshine_choice


@pytest.fixture
def installed(monkeypatch):
    real = speech_model.importlib.util.find_spec
    monkeypatch.setattr(speech_model.importlib.util, "find_spec", lambda name, *a: object() if name == "moonshine_voice" else real(name, *a))


def voice(**kw):
    v = UIConfig().voice
    for k, value in kw.items():
        setattr(v, k, value)
    return v


def test_the_engine_setting_picks_the_model_and_says_when_whisper_listens_instead(installed):
    assert moonshine_choice(voice(), "document") == ("base", "")                           # the default: Whisper, as before
    assert moonshine_choice(voice(input_engine="moonshine", moonshine_model="small"), "English") == ("moonshine:small", "")
    assert moonshine_choice(voice(input_engine="moonshine"), "document") == ("moonshine:tiny", "")
    name, why = moonshine_choice(voice(input_engine="moonshine", whisper_model="small"), "Hindi")
    assert name == "small" and "only English" in why and "Hindi" in why


def test_without_the_package_whisper_listens_and_says_why(monkeypatch):
    real = speech_model.importlib.util.find_spec
    monkeypatch.setattr(speech_model.importlib.util, "find_spec", lambda name, *a: None if name == "moonshine_voice" else real(name, *a))
    name, why = moonshine_choice(voice(input_engine="moonshine"), "English")
    assert name == "base" and "not installed" in why


def test_moonshine_answers_like_whisper_from_the_recorded_clip(tmp_path):
    heard = []

    class Transcriber:
        def transcribe_without_streaming(self, audio, sample_rate):
            heard.append((len(audio), sample_rate))
            return SimpleNamespace(lines=[SimpleNamespace(text=" What is entropy? "), SimpleNamespace(text=" "), SimpleNamespace(text="Explain it.")])

    path = tmp_path / "clip.wav"
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(16000)
        w.writeframes((np.sin(np.arange(8000) / 5) * 8000).astype("<i2").tobytes())
    assert MoonshineModel(Transcriber()).transcribe(str(path), fp16=False) == {"text": "What is entropy? Explain it.", "segments": []}
    assert heard == [(8000, 16000)]


def test_the_shared_cache_loads_moonshine_by_its_name(monkeypatch):
    loaded = []
    monkeypatch.setattr(speech_model, "_load_moonshine", lambda size: loaded.append(size) or "moonshine model")
    cache = WhisperModelCache(loader=speech_model._default_loader, idle_unload_s=0)
    cache.start_loading("moonshine:small")
    with cache.use("moonshine:small", timeout=5) as model:
        assert model == "moonshine model"
    assert loaded == ["small"]
    cache.close()


def test_the_microphone_uses_the_choice_and_its_note_shows(qapp, installed, monkeypatch):
    from doc_explainer_ui.gui.widgets.voice.voice_input import VoiceInput
    language = ["English"]
    widget = VoiceInput(voice_config=voice(input_engine="moonshine"), answer_language=lambda: language[0])
    assert widget._model_name() == "moonshine:tiny" and widget._listening() == "Listening..."
    language[0] = "German"
    assert widget._model_name() == "base" and "only English" in widget._listening()


def test_settings_saves_the_listening_engine(qapp, installed, monkeypatch):
    from unittest.mock import MagicMock
    from doc_explainer_ui.gui.windows import settings_window
    monkeypatch.setattr(settings_window.importlib.util, "find_spec", lambda name, *a: object())
    monkeypatch.setattr(UIConfig, "save", lambda self, *a: None)
    config = UIConfig()
    window = settings_window.SettingsWindow(config, MagicMock(get_theme_names=lambda: []))
    box = window.stt_engine
    assert box.currentData() == "whisper"
    box.setCurrentIndex(box.findData("moonshine:medium"))
    window._save()
    assert (config.voice.input_engine, config.voice.moonshine_model, config.voice.whisper_model) == ("moonshine", "medium", "base")
    again = settings_window.SettingsWindow(config, MagicMock(get_theme_names=lambda: [])).stt_engine
    assert again.currentData() == "moonshine:medium"
    again.setCurrentIndex(again.findData("whisper"))
    window.stt_engine = again
    window._save()
    assert (config.voice.input_engine, config.voice.moonshine_model) == ("whisper", "medium")
