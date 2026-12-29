"""Speech online (D27, Y4/Y5) in the app: the recorded question and the sentences go through the service, nothing local is loaded or used
instead, and switching to online asks first."""
import io
import queue
import wave
from types import SimpleNamespace

import numpy as np
import pytest

from doc_explainer_ui.config import UIConfig


def wav(samples, rate=22050, channels=1) -> bytes:
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setnchannels(channels), w.setsampwidth(2), w.setframerate(rate)
        w.writeframes(np.asarray(samples, dtype=np.int16).tobytes())
    return out.getvalue()


def online_voice(**kw):
    voice = UIConfig().voice
    voice.input_where = voice.output_where = "online"
    for k, v in kw.items():
        setattr(voice, k, v)
    return voice


# ---------------------------------------------------------------------- speech to text
def test_an_online_recording_goes_to_the_service_and_whisper_is_never_loaded(qapp, monkeypatch):
    from doc_explainer_ui.gui.widgets.voice import voice_input
    from doc_explainer_ui.gui.widgets.voice.online_speech import OnlineModels

    class NoWhisper:
        def configure(self, **kw):                     # how long an idle model is kept: nothing is loaded
            pass

        def __getattr__(self, name):
            raise AssertionError(f"the Whisper cache was used ({name}) while speech to text is online")
    monkeypatch.setattr(voice_input, "get_model_cache", lambda: NoWhisper())
    sent = []
    widget = voice_input.VoiceInput(voice_config=online_voice(preload_model=True),
                                    transcribe=lambda audio, language: sent.append(audio) or "what is a tensor")
    models = widget._models()
    assert isinstance(models, OnlineModels) and models.is_ready("base")

    thread = voice_input.ListeningThread("base", cache=models)
    heard = []
    thread.text_recognized.connect(heard.append)
    pending = queue.Queue()
    pending.put(SimpleNamespace(get_wav_data=lambda: b"RIFF the clip"))
    pending.put(None)
    thread._transcribe_loop(pending)
    assert sent == [b"RIFF the clip"] and heard == ["what is a tensor"]


def test_online_without_the_service_says_so_instead_of_using_whisper(qapp, monkeypatch):
    from doc_explainer_ui.gui.widgets.voice import voice_input
    widget = voice_input.VoiceInput(voice_config=online_voice())
    with pytest.raises(RuntimeError, match="needs the service"):
        widget._models()
    local = UIConfig().voice
    assert voice_input.VoiceInput(voice_config=local, transcribe=lambda a, l: "x")._models() is None   # local = the Whisper cache


# ---------------------------------------------------------------------- reading aloud
def test_online_reading_uses_the_service_for_every_language_and_never_a_local_voice(tmp_path, monkeypatch):
    from doc_explainer_ui.gui.widgets.voice import piper_engine
    from doc_explainer_ui.gui.widgets.voice.online_speech import OnlineEngine

    monkeypatch.setattr(piper_engine, "PiperEngine", lambda path: pytest.fail("a Piper voice was loaded while reading aloud is online"))
    monkeypatch.setattr(piper_engine, "_system_engine", lambda: pytest.fail("the system voice was used while reading aloud is online"))
    voice = online_voice(piper_voices_dir=str(tmp_path), output_engine="auto")
    assert piper_engine.voice_for(voice, "German") == ("", "")                  # no Piper voice needed
    engine = piper_engine.engine_factory(voice, say=lambda text: wav([1000, -1000] * 100))()
    assert isinstance(engine, OnlineEngine)
    with pytest.raises(RuntimeError, match="needs the service"):
        piper_engine.engine_factory(voice)()

    def broken(text):
        raise ConnectionError("no network")
    failing = piper_engine.engine_factory(voice, say=broken)()
    failing.say("Hello.")
    with pytest.raises(ConnectionError):                                        # said, not replaced by a local voice
        failing.runAndWait()


def test_the_sound_the_service_sends_is_played_at_its_rate_and_the_set_volume(monkeypatch):
    from doc_explainer_ui.gui.widgets.voice.online_speech import OnlineEngine, read_wav
    played = []
    engine = OnlineEngine(lambda text: wav([[1000, 3000]] * 50, rate=24000, channels=2))
    engine._play = lambda sound, rate: played.append((sound.copy(), rate))
    engine.setProperty("volume", 0.5)
    engine.say("Hello there.")
    engine.runAndWait()
    sound, rate = played[0]
    assert rate == 24000 and len(sound) == 50 and sound[0] == 1000                # stereo mixed to mono, then halved
    with pytest.raises(ValueError, match="16-bit"):
        out = io.BytesIO()
        with wave.open(out, "wb") as w:
            w.setnchannels(1), w.setsampwidth(1), w.setframerate(8000), w.writeframes(b"\x80" * 10)
        read_wav(out.getvalue())


# ---------------------------------------------------------------------- the Settings rows
INFO = SimpleNamespace(provider="airouter", transcription_model="openai/whisper-1", speech_model="openai/tts-1", voice="alloy",
                       price_per_hour=0.36, price_per_million_characters=15.0)


def choose_online(box, pump):
    box.setCurrentIndex(box.findData("online"))
    box.activated.emit(box.currentIndex())
    pump(lambda: box.isEnabled(), timeout=5)


def test_going_online_asks_first_says_what_is_sent_and_a_no_changes_nothing(qapp, pump):
    from doc_explainer_ui.gui.widgets.voice.where_box import WhereBox
    asked, answer = [], [False]
    box = WhereBox("input", "local", "On this computer", lambda: INFO, ask=lambda t, text: asked.append(text) or answer[0])
    choose_online(box, pump)
    assert pump(lambda: asked, timeout=5)
    assert "recorded sound of each question" in asked[0] and "airouter (openai/whisper-1)" in asked[0] and "0.36 $ for an hour" in asked[0]
    assert box.where() == "local" and box.currentData() == "local"
    answer[0] = True
    choose_online(box, pump)
    assert pump(lambda: box.where() == "online", timeout=5) and box.currentData() == "online"
    box.setCurrentIndex(box.findData("local"))
    box.activated.emit(box.currentIndex())
    assert box.where() == "local"                                               # back to this computer: nothing to ask


def test_a_provider_without_speech_or_no_service_is_told_and_stays_local(qapp, pump):
    from doc_explainer_ui.gui.widgets.voice.where_box import WhereBox
    told = []
    none = SimpleNamespace(**{**vars(INFO), "speech_model": None})
    box = WhereBox("output", "local", "On this computer", lambda: none, ask=lambda t, x: pytest.fail("asked"), tell=lambda t, x: told.append(x))
    choose_online(box, pump)
    assert pump(lambda: told, timeout=5) and "offers no reading answers aloud" in told[0] and box.where() == "local"
    offline = WhereBox("output", "local", "On this computer", None, tell=lambda t, x: told.append(x))
    choose_online(offline, pump)
    assert "not connected" in told[-1] and offline.where() == "local"


def test_the_settings_window_saves_where_speech_runs(qapp, monkeypatch, pump):
    from unittest.mock import MagicMock
    from doc_explainer_ui.gui.windows.settings_window import SettingsWindow
    monkeypatch.setattr(UIConfig, "save", lambda self, *a: None)
    config = UIConfig()
    window = SettingsWindow(config, MagicMock(get_theme_names=lambda: []), client=MagicMock(speech_info=lambda: INFO))
    window.tts_where._ask = lambda t, x: True
    choose_online(window.tts_where, pump)
    assert pump(lambda: window.tts_where.where() == "online", timeout=5)
    window._save()
    assert (config.voice.input_where, config.voice.output_where) == ("local", "online")


# ---------------------------------------------------------------------- searching (embeddings, Y2)
EMB = SimpleNamespace(where="local", name="all-MiniLM-L6-v2", provider="airouter", model="openai/text-embedding-3-small", documents=3,
                      stale=0, characters=400000, price_per_million_tokens=0.02, estimate=0.002, redo={})


def test_searching_online_asks_with_what_is_sent_and_the_estimate_and_switches_the_service(qapp, pump):
    from doc_explainer_ui.gui.widgets.voice.where_box import WhereBox, embedding_question
    asked, applied, answer = [], [], [False]
    box = WhereBox("search", "local", "On this computer", lambda: EMB, title="Searching documents", question=embedding_question,
                   apply=lambda target: applied.append(target) or "ok", ask=lambda t, text: asked.append(text) or answer[0])
    choose_online(box, pump)
    assert pump(lambda: asked, timeout=5)
    assert "every question" in asked[0] and "3 documents you have (400,000 characters)" in asked[0] and "about 0.0020 $" in asked[0]
    assert applied == [] and box.where() == "local"                                 # a no: the service was not asked to switch
    answer[0] = True
    choose_online(box, pump)
    assert pump(lambda: box.where() == "online", timeout=5) and applied == ["online"]
    box.setCurrentIndex(box.findData("local"))                                      # back: asked too (everything is embedded again)
    box.activated.emit(box.currentIndex())
    assert pump(lambda: box.where() == "local", timeout=5) and applied == ["online", "local"] and "costs nothing" in asked[-1]


def test_the_settings_window_shows_where_the_service_searches(qapp, monkeypatch, pump):
    from unittest.mock import MagicMock
    from doc_explainer_ui.gui.windows.settings_window import SettingsWindow
    window = SettingsWindow(UIConfig(), MagicMock(get_theme_names=lambda: []),
                            client=MagicMock(embeddings=lambda: SimpleNamespace(**{**vars(EMB), "where": "online"})))
    assert pump(lambda: window.search_where.where() == "online" and window.search_where.isEnabled(), timeout=5)
