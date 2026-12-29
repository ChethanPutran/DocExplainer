"""Models fetched the first time they are needed (D26 X7): the reader sees what is downloaded and how large it is, and without a network a
message that says what to do instead of the library's words."""
import pytest

from doc_explainer_ui.config import UIConfig
from doc_explainer_ui.gui.widgets.voice import speech_model
from doc_explainer_ui.gui.widgets.voice.speech_model import ModelLoadError, WhisperModelCache


def test_sizes_come_from_the_packaged_list():
    assert speech_model.size_mb("base") == 148 and speech_model.size_mb("medium") == 1531
    assert speech_model.size_mb("moonshine:tiny") == 45 and speech_model.size_mb("moonshine:medium") is None


def test_a_model_on_this_computer_needs_no_note_and_one_missing_says_its_size(monkeypatch):
    monkeypatch.setattr(speech_model, "downloaded", lambda name: name == "base")
    assert speech_model.download_note("base") == ""
    assert speech_model.download_note("small") == "downloading the speech model Whisper small, 486 MB, only this once"
    assert speech_model.download_note("moonshine:small") == "downloading the speech model Moonshine small, only this once"


def test_the_cache_is_asked_without_any_network_call(monkeypatch):
    import huggingface_hub
    asked = []
    monkeypatch.setattr(huggingface_hub, "try_to_load_from_cache", lambda repo, name: asked.append((repo, name)) or None)
    assert not speech_model.downloaded("small") and asked == [("Systran/faster-whisper-small", "model.bin")]


def test_without_a_network_the_first_download_says_what_to_do(monkeypatch):
    monkeypatch.setattr(speech_model, "downloaded", lambda name: False)
    monkeypatch.setattr(speech_model, "_load_model", lambda name: (_ for _ in ()).throw(ConnectionError("no route")))
    cache = WhisperModelCache(loader=speech_model._default_loader, idle_unload_s=0)
    with pytest.raises(ModelLoadError) as raised:
        cache.wait_ready("small", timeout=5)
    assert str(raised.value) == ("The speech model Whisper small (486 MB) is not on this computer and could not be downloaded (ConnectionError). "
                                 "Connect to the internet once and press the microphone again, or choose speech to text online in Settings > Voice.")
    cache.close()


def test_a_model_already_here_keeps_its_own_error(monkeypatch):
    monkeypatch.setattr(speech_model, "downloaded", lambda name: True)
    monkeypatch.setattr(speech_model, "_load_model", lambda name: (_ for _ in ()).throw(RuntimeError("bad card")))
    with pytest.raises(RuntimeError, match="bad card"):
        speech_model._default_loader("base")


def test_the_microphone_status_says_what_is_downloaded(qapp, monkeypatch):
    from doc_explainer_ui.gui.widgets.voice import voice_input
    monkeypatch.setattr(voice_input, "download_note", lambda name: f"downloading the speech model Whisper {name}, 148 MB, only this once")
    widget = voice_input.VoiceInput(voice_config=UIConfig().voice)
    widget.is_recording, widget._mic_ready, widget._model_ready = True, True, False
    widget._refresh_status()
    assert "downloading the speech model Whisper base, 148 MB, only this once; what you say is kept" in widget.status_label.text()
