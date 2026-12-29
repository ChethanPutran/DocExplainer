"""Choosing a voice (D28 Z2): the list is data, filters narrow it, a voice is downloaded only when asked and only if its checksum matches."""
import hashlib
import io
import re
import threading
import time

import pytest

from doc_explainer_ui.gui.utils import voice_catalog as vc


def voice(name, language="English", accent="United States", gender="female", payload=b"onnx bytes", config=b"{}", sha=None):
    files = (vc.VoiceFile(f"https://huggingface.co/rhasspy/piper-voices/resolve/main/x/{name}.onnx", len(payload),
                          sha or hashlib.sha256(payload).hexdigest()),
             vc.VoiceFile(f"https://huggingface.co/rhasspy/piper-voices/resolve/main/x/{name}.onnx.json", len(config),
                          hashlib.sha256(config).hexdigest()))
    return vc.Voice(id=f"piper:{name}", engine="piper", name=name, label=name.split("-")[1].title(), language=language, accent=accent,
                    gender=gender, files=files)


def server(content):
    """A fake fetch: each address gives its bytes; it records what was asked."""
    asked = []

    def fetch(url):
        asked.append(url)
        return io.BytesIO(content[url.rsplit("/", 1)[-1]])
    fetch.asked = asked
    return fetch


# ---------------------------------------------------------------------- the list
def test_every_listed_voice_says_what_it_is_and_where_it_comes_from():
    voices = vc.listed()
    assert len(voices) >= 40 and len({v.id for v in voices}) == len(voices)
    for v in voices:
        assert v.engine in ("piper", "kokoro") and v.id == f"{v.engine}:{v.name}" and v.language and v.accent and v.gender in ("female", "male")
        if v.engine == "piper":
            assert [f.filename for f in v.files] == [f"{v.name}.onnx", f"{v.name}.onnx.json"] and not v.lang
            assert all(f.url.startswith("https://huggingface.co/rhasspy/piper-voices/resolve/main/") for f in v.files)
        else:                                                    # one model and one file of all voices, shared by every Kokoro voice
            assert [f.filename for f in v.files] == ["kokoro-v1.0.int8.onnx", "voices-v1.0.bin"] and v.lang
            assert all(f.url.startswith("https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/") for f in v.files)
        for f in v.files:
            assert f.size > 0 and re.fullmatch(r"[0-9a-f]{64}", f.sha256)
    kokoro = [v for v in voices if v.engine == "kokoro"]
    assert len(kokoro) == 46 and not any("santa" in v.name or v.name.startswith("j") for v in kokoro)
    heart = vc.by_id(voices)["kokoro:af_heart"]
    assert (heart.language, heart.accent, heart.gender, heart.lang) == ("English", "United States", "female", "en-us")
    assert {"English", "German", "Hindi", "French"} <= set(vc.values(voices, "language"))
    lessac = vc.by_id(voices)["piper:en_US-lessac-medium"]                        # today's default voice is in the list
    assert (lessac.accent, lessac.gender) == ("United States", "female")


def test_filters_narrow_the_list_and_a_voice_put_in_by_hand_stays_in_sight(tmp_path):
    (tmp_path / "mine.onnx").touch()
    voices = vc.catalog(str(tmp_path), [voice("en_US-amy-medium"), voice("en_GB-alan-medium", accent="Great Britain", gender="male"),
                                        voice("de_DE-kerstin-medium", language="German", accent="Germany")])
    assert [v.name for v in voices][-1] == "mine" and not voices[-1].listed and vc.installed(voices[-1], str(tmp_path))
    assert [v.name for v in vc.choices(voices, "English", gender="male")] == ["en_GB-alan-medium", "mine"]
    assert [v.name for v in vc.choices(voices, "English", "United States")] == ["en_US-amy-medium", "mine"]
    assert vc.values(vc.choices(voices, "English"), "accent") == ["Great Britain", "United States"]


# ---------------------------------------------------------------------- downloading
def test_a_voice_is_kept_only_when_every_file_matches_its_checksum(tmp_path):
    good = voice("en_US-amy-medium")
    fetch = server({"en_US-amy-medium.onnx": b"onnx bytes", "en_US-amy-medium.onnx.json": b"{}"})
    seen = []
    vc.download(good, str(tmp_path), lambda done, total: seen.append((done, total)), fetch=fetch)
    assert vc.installed(good, str(tmp_path)) and seen[-1] == (good.size, good.size) and len(fetch.asked) == 2

    bad = voice("en_US-joe-medium", sha="0" * 64)
    with pytest.raises(vc.VoiceDownloadError, match="did not match its checksum"):
        vc.download(bad, str(tmp_path), fetch=server({"en_US-joe-medium.onnx": b"onnx bytes", "en_US-joe-medium.onnx.json": b"{}"}))
    assert sorted(p.name for p in tmp_path.iterdir()) == ["en_US-amy-medium.onnx", "en_US-amy-medium.onnx.json"]   # nothing of joe


def test_a_second_file_that_fails_takes_the_first_away_too_and_a_cancel_leaves_nothing(tmp_path):
    v = voice("en_US-ryan-medium", gender="male")

    def broken(url):
        if url.endswith(".json"):
            raise OSError("connection reset")
        return io.BytesIO(b"onnx bytes")
    with pytest.raises(vc.VoiceDownloadError, match="connection reset.*Check the network"):
        vc.download(v, str(tmp_path), fetch=broken)
    assert list(tmp_path.iterdir()) == []                                         # half a voice is no voice
    with pytest.raises(vc.DownloadCancelled):
        vc.download(v, str(tmp_path), cancelled=lambda: True,
                    fetch=server({"en_US-ryan-medium.onnx": b"onnx bytes", "en_US-ryan-medium.onnx.json": b"{}"}))
    assert list(tmp_path.iterdir()) == []


# ---------------------------------------------------------------------- the picker
@pytest.fixture
def picker(qapp, tmp_path):
    from doc_explainer_ui.gui.widgets.voice.voice_picker import VoicePicker
    voices = [voice("en_US-amy-medium"), voice("en_GB-alan-medium", accent="Great Britain", gender="male")]
    (tmp_path / "en_US-amy-medium.onnx").touch()
    (tmp_path / "en_US-amy-medium.onnx.json").touch()
    calls = {"download": [], "speak": []}

    def download(v, folder, progress, cancelled):
        calls["download"].append(v.id)
        for f in v.files:
            (tmp_path / f.filename).write_bytes(b"x")
        progress(v.size, v.size)

    def speak(v, stop):
        calls["speak"].append(v.id)

    p = VoicePicker(str(tmp_path), "piper:en_US-amy-medium", voices, download=download, speak=speak)
    p.calls = calls
    yield p
    p.close()


def rows(p):
    return [p.list.item(i).text() for i in range(p.list.count())]


def select(p, voice_id):
    from doc_explainer_ui.gui.widgets.voice.voice_picker import ID
    p.list.setCurrentRow(next(i for i in range(p.list.count()) if p.list.item(i).data(ID) == voice_id))


def wait(pump, check):
    assert pump(check, timeout=5)


def test_the_picker_shows_what_is_on_this_computer_and_downloads_only_when_asked(picker, pump):
    assert picker.calls["download"] == []                                       # opening it downloads nothing
    assert picker.language.currentData() == "English"                           # it opens on the chosen voice's language
    text = rows(picker)
    assert any(t.startswith("Amy") and "on this computer" in t and "(chosen)" in t for t in text)
    assert any(t.startswith("Alan") and "MB to download" in t for t in text)
    picker.gender.setCurrentIndex(picker.gender.findData("male"))
    assert [t.split("  —")[0] for t in rows(picker)] == ["Alan"]

    select(picker, "piper:en_GB-alan-medium")
    picker.play()                                                               # downloads, then plays
    wait(pump, lambda: picker.calls["speak"] == ["piper:en_GB-alan-medium"] and not picker._busy)
    assert picker.calls["download"] == ["piper:en_GB-alan-medium"] and picker.chosen().name == "en_US-amy-medium"   # Play chooses nothing
    picker.use()
    assert picker.chosen().name == "en_GB-alan-medium" and picker.calls["download"] == ["piper:en_GB-alan-medium"]  # not again


def test_a_failed_download_is_said_and_chooses_nothing(qapp, tmp_path, pump):
    from doc_explainer_ui.gui.widgets.voice.voice_picker import VoicePicker

    def download(v, folder, progress, cancelled):
        raise vc.VoiceDownloadError("en_GB-alan-medium.onnx did not match its checksum, so it was removed.")
    p = VoicePicker(str(tmp_path), "system:", [voice("en_GB-alan-medium", accent="Great Britain", gender="male")], download=download)
    select(p, "piper:en_GB-alan-medium")
    p.use()
    wait(pump, lambda: "did not match its checksum" in p.status.text())
    assert p.chosen().id == "system:"
    p.close()


def test_stop_stops_the_sample_and_closing_cancels_a_download(qapp, tmp_path, monkeypatch, pump):
    from doc_explainer_ui.gui.widgets.voice import piper_engine

    class Engine:
        props, stopped = {}, threading.Event()

        def __init__(self, path):
            Engine.path = path

        def setProperty(self, k, v):
            Engine.props[k] = v

        def say(self, text):
            Engine.text = text

        def runAndWait(self):
            Engine.stopped.wait(5)

        def stop(self):
            Engine.stopped.set()
    monkeypatch.setattr(piper_engine, "PiperEngine", Engine)
    speak = piper_engine.sample_speaker(str(tmp_path), lambda: 180, lambda: 0.5)
    stop = threading.Event()
    worker = threading.Thread(target=speak, args=(voice("en_US-amy-medium"), stop))
    worker.start()
    time.sleep(0.2)
    stop.set()
    worker.join(3)
    assert not worker.is_alive() and Engine.text == vc.SAMPLE and Engine.props == {"rate": 180, "volume": 0.5}
    assert Engine.path.name == "en_US-amy-medium.onnx"

    from doc_explainer_ui.gui.widgets.voice.voice_picker import VoicePicker
    seen = {}

    def slow(v, folder, progress, cancelled):
        while not cancelled():
            time.sleep(0.01)
        seen["cancelled"] = True
        raise vc.DownloadCancelled()
    p = VoicePicker(str(tmp_path), "system:", [voice("en_GB-alan-medium", accent="Great Britain", gender="male")], download=slow)
    select(p, "piper:en_GB-alan-medium")
    p.use()
    p.close_down()
    wait(pump, lambda: seen.get("cancelled") and "cancelled" in p.status.text())
    p.close()
