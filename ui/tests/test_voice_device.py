"""Voice input uses a GPU only where ctranslate2 sees one; one that fails when the model first runs falls back to the CPU
(``test_speech_model.py``). Torch is not asked any more (D26 X3)."""
import sys
import types

import pytest

from doc_explainer_ui.gui.widgets.voice import voice_input as vi


def fake_ctranslate2(monkeypatch, gpus=1, probe=None):
    count = probe or (lambda: gpus)
    monkeypatch.setitem(sys.modules, "ctranslate2", types.SimpleNamespace(get_cuda_device_count=count))


@pytest.fixture(autouse=True)
def _no_override(monkeypatch):
    monkeypatch.delenv("DOC_EXPLAINER_WHISPER_DEVICE", raising=False)


def test_a_gpu_ctranslate2_sees_is_tried_and_none_means_cpu(monkeypatch):     # the MX350 (6.1) runs ctranslate2's int8
    fake_ctranslate2(monkeypatch, gpus=1)
    assert vi.pick_device() == "cuda"
    fake_ctranslate2(monkeypatch, gpus=0)
    assert vi.pick_device() == "cpu"


def test_probing_errors_fall_back_to_cpu(monkeypatch):
    fake_ctranslate2(monkeypatch, probe=lambda: (_ for _ in ()).throw(RuntimeError("driver exploded")))
    assert vi.pick_device() == "cpu"


def test_torch_is_not_imported_to_choose(monkeypatch):
    fake_ctranslate2(monkeypatch, gpus=1)
    monkeypatch.setitem(sys.modules, "torch", None)                 # importing it would fail
    assert vi.pick_device() == "cuda"


def test_environment_override_wins(monkeypatch):
    fake_ctranslate2(monkeypatch, gpus=0)
    monkeypatch.setenv("DOC_EXPLAINER_WHISPER_DEVICE", "cuda")
    assert vi.pick_device() == "cuda"
    monkeypatch.setenv("DOC_EXPLAINER_WHISPER_DEVICE", "nonsense")
    assert vi.pick_device() == "cpu"          # ignored, normal detection applies


def test_audio_stats_reports_real_duration_and_level():
    import math
    import struct

    import speech_recognition as sr

    rate = 16000
    tone = b"".join(struct.pack("<h", int(8000 * math.sin(2 * math.pi * 440 * i / rate))) for i in range(rate * 2))
    seconds, rms, peak = vi.audio_stats(sr.AudioData(tone, rate, 2))
    assert seconds == pytest.approx(2.0)                 # NOT 4.0: samples are 2 bytes wide
    assert rms == pytest.approx(8000 / math.sqrt(2), rel=0.02) and peak == pytest.approx(8000, rel=0.01)

    silence = vi.audio_stats(sr.AudioData(b"\x00\x00" * rate, rate, 2))
    assert silence[0] == pytest.approx(1.0) and silence[1] == 0 and silence[2] == 0   # a muted mic looks like this
