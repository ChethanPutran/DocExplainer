"""Speech through the provider (D27 section 4, Y4/Y5): what is sent, what comes back, what it cost, and what is said when it fails."""
import base64
import io
import wave

import httpx
import pytest
from fastapi.testclient import TestClient

from doc_explainer.api import ApiSettings, create_app
from doc_explainer.api.service import DocumentApiService
from doc_explainer.orchestrator import System, SystemConfig

from fakes import Brain, HashingEmbedder
from test_api import rpc

LISTING = {"openai/whisper-1": {"id": "openai/whisper-1", "type": "transcription", "pricing": {"audio_second": "0.0001"}},
           "openai/tts-1": {"id": "openai/tts-1", "type": "speech", "pricing": {"character": "0.000015"}}}


def wav(seconds: float, rate: int = 16000) -> bytes:
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(rate)
        w.writeframes(b"\x00\x00" * int(seconds * rate))
    return out.getvalue()


class Provider:
    """A fake of the provider's two endpoints; it keeps what each request carried."""

    def __init__(self):
        self.sent, self.fail = [], None

    def __call__(self, url, headers=None, timeout=None, **body):
        self.sent.append({"url": url, "headers": headers, **body})
        if self.fail == "network":
            raise httpx.ConnectError("no route")
        request = httpx.Request("POST", url)
        if self.fail == "refused":
            return httpx.Response(401, text="invalid key", request=request)
        if url.endswith("/audio/transcriptions"):
            return httpx.Response(200, json={"text": " What is a tensor? "}, request=request)
        return httpx.Response(200, content=wav(0.5, 22050), request=request)


@pytest.fixture
def env(tmp_path, monkeypatch):
    for name in ("DOC_EXPLAINER_LLM_PROVIDER", "DOC_EXPLAINER_LLM_MODEL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("AIROUTER_API_KEY", "secret-value")
    file = tmp_path / "llm_config.yaml"
    file.write_text("llm:\n  provider: airouter\n")
    system = System(SystemConfig(data_dir=tmp_path / "s"), llm=Brain(), embedder=HashingEmbedder())
    service = DocumentApiService(system, ApiSettings(data_dir=tmp_path / "a", llm_config_path=str(file)))
    provider = Provider()
    service.speech._post = provider
    service.llm.listing = lambda name: LISTING
    yield TestClient(create_app(service=service, settings=service._settings)), service, provider, file
    service.close()


def test_a_recorded_question_becomes_text_and_its_cost_is_recorded_without_the_sound(env):
    client, service, provider, _ = env
    r = client.post("/v1/speech/transcribe", json={"audio_b64": base64.b64encode(wav(3.0)).decode(), "language": "en"})
    assert r.status_code == 200 and r.json() == {"text": "What is a tensor?"}
    sent = provider.sent[-1]
    assert sent["url"] == "https://api.airouter.in/v1/audio/transcriptions" and sent["headers"] == {"Authorization": "Bearer secret-value"}
    assert sent["data"] == {"model": "openai/whisper-1", "response_format": "json", "language": "en"}
    assert sent["files"]["file"][1] == wav(3.0)
    rows = service._sys.usage._db.execute("SELECT user_id, activity, provider, model, input_tokens, output_tokens, cost FROM requests").fetchall()
    assert rows == [("default", "speech", "airouter", "openai/whisper-1", 0, 0, pytest.approx(0.0003))]
    assert "secret-value" not in r.text


def test_a_sentence_is_read_aloud_as_a_wav_over_rest_and_rpc(env):
    client, service, provider, _ = env
    r = client.post("/v1/speech/say", json={"text": "Hello there."})
    assert r.status_code == 200 and base64.b64decode(r.json()["audio_b64"]) == wav(0.5, 22050)
    assert provider.sent[-1]["json"] == {"model": "openai/tts-1", "input": "Hello there.", "voice": "alloy", "response_format": "wav"}
    r = rpc(client, "speech.say", {"text": "Again.", "voice": "nova"})
    assert base64.b64decode(r.json()["result"]["audio_b64"])[:4] == b"RIFF" and provider.sent[-1]["json"]["voice"] == "nova"
    costs = [c for (c,) in service._sys.usage._db.execute("SELECT cost FROM requests ORDER BY id")]
    assert costs == [pytest.approx(12 * 0.000015), pytest.approx(6 * 0.000015)]           # characters times the listed price
    info = rpc(client, "speech.get").json()["result"]
    assert info["provider"] == "airouter" and info["price_per_hour"] == pytest.approx(0.36)
    assert info["price_per_million_characters"] == pytest.approx(15.0)


def test_a_streamed_wav_is_measured_by_its_sound_not_its_header():
    """Providers stream speech: the header's length is 0xFFFFFFFF (seen from AIRouter's openai/tts-1, 2026-12-29)."""
    from doc_explainer.api.speech import wav_seconds
    data = bytearray(wav(1.5, 24000))
    at = data.find(b"data")
    data[at + 4:at + 8] = b"\xff\xff\xff\xff"
    data[4:8] = b"\xff\xff\xff\xff"
    assert wav_seconds(bytes(data)) == pytest.approx(1.5)


def test_failures_say_why_and_nothing_is_recorded(env, monkeypatch):
    client, service, provider, file = env
    audio = base64.b64encode(wav(1.0)).decode()
    provider.fail = "network"
    r = client.post("/v1/speech/transcribe", json={"audio_b64": audio})
    assert r.status_code == 422 and "Check the network" in r.json()["error"]["message"]
    provider.fail = "refused"
    r = client.post("/v1/speech/say", json={"text": "Hello."})
    assert "401" in r.json()["error"]["message"] and "invalid key" in r.json()["error"]["message"]
    provider.fail = None
    assert client.post("/v1/speech/transcribe", json={"audio_b64": base64.b64encode(wav(121)).decode()}).status_code == 422
    assert "not a WAV" in client.post("/v1/speech/transcribe",
                                      json={"audio_b64": base64.b64encode(b"not sound at all").decode()}).json()["error"]["message"]
    monkeypatch.delenv("AIROUTER_API_KEY")
    r = client.post("/v1/speech/say", json={"text": "Hello."})
    assert r.status_code == 503 and r.json()["error"]["code"] == "speech_unavailable" and "AIROUTER_API_KEY" in r.json()["error"]["message"]
    file.write_text("llm:\n  provider: openrouter\n")                        # a provider without speech: never another one
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    r = client.post("/v1/speech/transcribe", json={"audio_b64": audio})
    assert r.json()["error"]["code"] == "speech_unavailable" and "openrouter offers no speech to text" in r.json()["error"]["message"]
    assert [s["url"] for s in provider.sent if "openrouter" in s["url"]] == []
    assert service._sys.usage._db.execute("SELECT COUNT(*) FROM requests").fetchone() == (0,)


def test_the_sdk_sends_and_reads_speech(env):
    from doc_explainer_sdk import DocExplainerClient
    client, _, provider, _ = env
    for protocol in ("rest", "rpc"):
        sdk = DocExplainerClient(base_url="http://testserver", protocol=protocol, http_client=client)
        assert sdk.transcribe(wav(1.0), language="de") == "What is a tensor?" and provider.sent[-1]["data"]["language"] == "de"
        assert sdk.say("Hi.")[:4] == b"RIFF" and sdk.speech_info().speech_model == "openai/tts-1"
