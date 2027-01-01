"""Connect a model (D29): keys the app wrote, a service that starts without one, and taking a new key without a restart."""
import os

import pytest
from fastapi.testclient import TestClient

from doc_explainer.api import ApiSettings, create_app
from doc_explainer.api.service import DocumentApiService
from doc_explainer.config import keys
from doc_explainer.config.llm import LLMConfig
from doc_explainer.core.common.ports import LLMError, ModelNotConnected
from doc_explainer.orchestrator import System, SystemConfig
from doc_explainer.orchestrator.llm_client import LLMJsonClient

from fakes import HashingEmbedder
from test_api import rpc

NAME = "OPENROUTER_API_KEY"


@pytest.fixture
def keys_file(tmp_path, monkeypatch):
    """A keys file of the test's own, a fresh record of what it set, and an environment without the key."""
    file = tmp_path / "keys.env"
    monkeypatch.setattr(keys, "KEYS_FILE", file)
    monkeypatch.setattr(keys, "_from_file", set())
    monkeypatch.setattr(keys, "REAL", frozenset(n for n in os.environ if n != NAME))
    monkeypatch.delenv(NAME, raising=False)
    monkeypatch.setattr(keys, "load_dotenv", lambda *a, **k: None)          # never the developer's own .env
    yield file
    os.environ.pop(NAME, None)


def test_a_key_in_the_file_is_used_and_goes_away_when_removed(keys_file):
    keys_file.write_text(f"{NAME}=from-the-app\nOTHER=\n")
    keys.load()
    assert os.environ[NAME] == "from-the-app" and keys.source(NAME) == "app"
    assert "OTHER" not in os.environ                                          # an empty line gives nothing
    keys_file.write_text("")
    keys.load()
    assert NAME not in os.environ and keys.source(NAME) == ""


def test_the_real_environment_wins_over_the_file(keys_file, monkeypatch):
    monkeypatch.setenv(NAME, "exported")
    monkeypatch.setattr(keys, "REAL", frozenset(os.environ))
    keys_file.write_text(f"{NAME}=from-the-app\n")
    keys.load()
    assert os.environ[NAME] == "exported" and keys.source(NAME) == "environment"


def test_the_file_wins_over_another_dotenv(keys_file, monkeypatch):
    monkeypatch.setenv(NAME, "from-a-dotenv")             # not in REAL: another .env file gave it
    assert keys.source(NAME) == "dotenv"
    keys_file.write_text(f"{NAME}=from-the-app\n")
    keys.load()
    assert os.environ[NAME] == "from-the-app"


def test_a_missing_key_no_longer_stops_the_service_but_says_what_to_do(monkeypatch):
    monkeypatch.delenv("AIROUTER_API_KEY", raising=False)
    cfg = LLMConfig.load()
    cfg = LLMConfig(**{**cfg.to_dict(), "provider": "airouter"})
    with pytest.raises(ValueError):
        cfg.validate()
    cfg.validate(require_key=False)
    assert "AIROUTER_API_KEY" in cfg.missing_key and "Settings > Model" in cfg.missing_key


def test_without_a_model_each_call_says_it_is_not_connected(tmp_path):
    system = System(SystemConfig(data_dir=tmp_path / "s", llm_provider="airouter", llm_model="m", llm_missing="Add your key."),
                    embedder=HashingEmbedder())
    with pytest.raises(ModelNotConnected, match="Add your key"):
        system.llm.ask_json("s", "u")
    with pytest.raises(ModelNotConnected):
        list(system.llm.stream_text("s", "u"))
    assert system.llm.seeing_model() == ""


def test_not_connected_is_its_own_error_whatever_wrapped_it():
    try:
        try:
            raise ModelNotConnected("Add your key in Settings > Model.")
        except ModelNotConnected as e:
            raise LLMError("the tutor failed") from e
    except LLMError as wrapped:
        err = DocumentApiService._translate(wrapped)
    assert (err.code, err.message) == ("model_not_connected", "Add your key in Settings > Model.")


class _Wrapper:
    """What LLMJsonClient.use needs of a model."""

    def __init__(self, name):
        self.model_name = name

    def set_prompt_template(self, *a, **k):
        pass

    def set_parser(self, *a):
        pass


@pytest.fixture
def service(tmp_path, keys_file):
    file = tmp_path / "llm_config.yaml"
    file.write_text("llm:\n  provider: openrouter\n")
    system = System(SystemConfig(data_dir=tmp_path / "s"), llm=LLMJsonClient(None, missing="not connected"), embedder=HashingEmbedder())
    svc = DocumentApiService(system, ApiSettings(data_dir=tmp_path / "a", llm_config_path=str(file)))
    built = []
    svc.llm._build = lambda cfg: built.append(cfg.api_key) or _Wrapper(cfg.resolved_model)
    yield TestClient(create_app(service=svc, settings=svc._settings)), system, built, keys_file
    svc.close()


def test_a_key_saved_by_the_app_connects_the_model_without_a_restart_or_a_request(service):
    client, system, built, file = service
    info = client.get("/v1/llm").json()
    assert info["connected"] is False and info["keys_file"] == str(file)
    assert next(p for p in info["providers"] if p["name"] == "openrouter")["key_set"] is False

    file.write_text(f"{NAME}=sk-saved-in-the-app\n")
    info = client.post("/v1/llm/keys/reload").json()
    provider = next(p for p in info["providers"] if p["name"] == "openrouter")
    assert info["connected"] is True and (provider["key_set"], provider["key_source"]) == (True, "app")
    assert built == ["sk-saved-in-the-app"] and system.llm.llm is not None        # built with the new key; nothing was asked
    assert "sk-saved-in-the-app" not in client.get("/v1/llm").text                  # a key never comes back

    file.write_text("")
    info = rpc(client, "llm.reload_keys").json()["result"]
    assert info["connected"] is False
    with pytest.raises(ModelNotConnected, match=NAME):
        system.llm.ask_json("s", "u")


def test_choosing_a_provider_without_a_key_says_where_to_add_it(service):
    client, *_ = service
    r = client.put("/v1/llm", json={"provider": "openrouter"})
    assert r.status_code == 409 and r.json()["error"]["code"] == "model_not_connected"
    assert "Settings > Model" in r.json()["error"]["message"]
