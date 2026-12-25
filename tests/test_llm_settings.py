"""Switching the model from a client: tried first, saved only when it works, nothing secret or arbitrary."""
import subprocess
import sys

import pytest
import yaml
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from doc_explainer.api import ApiSettings, create_app
from doc_explainer.api.service import DocumentApiService
from doc_explainer.orchestrator import System, SystemConfig

from fakes import Brain, HashingEmbedder
from test_api import rpc


@pytest.fixture
def env(tmp_path, monkeypatch):
    for name in ("DOC_EXPLAINER_LLM_PROVIDER", "DOC_EXPLAINER_LLM_MODEL", "OPENAI_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("OPENROUTER_API_KEY", "secret-value")
    file = tmp_path / "llm_config.yaml"
    file.write_text("# my notes\n")
    system = System(SystemConfig(data_dir=tmp_path / "s"), llm=Brain(), embedder=HashingEmbedder())
    service = DocumentApiService(system, ApiSettings(data_dir=tmp_path / "a", llm_config_path=str(file)))
    used, broken = [], set()
    service.llm._build = lambda cfg: (cfg.provider, cfg.resolved_model)

    def try_llm(wrapper, image=None):
        if wrapper[1] in broken:
            raise RuntimeError("404 Not Found")

    system.try_llm, system.use_llm = try_llm, lambda wrapper, vision=None: used.append(wrapper)
    yield TestClient(create_app(service=service, settings=service._settings)), file, used, broken
    service.close()


def test_a_working_model_is_used_and_saved_without_losing_the_file(env):
    client, file, used, _ = env
    r = client.put("/v1/llm", json={"provider": "openrouter", "model": "x/y"})
    assert r.status_code == 200 and (r.json()["provider"], r.json()["model"]) == ("openrouter", "x/y")
    assert used == [("openrouter", "x/y")]
    assert file.read_text().startswith("# my notes") and yaml.safe_load(file.read_text())["llm"]["model"] == "x/y"
    assert "secret-value" not in client.get("/v1/llm").text
    assert rpc(client, "llm.get").json()["result"]["model"] == "x/y"


def test_a_model_that_does_not_answer_changes_nothing(env):
    client, file, used, broken = env
    broken.add("dead/model")
    r = client.put("/v1/llm", json={"provider": "openrouter", "model": "dead/model"})
    assert r.status_code >= 400 and "404" in r.json()["error"]["message"]
    assert used == [] and file.read_text() == "# my notes\n"


def test_unknown_providers_missing_keys_and_endpoints_are_refused(env):
    client, _, used, _ = env
    assert client.put("/v1/llm", json={"provider": "nope"}).status_code == 422
    assert "OPENAI_API_KEY" in client.put("/v1/llm", json={"provider": "openai"}).json()["error"]["message"]
    assert client.put("/v1/llm", json={"provider": "openrouter", "base_url": "http://evil"}).status_code in (400, 422)
    assert used == []


def test_importing_the_api_does_not_load_dotenv(tmp_path):
    """The server reads its settings first; a .env loaded by an import would silently change them (it did)."""
    (tmp_path / ".env").write_text("DOC_EXPLAINER_LLM_CONFIG=/nowhere.json\n")
    code = ("import os, doc_explainer.api.app\n"
            "from doc_explainer.api.settings import ApiSettings\n"
            "assert 'doc_explainer.config.layered' not in __import__('sys').modules")
    subprocess.run([sys.executable, "-c", code], cwd=tmp_path, check=True, timeout=120)


def test_a_named_model_for_pictures_must_answer_too_and_is_saved(env):
    client, file, used, broken = env
    broken.add("x/blind")
    r = client.put("/v1/llm", json={"provider": "openrouter", "model": "x/y", "vision_model": "x/blind"})
    assert r.status_code >= 400 and "x/blind" in r.json()["error"]["message"] and used == []
    r = client.put("/v1/llm", json={"provider": "openrouter", "model": "x/y", "vision_model": "x/eyes"})
    assert r.json()["vision_model"] == "x/eyes" and yaml.safe_load(file.read_text())["llm"]["vision_model"] == "x/eyes"


def test_model_lists_give_prices_for_a_million_tokens_whatever_the_provider_counts_in(env, monkeypatch):
    import httpx

    client, *_ = env
    lists = {
        "airouter": [{"id": "x/chat", "type": "language", "tags": ["vision"], "context_length": 256000, "pricing": {"prompt": "0.07", "completion": "0.28"}},
                     {"id": "x/blind", "type": "language", "tags": [], "pricing": None}, {"id": "x/embed", "type": "embedding", "tags": []}],
        "openrouter": [{"id": "y/chat", "pricing": {"prompt": "0.0000003", "completion": "0.0000012"},
                        "architecture": {"input_modalities": ["text"], "output_modalities": ["text"]}},
                       {"id": "y/auto", "pricing": {"prompt": "-1", "completion": "-1"}},
                       {"id": "y/paint", "architecture": {"output_modalities": ["image"]}}],
        "googleapis": [{"id": "models/gemini"}]}

    def get(url, **kw):
        return httpx.Response(200, json={"data": next(v for k, v in lists.items() if k in url)}, request=httpx.Request("GET", url))

    monkeypatch.setattr(httpx, "get", get)
    models = lambda p: client.get("/v1/llm/models", params={"provider": p}).json()["models"]  # noqa: E731
    unknown = {"input_price": None, "output_price": None, "vision": None, "context": 0}
    assert models("airouter") == [{**unknown, "id": "x/blind", "vision": False},
                                  {"id": "x/chat", "input_price": 0.07, "output_price": 0.28, "vision": True, "context": 256000}]
    assert models("openrouter") == [{**unknown, "id": "y/auto"}, {"id": "y/chat", "input_price": 0.3, "output_price": 1.2, "vision": False, "context": 0}]
    assert models("gemini") == [{**unknown, "id": "gemini"}]
