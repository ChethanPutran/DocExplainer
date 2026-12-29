"""Embeddings online, and switching embedders (D27 section 3, Y2): vectors of two embedders are never compared, a switch embeds again
without touching text, structure or knowledge graph, and nothing local stands in for a provider that fails."""
import time

import httpx
import pytest
import yaml
from fastapi.testclient import TestClient

from doc_explainer.api import ApiSettings, create_app
from doc_explainer.api.service import DocumentApiService
from doc_explainer.orchestrator import System, SystemConfig
from doc_explainer.orchestrator.embedders import OnlineEmbedder, OnlineEmbeddingError

from fakes import BOOK, Brain, HashingEmbedder
from test_api import rpc


class Provider:
    """A fake ``POST /embeddings``: hashed vectors of another size, sent back in reverse order (the index says which is which)."""

    def __init__(self, dimension=64):
        self.inner, self.sent, self.fail = HashingEmbedder(dimension), [], None

    def __call__(self, url, headers=None, json=None, timeout=None):
        self.sent.append({"url": url, "headers": headers, "json": json})
        request = httpx.Request("POST", url)
        if self.fail == "network":
            raise httpx.ConnectError("no route")
        if self.fail == "refused":
            return httpx.Response(402, text="not enough credit", request=request)
        vectors = self.inner.embed(json["input"])
        rows = [{"index": i, "embedding": v} for i, v in enumerate(vectors)][::-1]
        return httpx.Response(200, json={"data": rows, "usage": {"prompt_tokens": 7 * len(vectors)}}, request=request)


class Named(HashingEmbedder):
    def __init__(self, name, dimension):
        super().__init__(dimension)
        self.name = name


# ---------------------------------------------------------------------- the online embedder
def test_texts_go_in_batches_in_order_and_each_request_is_metered(tmp_path):
    from doc_explainer.core.usage import UsageLedger, charged_to
    provider, ledger = Provider(), UsageLedger(tmp_path / "usage.db")
    online = OnlineEmbedder("airouter", "openai/text-embedding-3-small", "https://api.example/v1/", "k", ledger=ledger, price=0.02,
                            max_chars=10, post=provider)
    texts = [f"text number {i} about leaves" for i in range(70)]
    with charged_to("me", "chat", "book"):
        vectors = online.embed(texts)
    assert vectors == provider.inner.embed([t[:10] for t in texts]) and online.dimension == 64       # order kept, cut to the limit
    assert [len(s["json"]["input"]) for s in provider.sent] == [64, 6] and provider.sent[0]["url"] == "https://api.example/v1/embeddings"
    assert provider.sent[0]["json"]["model"] == "openai/text-embedding-3-small" and provider.sent[0]["headers"] == {"Authorization": "Bearer k"}
    rows = ledger._db.execute("SELECT user_id, activity, doc_id, provider, model, input_tokens, cost FROM requests ORDER BY id").fetchall()
    assert rows == [("me", "chat", "book", "airouter", "openai/text-embedding-3-small", 448, pytest.approx(448 * 0.02 / 1e6)),
                    ("me", "chat", "book", "airouter", "openai/text-embedding-3-small", 42, pytest.approx(42 * 0.02 / 1e6))]
    assert online.name == "online:airouter/openai/text-embedding-3-small"


def test_a_failing_provider_says_why(tmp_path):
    provider = Provider()
    online = OnlineEmbedder("airouter", "m", "https://api.example/v1", "k", post=provider)
    provider.fail = "network"
    with pytest.raises(OnlineEmbeddingError, match="Check the network"):
        online.embed(["a"])
    provider.fail = "refused"
    with pytest.raises(OnlineEmbeddingError, match="402: not enough credit"):
        online.embed(["a"])


# ---------------------------------------------------------------------- switching
@pytest.fixture
def book(tmp_path):
    p = tmp_path / "book.md"
    p.write_text(BOOK, encoding="utf-8")
    return p


def test_after_a_switch_a_document_is_embedded_again_before_it_is_searched_and_keeps_its_graph(tmp_path, book):
    brain = Brain()
    system = System(SystemConfig(data_dir=tmp_path / "s"), llm=brain, embedder=Named("model-a", 128))
    system.ingest(book, "book")
    concepts, calls, chunks = len(system.knowledge_store.concepts("book")), len(brain.calls), system.vectors.count("book")
    assert system.vectors.index.embedder_of("book") == "model-a" and not system.vectors.stale("book")

    b = Named("model-b", 32)
    system.embedder.use(b)
    assert system.vectors.stale("book")
    hits = system.vectors.search("book", b.embed(["light energy chlorophyll"])[0], k=3)       # a 32-long vector in a 128-long index fails
    assert hits and system.vectors.index.embedder_of("book") == "model-b" and system.vectors.count("book") == chunks
    assert not system.vectors.stale("book") and b.calls >= 2
    assert len(system.knowledge_store.concepts("book")) == concepts and len(brain.calls) == calls                 # no model call, graph kept
    assert system.structure_store.has("book") and system.content_store.exists("book")


def test_vectors_from_before_marks_count_as_the_model_in_use(tmp_path, book):
    system = System(SystemConfig(data_dir=tmp_path / "s"), llm=Brain(), embedder=Named("all-MiniLM-L6-v2", 64))
    system.ingest(book, "book")
    index = system.vectors.index
    index._marks.clear()                                                  # as an install from before this change has it
    assert not system.vectors.stale("book") and not system.vectors.make_current("book")
    assert index.embedder_of("book") == "all-MiniLM-L6-v2"


def test_a_switch_clears_vectors_kept_in_memory(tmp_path):
    system = System(SystemConfig(data_dir=tmp_path / "s"), llm=Brain(), embedder=Named("model-a", 16))
    system.same._vectors["a definition"] = [1.0] * 16
    system.research._vectors = {"a title": [1.0] * 16}
    system.embedder.use(Named("model-b", 8))
    assert not system.same._vectors and system.research._vectors == {}


def test_a_failing_online_embedder_is_never_replaced_by_the_local_one(tmp_path, book):
    system = System(SystemConfig(data_dir=tmp_path / "s"), llm=Brain(), embedder=Named("model-a", 64))
    system.ingest(book, "book")
    provider = Provider()
    provider.fail = "network"
    system.embedder.use(OnlineEmbedder("airouter", "m", "https://api.example/v1", "k", post=provider))
    with pytest.raises(OnlineEmbeddingError):
        system.vectors.make_current("book")
    assert system.vectors.index.embedder_of("book") == "model-a" and system.vectors.count("book") > 0   # the old vectors stay


# ---------------------------------------------------------------------- the API
@pytest.fixture
def env(tmp_path, monkeypatch, book):
    for name in ("DOC_EXPLAINER_LLM_PROVIDER", "DOC_EXPLAINER_LLM_MODEL", "DOC_EXPLAINER_EMBEDDINGS_WHERE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("AIROUTER_API_KEY", "secret-value")
    llm_file, backend_file = tmp_path / "llm_config.yaml", tmp_path / "backend_config.yaml"
    llm_file.write_text("llm:\n  provider: airouter\n")
    backend_file.write_text("# my notes\n")
    system = System(SystemConfig(data_dir=tmp_path / "s"), llm=Brain(), embedder=Named("all-MiniLM-L6-v2", 64))
    service = DocumentApiService(system, ApiSettings(data_dir=tmp_path / "a", llm_config_path=str(llm_file),
                                                     backend_config_path=str(backend_file)))
    provider = Provider()
    service.embeddings._post = provider
    service.embeddings._local = lambda: Named("all-MiniLM-L6-v2", 64)
    service.llm.listing = lambda name: {"openai/text-embedding-3-small": {"pricing": {"prompt": "0.02"}}}
    system.ingest(book, "book")
    service._registry.add("book", {"doc_id": "book", "user_id": "default"})
    yield TestClient(create_app(service=service, settings=service._settings)), service, provider, backend_file
    service.close()


def wait_done(client):
    for _ in range(200):
        info = client.get("/v1/embeddings").json()
        if not info["redo"].get("running"):
            return info
        time.sleep(0.05)
    raise AssertionError("still embedding")


def test_switching_online_is_tried_saved_and_every_document_embedded_again(env):
    client, service, provider, file = env
    info = client.get("/v1/embeddings").json()
    assert (info["where"], info["provider"], info["model"], info["documents"], info["stale"]) == ("local", "airouter",
                                                                                                 "openai/text-embedding-3-small", 1, 0)
    assert info["characters"] > 100 and info["price_per_million_tokens"] == pytest.approx(0.02)
    assert info["estimate"] == pytest.approx(info["characters"] / 4 * 0.02 / 1e6)

    r = client.put("/v1/embeddings", json={"where": "online"})
    assert r.status_code == 200 and r.json()["where"] == "online"
    info = wait_done(client)
    assert info["redo"]["done"] == 1 and info["stale"] == 0 and not info["redo"]["error"]
    assert service._sys.vectors.index.embedder_of("book") == "online:airouter/openai/text-embedding-3-small"
    assert len(provider.sent) >= 2                                                       # the try, then the document
    saved = yaml.safe_load(file.read_text())["embeddings"]
    assert file.read_text().startswith("# my notes") and saved == {"where": "online", "online_provider": "airouter",
                                                                    "online_model": "openai/text-embedding-3-small"}
    assert "secret-value" not in r.text

    back = rpc(client, "embeddings.set", {"where": "local"}).json()["result"]
    assert back["where"] == "local" and back["name"] == "all-MiniLM-L6-v2"
    wait_done(client)
    assert service._sys.vectors.index.embedder_of("book") == "all-MiniLM-L6-v2"
    assert yaml.safe_load(file.read_text())["embeddings"]["where"] == "local"


def test_a_provider_that_fails_the_try_changes_nothing(env, monkeypatch):
    client, service, provider, file = env
    provider.fail = "refused"
    r = client.put("/v1/embeddings", json={"where": "online"})
    assert r.status_code == 422 and "402" in r.json()["error"]["message"]
    assert service._sys.embedder.name == "all-MiniLM-L6-v2" and file.read_text() == "# my notes\n"
    monkeypatch.delenv("AIROUTER_API_KEY")
    assert "AIROUTER_API_KEY" in client.put("/v1/embeddings", json={"where": "online"}).json()["error"]["message"]


def test_the_sdk_reads_and_switches(env):
    from doc_explainer_sdk import DocExplainerClient
    client, _, _, _ = env
    for protocol in ("rest", "rpc"):
        sdk = DocExplainerClient(base_url="http://testserver", protocol=protocol, http_client=client)
        assert sdk.embeddings().where in ("local", "online")
    sdk = DocExplainerClient(base_url="http://testserver", http_client=client)
    assert sdk.set_embeddings("online").where == "online"
    wait_done(client)


def test_starting_online_without_a_key_stops_with_a_sentence(monkeypatch):
    from doc_explainer.api.factory import _online_embedder
    from doc_explainer.config.backend import EmbeddingConfig
    from doc_explainer.config.llm import LLMConfig
    monkeypatch.delenv("AIROUTER_API_KEY", raising=False)
    cfg = LLMConfig(provider="airouter")
    assert _online_embedder(cfg, EmbeddingConfig()) is None                              # local: nothing is built
    with pytest.raises(Exception, match="AIROUTER_API_KEY"):
        _online_embedder(cfg, EmbeddingConfig(where="online"))
