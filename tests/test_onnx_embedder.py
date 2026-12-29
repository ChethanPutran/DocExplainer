"""Embeddings without PyTorch (D26, TODO X2): same vectors as sentence-transformers, the local copy first, loud refusals."""
import json
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from doc_explainer.config import BackendConfig
from doc_explainer.core.indexing import EmbeddingModelError, OnnxEmbedder
from doc_explainer.core.indexing.onnx_embedder import mean_and_normalise, repository
from doc_explainer.orchestrator.system import SystemConfig, make_embedder


def _model_files(tmp_path, pooling=None):
    files = {"onnx/model.onnx": "", "tokenizer.json": "{}", "config.json": json.dumps({"hidden_size": 3}),
             "sentence_bert_config.json": json.dumps({"max_seq_length": 7}),
             "1_Pooling/config.json": json.dumps(pooling or {"pooling_mode_mean_tokens": True, "pooling_mode_cls_token": False})}
    paths = {}
    for name, text in files.items():
        p = tmp_path / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
        paths[name] = str(p)
    return paths


class Fetch:
    """Stands in for the Hugging Face download: records how it was asked."""

    def __init__(self, paths, cached=True):
        self.paths, self.cached, self.calls = paths, cached, []

    def __call__(self, repo, name, local_only):
        self.calls.append((repo, local_only))
        if local_only and not self.cached:
            raise FileNotFoundError(name)
        return self.paths[name]


class Tokenizer:
    """Each text becomes one token per word (id = word length), padded with zeros."""

    def __init__(self):
        self.truncation = None

    def enable_truncation(self, n):
        self.truncation = n

    def enable_padding(self):
        pass

    def encode_batch(self, texts):
        words = [t.split()[: self.truncation] for t in texts]
        width = max(len(w) for w in words)
        return [SimpleNamespace(ids=[len(x) for x in w] + [0] * (width - len(w)), attention_mask=[1] * len(w) + [0] * (width - len(w)))
                for w in words]


class Session:
    """Token vector = (id, 1, 0): easy to average by hand. Padding tokens get a vector that must be ignored."""

    def __init__(self, inputs=("input_ids", "attention_mask", "token_type_ids")):
        self.inputs, self.feeds = inputs, []

    def get_inputs(self):
        return [SimpleNamespace(name=n) for n in self.inputs]

    def run(self, _, feeds):
        self.feeds.append(feeds)
        ids = feeds["input_ids"].astype(np.float32)
        tokens = np.stack([ids, np.ones_like(ids), np.zeros_like(ids)], axis=-1)
        tokens[feeds["attention_mask"] == 0] = 99.0
        return [tokens]


def _embedder(tmp_path, session=None, **kw):
    paths = _model_files(tmp_path, kw.pop("pooling", None))
    fetch = kw.pop("fetch", None) or Fetch(paths)
    tok, sess = Tokenizer(), session or Session()
    e = OnnxEmbedder("all-MiniLM-L6-v2", fetch=fetch, session_factory=lambda p: sess, tokenizer_factory=lambda p: tok, **kw)
    return e, fetch, tok, sess


def test_vectors_are_the_average_of_the_real_tokens_and_of_length_one(tmp_path):
    e, _, tok, sess = _embedder(tmp_path)
    one, two = e.embed(["abc", "a abc"])                       # ids [3] and [1, 3, pad]
    assert np.allclose(one, np.array([3, 1, 0]) / np.linalg.norm([3, 1, 0]))
    assert np.allclose(two, np.array([2, 1, 0]) / np.linalg.norm([2, 1, 0]))   # the padding (99) is left out
    assert tok.truncation == 7 and e.dimension == 3            # from the model's own config files
    assert set(sess.feeds[0]) == {"input_ids", "attention_mask", "token_type_ids"}


def test_texts_go_in_batches_and_come_back_in_order(tmp_path):
    e, _, _, sess = _embedder(tmp_path, batch_size=2)
    vectors = e.embed(["a", "bb", "ccc", "dddd", "eeeee"])
    assert len(sess.feeds) == 3 and [round(v[0] / v[1]) for v in vectors] == [1, 2, 3, 4, 5]


def test_a_model_without_token_types_is_not_given_them(tmp_path):
    e, _, _, sess = _embedder(tmp_path, session=Session(inputs=("input_ids", "attention_mask")))
    e.embed(["a"])
    assert "token_type_ids" not in sess.feeds[0]


def test_nothing_to_embed_loads_nothing(tmp_path):
    e, fetch, _, _ = _embedder(tmp_path)
    assert e.embed([]) == [] and fetch.calls == []


def test_mean_and_normalise_matches_a_hand_computation():
    tokens = np.array([[[1.0, 0.0], [3.0, 4.0], [100.0, 100.0]]])
    out = mean_and_normalise(tokens, np.array([[1, 1, 0]]))
    assert np.allclose(out, [[2 / np.sqrt(8), 2 / np.sqrt(8)]])


def test_a_cached_model_is_loaded_without_any_network_call(tmp_path):
    e, fetch, _, _ = _embedder(tmp_path)
    e.embed(["a"])
    assert fetch.calls and all(local for _, local in fetch.calls)
    assert {repo for repo, _ in fetch.calls} == {"sentence-transformers/all-MiniLM-L6-v2"}


def test_a_model_that_is_not_downloaded_yet_is_fetched_once(tmp_path):
    paths = _model_files(tmp_path)
    fetch = Fetch(paths, cached=False)
    e, *_ = _embedder(tmp_path, fetch=fetch)
    e.embed(["a"])
    e.embed(["b"])
    assert [local for _, local in fetch.calls] == [True] + [False] * 5      # the disk first, then all five files, once


def test_without_a_network_the_first_download_says_what_to_do(tmp_path):
    def offline(repo, name, local_only):
        raise (FileNotFoundError if local_only else ConnectionError)(name)
    e, *_ = _embedder(tmp_path, fetch=offline)
    with pytest.raises(EmbeddingModelError, match="could not be downloaded from Hugging Face .ConnectionError.*Connect to the internet once.*Settings > Learning"):
        e.embed(["a"])


def test_asking_for_update_checks_goes_online_directly(tmp_path):
    e, fetch, _, _ = _embedder(tmp_path, check_for_updates=True)
    e.embed(["a"])
    assert not any(local for _, local in fetch.calls)


@pytest.mark.parametrize("pooling", [{"pooling_mode_cls_token": True}, {"pooling_mode_mean_tokens": True, "pooling_mode_max_tokens": True}])
def test_a_model_that_does_not_average_its_tokens_is_refused_with_what_to_do(tmp_path, pooling):
    e, *_ = _embedder(tmp_path, pooling=pooling)
    with pytest.raises(EmbeddingModelError, match="embeddings.engine: torch"):
        e.embed(["a"])


def test_model_names_with_and_without_an_owner():
    assert repository("all-MiniLM-L6-v2") == "sentence-transformers/all-MiniLM-L6-v2"
    assert repository("BAAI/bge-small-en-v1.5") == "BAAI/bge-small-en-v1.5"


def test_the_engine_setting_chooses_the_embedder(tmp_path):
    assert BackendConfig().embeddings.engine == "onnx"
    config = SystemConfig(data_dir=tmp_path, embedding_model="m", embedding_engine="onnx")
    assert isinstance(make_embedder(config), OnnxEmbedder)
    config.embedding_engine = "torch"
    assert type(make_embedder(config)).__name__ == "SentenceTransformerEmbedder"
    config.embedding_engine = "tensorflow"
    with pytest.raises(ValueError, match="onnx, torch"):
        make_embedder(config)


def test_the_onnx_engine_never_imports_torch(tmp_path):
    """The point of the engine (D26): run in a fresh process, with the model a fake."""
    code = f"""
import json, sys, pathlib
sys.path.insert(0, {str(tmp_path)!r})
from doc_explainer.orchestrator.system import SystemConfig, make_embedder
e = make_embedder(SystemConfig(data_dir=pathlib.Path({str(tmp_path)!r}), embedding_model="m", embedding_engine="onnx"))
print("torch" in sys.modules)
"""
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr[-2000:]
    assert out.stdout.strip().splitlines()[-1] == "False"


def test_the_real_model_gives_the_vectors_of_sentence_transformers():
    """Only on a computer where both copies are cached. Nothing can be downloaded: HF_HUB_OFFLINE is read once, when huggingface_hub
    is first imported, so setting it here would not stop a download (ISS-0084); every file is asked for from the cache only."""
    pytest.importorskip("sentence_transformers")
    from doc_explainer.core.indexing.onnx_embedder import _download
    texts = ["Gradient descent follows the negative gradient.", "short", "A long sentence " * 80]
    try:
        onnx = np.array(OnnxEmbedder("all-MiniLM-L6-v2", fetch=lambda repo, name, _: _download(repo, name, True)).embed(texts))
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer("all-MiniLM-L6-v2", device="cpu", local_files_only=True)
    except (OSError, ValueError) as e:              # huggingface_hub's "not in the cache" errors are OSErrors
        pytest.skip(f"the model is not cached on this machine: {e}")
    torch = model.encode(texts, normalize_embeddings=True)
    assert ((onnx * torch).sum(axis=1) > 0.9999).all()
