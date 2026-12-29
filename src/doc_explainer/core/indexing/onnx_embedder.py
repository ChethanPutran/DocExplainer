"""The embedder without PyTorch: the model's own ONNX export, run by onnxruntime (D26).

It gives the same vectors as sentence-transformers for the same model (checked for all-MiniLM-L6-v2: cosine 1.000000, D26
section 3), so an index made by either can be searched by the other. Like ``SentenceTransformerEmbedder`` it fails loudly:
a model it cannot run the same way is refused, never approximated.
"""
from __future__ import annotations

import json
import logging
import threading
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

logger = logging.getLogger(__name__)

ONNX_FILE = "onnx/model.onnx"
FILES = ("tokenizer.json", "config.json", "sentence_bert_config.json", "1_Pooling/config.json")


class EmbeddingModelError(RuntimeError):
    """The model cannot be run by this embedder; the message says what to do."""


def repository(model_name: str) -> str:
    """sentence-transformers names its own models without an owner ("all-MiniLM-L6-v2")."""
    return model_name if "/" in model_name else f"sentence-transformers/{model_name}"


def _download(repo: str, filename: str, local_only: bool) -> str:
    from huggingface_hub import hf_hub_download
    return hf_hub_download(repo, filename, local_files_only=local_only)


class OnnxEmbedder:
    """Loads the model once, on first use, and keeps it."""

    def __init__(self, model_name: str, batch_size: int = 64, check_for_updates: bool = False,
                 fetch: Callable[[str, str, bool], str] = _download, session_factory: Optional[Callable[[str], Any]] = None,
                 tokenizer_factory: Optional[Callable[[str], Any]] = None):
        self.name = model_name
        self._batch = batch_size
        self._check = check_for_updates
        self._fetch = fetch
        self._session_factory = session_factory or _session
        self._tokenizer_factory = tokenizer_factory or _tokenizer
        self._lock = threading.Lock()
        self._session = None
        self._tokenizer = None
        self._inputs: List[str] = []
        self._dimension: Optional[int] = None

    def _files(self) -> Dict[str, str]:
        """The cached copy without any network call, unless asked to check for updates or it is not cached yet."""
        repo, names = repository(self.name), (ONNX_FILE, *FILES)
        if not self._check:
            try:
                return {n: self._fetch(repo, n, True) for n in names}
            except Exception:  # noqa: BLE001 - any miss in the cache: fetch them all, this once
                logger.info("Embedding model %s is not on this computer yet; downloading it", self.name)
        try:
            return {n: self._fetch(repo, n, False) for n in names}
        except Exception as e:  # noqa: BLE001 - the first download failed: say what to do, not the library's words
            raise EmbeddingModelError(
                f"The embedding model {self.name} is not on this computer and could not be downloaded from Hugging Face "
                f"({type(e).__name__}). Connect to the internet once and process the document again, or choose online search "
                "in Settings > Learning (Searching documents).") from e

    def _load(self):
        with self._lock:
            if self._session is None:
                files = self._files()
                pooling = json.loads(Path(files["1_Pooling/config.json"]).read_text())
                if not pooling.get("pooling_mode_mean_tokens") or any(
                        pooling.get(k) for k in ("pooling_mode_cls_token", "pooling_mode_max_tokens", "pooling_mode_lasttoken")):
                    raise EmbeddingModelError(f"{self.name} does not average its tokens, which is all the onnx engine does. "
                                              "Set embeddings.engine: torch for this model.")
                length = int(json.loads(Path(files["sentence_bert_config.json"]).read_text())["max_seq_length"])
                tokenizer = self._tokenizer_factory(files["tokenizer.json"])
                tokenizer.enable_truncation(length)
                tokenizer.enable_padding()
                logger.info("Loading embedding model %s with onnxruntime", self.name)
                session = self._session_factory(files[ONNX_FILE])
                self._inputs = [i.name for i in session.get_inputs()]
                self._dimension = int(json.loads(Path(files["config.json"]).read_text())["hidden_size"])
                self._tokenizer, self._session = tokenizer, session
        return self._session

    @property
    def dimension(self) -> int:
        self._load()
        return int(self._dimension)

    def embed(self, texts: Sequence[str]) -> List[List[float]]:
        if not texts:
            return []
        import numpy as np

        session, out = self._load(), []
        texts = list(texts)
        for start in range(0, len(texts), self._batch):
            encoded = self._tokenizer.encode_batch(texts[start:start + self._batch])
            ids = np.array([e.ids for e in encoded], dtype=np.int64)
            mask = np.array([e.attention_mask for e in encoded], dtype=np.int64)
            feeds = {"input_ids": ids, "attention_mask": mask}
            if "token_type_ids" in self._inputs:
                feeds["token_type_ids"] = np.zeros_like(ids)
            tokens = session.run(None, feeds)[0]
            out.extend(mean_and_normalise(tokens, mask).tolist())
        return out


def mean_and_normalise(tokens, mask):
    """What sentence-transformers' Pooling(mean) and Normalize modules do: the average of the real tokens, of length 1."""
    import numpy as np

    weights = mask[..., None].astype(np.float32)
    summed = (tokens * weights).sum(axis=1)
    vectors = summed / np.clip(weights.sum(axis=1), 1e-9, None)
    return vectors / np.clip(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12, None)


def _session(path: str):
    import onnxruntime as ort
    return ort.InferenceSession(path, providers=["CPUExecutionProvider"])


def _tokenizer(path: str):
    from tokenizers import Tokenizer
    return Tokenizer.from_file(path)
