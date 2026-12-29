"""Which embedder makes the vectors, and keeping a document's vectors of one embedder (D27 section 3).

``OnlineEmbedder`` asks a provider's ``POST /embeddings`` (the OpenAI form). ``SwitchableEmbedder`` is the one every service holds, so a switch
reaches all of them at once. ``CurrentVectors`` stands in front of the vector index: vectors of two embedders are never compared, so a
document whose vectors another embedder made is embedded again (embedding only: the text, structure and knowledge graph stay) before it is
searched.
"""
from __future__ import annotations

import logging
import threading
from typing import Any, Callable, Dict, List, Optional, Sequence

import httpx

from ..core.common.ports import Chunk, Embedder, Hit
from ..core.indexing import embedding_text
from ..core.usage import UsageLedger, current_charge

logger = logging.getLogger(__name__)
_BATCH = 64
_CHARS_PER_TOKEN = 4


class OnlineEmbeddingError(RuntimeError):
    """The provider did not give vectors; the message says why and what to do. Nothing on this computer is used instead."""


class OnlineEmbedder:
    def __init__(self, provider: str, model: str, base_url: str, key: str, *, ledger: Optional[UsageLedger] = None,
                 price: Optional[float] = None, max_chars: int = 8000, post: Callable[..., Any] = httpx.post, timeout: float = 60.0):
        """``price``: US dollars for a million tokens, used when the provider does not say what a request cost."""
        self.provider, self.model, self._url, self._key = provider, model, base_url.rstrip("/") + "/embeddings", key
        self.name = f"online:{provider}/{model}"
        self.dimension = 0                       # known after the first answer
        self._ledger, self._price, self._max, self._post, self._timeout = ledger, price, max_chars, post, timeout

    def embed(self, texts: Sequence[str]) -> List[List[float]]:
        out: List[List[float]] = []
        for i in range(0, len(texts), _BATCH):
            out.extend(self._batch([t[:self._max] or " " for t in texts[i:i + _BATCH]]))
        return out

    def _batch(self, texts: List[str]) -> List[List[float]]:
        try:
            answer = self._post(self._url, headers={"Authorization": f"Bearer {self._key}"} if self._key else {},
                                json={"model": self.model, "input": texts}, timeout=self._timeout)
        except httpx.HTTPError as e:
            raise OnlineEmbeddingError(f"{self.provider} could not be reached for embeddings ({type(e).__name__}). Check the network, "
                                       "or switch searching back to this computer in Settings.") from e
        if answer.status_code >= 400:
            raise OnlineEmbeddingError(f"{self.provider} refused embeddings with {self.model} ({answer.status_code}: "
                                       f"{answer.text[:200].replace(chr(10), ' ')}).")
        try:
            body = answer.json()
            rows = sorted(body["data"], key=lambda r: r.get("index", 0))
            vectors = [[float(x) for x in r["embedding"]] for r in rows]
        except (ValueError, KeyError, TypeError) as e:
            raise OnlineEmbeddingError(f"{self.provider} answered embeddings with something that is not a list of vectors.") from e
        if len(vectors) != len(texts) or not vectors or len({len(v) for v in vectors}) != 1:
            raise OnlineEmbeddingError(f"{self.provider} sent {len(vectors)} vectors for {len(texts)} texts.")
        self.dimension = len(vectors[0])
        self._meter(body.get("usage") or {}, texts)
        return vectors

    def _meter(self, usage: Dict[str, Any], texts: List[str]) -> None:
        if self._ledger is None:
            return
        tokens = int(usage.get("prompt_tokens") or usage.get("total_tokens") or sum(len(t) for t in texts) // _CHARS_PER_TOKEN)
        cost = next((float(v) for v in (usage.get("total_cost"), usage.get("cost")) if isinstance(v, (int, float))), None)
        if cost is None and self._price is not None:
            cost = round(tokens * self._price / 1e6, 8)
        try:
            self._ledger.record(current_charge(), self.provider, self.model, tokens, 0, cost)
        except Exception:  # noqa: BLE001 - the vectors matter more than their price
            logger.exception("The usage of an embedding request could not be saved")


class SwitchableEmbedder:
    """Held by every service. ``use`` puts another embedder behind it; ``on_switch`` callbacks forget vectors kept in memory."""

    def __init__(self, inner: Embedder):
        self._inner, self._lock = inner, threading.Lock()
        self._listeners: List[Callable[[], None]] = []

    @property
    def inner(self) -> Embedder:
        return self._inner

    @property
    def name(self) -> str:
        return self._inner.name

    @property
    def dimension(self) -> int:
        return getattr(self._inner, "dimension", 0)

    def embed(self, texts: Sequence[str]) -> List[List[float]]:
        return self._inner.embed(texts)

    def on_switch(self, forget: Callable[[], None]) -> None:
        self._listeners.append(forget)

    def use(self, inner: Embedder) -> None:
        with self._lock:
            self._inner = inner
        for forget in self._listeners:
            forget()


class CurrentVectors:
    """The vector index, kept to one embedder per document. Searching a document of another embedder embeds it again first."""

    def __init__(self, index: Any, embedder: Embedder, batch: int = 256):
        self._index, self._embedder, self._batch = index, embedder, batch
        self._locks: Dict[str, threading.Lock] = {}
        self._guard = threading.Lock()

    @property
    def index(self) -> Any:
        """The vector index itself."""
        return self._index

    def add(self, doc_id: str, chunks: Sequence[Chunk], vectors: Sequence[Sequence[float]]) -> None:
        with self._lock(doc_id):
            if self._index.count(doc_id) and self._stale(doc_id):     # more pages, other embedder: the old ones first
                self._again(doc_id)
            self._index.add(doc_id, chunks, vectors)
            self._index.mark(doc_id, self._embedder.name)

    def search(self, doc_id: str, vector: Sequence[float], k: int = 5, max_ordinal: Optional[int] = None) -> List[Hit]:
        self.make_current(doc_id)
        return self._index.search(doc_id, vector, k, max_ordinal)

    def count(self, doc_id: str) -> int:
        return self._index.count(doc_id)

    def delete(self, doc_id: str) -> None:
        self._index.delete(doc_id)

    # ------------------------------------------------------------------ keeping it current
    def stale(self, doc_id: str) -> bool:
        return bool(self._index.count(doc_id)) and self._stale(doc_id)

    def _stale(self, doc_id: str) -> bool:
        made_by = self._index.embedder_of(doc_id)
        return bool(made_by) and made_by != self._embedder.name

    def make_current(self, doc_id: str) -> bool:
        """Embed the document again if another embedder made its vectors. True = it was done now."""
        if not self.stale(doc_id):
            if self._index.count(doc_id) and not self._index.embedder_of(doc_id):
                self._index.mark(doc_id, self._embedder.name)    # from before marks: made by the model in use then and now
            return False
        with self._lock(doc_id):
            if not self.stale(doc_id):                            # another thread did it meanwhile
                return False
            self._again(doc_id)
            return True

    def _again(self, doc_id: str) -> None:
        chunks = self._index.chunks(doc_id)
        logger.info("Embedding %d chunks of %s again with %s", len(chunks), doc_id, self._embedder.name)
        vectors: List[List[float]] = []
        for i in range(0, len(chunks), self._batch):            # all first: a failure leaves the old vectors as they were
            vectors.extend(self._embedder.embed([embedding_text(c) for c in chunks[i:i + self._batch]]))
        self._index.delete(doc_id)
        self._index.add(doc_id, chunks, vectors)
        self._index.mark(doc_id, self._embedder.name)

    def size(self, doc_id: str) -> tuple:
        """(chunks, characters) of a document's text as it is embedded."""
        chunks = self._index.chunks(doc_id)
        return len(chunks), sum(len(embedding_text(c)) for c in chunks)

    def _lock(self, doc_id: str) -> threading.Lock:
        with self._guard:
            return self._locks.setdefault(doc_id, threading.Lock())
