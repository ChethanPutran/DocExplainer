"""Choosing where documents are embedded for searching, while the server runs (D27 section 3).

``online`` uses a provider's ``POST /embeddings`` with the server's key; ``local`` the model on this computer. A choice is tried first (one
short text); only one that answers is put into use, and written to the user's ``backend_config.yaml``. Then every document is embedded again,
one after another, in the background (embedding only); a document asked before its turn is embedded again first (``CurrentVectors``). It is
server-wide, like the language model.
"""
from __future__ import annotations

import logging
import os
import threading
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import httpx
import yaml

from ..core.usage import charged_to
from ..orchestrator.embedders import OnlineEmbedder
from .errors import ServiceError

logger = logging.getLogger(__name__)
_CHARS_PER_TOKEN = 4


def online_embedder(llm_cfg: Any, provider: str, model: Optional[str], ledger: Any = None, price: Optional[float] = None,
                    post: Callable[..., Any] = httpx.post) -> OnlineEmbedder:
    """The provider's embeddings, from the provider table of ``llm_config.yaml``; a ServiceError says what is missing."""
    profile = llm_cfg.providers.get((provider or "").lower())
    if profile is None:
        raise ServiceError("invalid_params", f"Unknown provider {provider!r}.")
    model = model or profile.get("embedding_model")
    if not model:
        raise ServiceError("invalid_params", f"{provider} has no embedding_model in llm_config.yaml; name a model.")
    base = profile.get("base_url")
    if not base:
        raise ServiceError("invalid_params", f"{provider} has no endpoint for embeddings here.")
    key = os.getenv(profile.get("api_key_env") or "")
    if profile.get("api_key_env") and not key:
        raise ServiceError("invalid_params", f"{profile['api_key_env']} is not set on the server, so {provider} cannot be used.")
    return OnlineEmbedder(provider, model, base, key, ledger=ledger, price=price, post=post)


class EmbeddingsApi:
    def __init__(self, system: Any, llm: Any, backend_path: Optional[str], documents: Callable[[], List[str]],
                 post: Callable[..., Any] = httpx.post, local: Optional[Callable[[], Any]] = None):
        """``llm``: the ``LlmSettings`` (provider table, price lists); ``documents``: every document id; ``local``: makes the local embedder."""
        from ..orchestrator.system import make_embedder

        self._sys, self._llm, self._documents, self._post = system, llm, documents, post
        self._path = Path(backend_path).expanduser() if backend_path else None
        self._local = local or (lambda: make_embedder(system.config))
        self._lock = threading.Lock()
        self._redo: Dict[str, Any] = {"running": False, "done": 0, "total": 0, "error": ""}

    @property
    def path(self) -> Path:
        from ..config.layered import CONFIG_DIR
        return self._path or CONFIG_DIR / "backend_config.yaml"

    # ------------------------------------------------------------------ what is in use, and what a switch would cost
    def describe(self) -> dict:
        inner = self._sys.embedder.inner
        online = isinstance(inner, OnlineEmbedder)
        cfg = self._llm._config()
        provider = inner.provider if online else cfg.provider
        offered = (cfg.providers.get(provider.lower()) or {}).get("embedding_model")
        model = inner.model if online else offered
        ids = [d for d in self._documents() if self._sys.vectors.count(d)]
        characters = sum(self._sys.vectors.size(d)[1] for d in ids)
        price = self._price(provider, model) if model else None
        return {"where": "online" if online else "local", "name": inner.name, "provider": provider, "model": model,
                "documents": len(ids), "stale": sum(self._sys.vectors.stale(d) for d in ids), "characters": characters,
                "price_per_million_tokens": price,
                "estimate": None if price is None else characters / _CHARS_PER_TOKEN * price / 1e6,
                "redo": dict(self._redo)}

    def _price(self, provider: str, model: str) -> Optional[float]:
        """US dollars for a million tokens, from the provider's list."""
        profile = self._llm._config().providers.get(provider.lower()) or {}
        try:
            listed = self._llm.listing(provider).get(model) or {}
            return round(float(listed["pricing"]["prompt"]) * 1e6 / float(profile.get("listed_price_tokens") or 1e6), 6)
        except (ServiceError, KeyError, TypeError, ValueError):
            return None

    # ------------------------------------------------------------------ switching
    def choose(self, where: str, provider: Optional[str] = None, model: Optional[str] = None) -> dict:
        with self._lock:
            if self._redo["running"]:
                raise ServiceError("invalid_params", "Documents are still being embedded after the last switch; wait until it is done.")
            if where == "online":
                cfg = self._llm._config()
                provider = provider or cfg.provider
                built = online_embedder(cfg, provider, model, self._sys.usage, None, self._post)
                built._price = self._price(provider, built.model)
            elif where == "local":
                built = self._local()
            else:
                raise ServiceError("invalid_params", f"where is {where!r}; use local or online.")
            try:
                with charged_to("", "settings"):
                    built.embed(["Is this model answering?"])
            except Exception as e:  # noqa: BLE001 - whatever went wrong, the embedder in use stays
                raise ServiceError("processing_failed", f"{built.name} did not give vectors: {str(e)[:300]}") from e
            if built.name == self._sys.embedder.name:
                return self.describe()
            self._sys.embedder.use(built)
            self._save(where, provider if where == "online" else None, built.model if where == "online" else None)
            self._redo.update(running=True, done=0, error="", total=0)
            threading.Thread(target=self._again, name="embed-again", daemon=True).start()
        return self.describe()

    def _again(self) -> None:
        """Every document with vectors, one after another. One that fails is said; the others go on, and it is done when searched."""
        try:
            ids = [d for d in self._documents() if self._sys.vectors.count(d)]
            self._redo["total"] = len(ids)
            with charged_to("", "embeddings"):
                for doc_id in ids:
                    try:
                        self._sys.vectors.make_current(doc_id)
                    except Exception as e:  # noqa: BLE001
                        logger.warning("Embedding %s again failed: %s", doc_id, e)
                        self._redo["error"] = str(e)[:300]
                    self._redo["done"] += 1
        finally:
            self._redo["running"] = False

    def _save(self, where: str, provider: Optional[str], model: Optional[str]) -> None:
        """Put the choice in the user's file, keeping what else is there."""
        path = self.path
        path.parent.mkdir(parents=True, exist_ok=True)
        text = path.read_text(encoding="utf-8") if path.exists() else ""
        data = yaml.safe_load(text) or {}
        choice = {**(data.get("embeddings") or {}), "where": where, "online_provider": provider, "online_model": model}
        if data:
            path.with_suffix(".yaml.bak").write_text(text, encoding="utf-8")
            path.write_text(yaml.safe_dump({**data, "embeddings": choice}, sort_keys=False), encoding="utf-8")
        else:                                           # only comments so far: keep them
            path.write_text(text + "\n" + yaml.safe_dump({"embeddings": choice}, sort_keys=False), encoding="utf-8")
