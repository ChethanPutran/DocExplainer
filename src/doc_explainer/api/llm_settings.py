"""Choosing the language model while the server runs.

A choice is TRIED first (one tiny request); only a model that answers is put into use and written to the user's
``llm_config.yaml``. Clients can pick among the providers in that file, never an endpoint of their own (the server's
API key is sent to it), and never see or send keys: those stay in the server's environment, or in the file the app on this computer
writes (``config/keys.py``, D29), which ``reload_keys`` reads again.
"""
from __future__ import annotations

import base64
import dataclasses
import os
import struct
import threading
import time
import zlib
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Tuple

import httpx
import yaml

from .errors import ServiceError

# The config package is imported only when used: importing it loads ``.env``, and this module is imported before the
# server has read its own settings, which must not change just because a model page exists.
if TYPE_CHECKING:
    from doc_explainer.config.llm import LLMConfig


_PRICES_KEPT, _ASK_AGAIN = 6 * 3600, 300           # seconds


def _real_client(cfg: "LLMConfig") -> Any:
    from doc_explainer.core.llm.factories.llm_factory import LLMFactory

    from .factory import llm_kwargs

    return LLMFactory.create(cfg.provider, instance_name="system", model_name=cfg.resolved_model, **llm_kwargs(cfg))


def _test_picture(side: int = 32) -> str:
    """A small white PNG, to find out whether a model can be sent pictures."""
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    raw = (b"\x00" + b"\xff" * side) * side                       # greyscale, one filter byte per row
    png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", side, side, 8, 0, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))
    return base64.b64encode(png).decode()


def _price(pricing: dict, name: str, tokens: Optional[int]) -> Optional[float]:
    """US dollars for a million tokens. Lists differ in how many tokens a price is for; a negative one means "it varies"."""
    try:
        value = float(pricing[name])
    except (KeyError, TypeError, ValueError):
        return None
    return round(value * 1_000_000 / tokens, 6) if tokens and value >= 0 else None


def _levels(listed: dict, profile: dict) -> Optional[List[str]]:
    """The reasoning levels a model takes; [] = it does not reason, None = the provider does not say."""
    from doc_explainer.config.llm import REASONING_LEVELS

    known, tags, told = profile.get("reasoning_levels") or {}, listed.get("tags"), listed.get("reasoning")
    if listed["id"] in known:
        return list(known[listed["id"]])
    if isinstance(told, dict):                                                                   # OpenRouter
        efforts = told.get("supported_efforts") or REASONING_LEVELS
        return [level for level in REASONING_LEVELS if level in efforts and not (level == "none" and told.get("mandatory"))]
    if "supported_parameters" in listed:
        return list(REASONING_LEVELS) if "reasoning" in (listed["supported_parameters"] or []) else []
    if tags is not None:                                                                         # AIRouter
        return list(REASONING_LEVELS[:5]) if "reasoning" in tags else []
    return None


def _model(listed: dict, profile: dict) -> Optional[dict]:
    """One entry of a provider's list; None for what cannot chat (embeddings, speech, pictures). Providers tell different things
    about a model, and what one does not tell stays None or 0."""
    architecture, tags = listed.get("architecture") or {}, listed.get("tags")
    outputs = architecture.get("output_modalities")
    if listed.get("type", "language") not in ("language", "model") or (outputs and "text" not in outputs):
        return None
    sees = "image" in architecture["input_modalities"] if architecture.get("input_modalities") else "vision" in tags if tags is not None else None
    pricing, price_tokens = listed.get("pricing") or {}, profile.get("listed_price_tokens")
    return {"id": str(listed["id"]).removeprefix("models/"),                                     # (Gemini's prefix)
            "input_price": _price(pricing, "prompt", price_tokens), "output_price": _price(pricing, "completion", price_tokens),
            "vision": sees, "reasoning_levels": _levels(listed, profile), "context": int(listed.get("context_length") or 0)}


class LlmSettings:
    def __init__(self, system: Any, config_path: Optional[str] = None,
                 build: Callable[["LLMConfig"], Any] = _real_client):
        self._sys, self._build = system, build
        self._path = Path(config_path).expanduser() if config_path else None
        self._lock = threading.Lock()
        self._prices: Dict[str, Tuple[float, dict]] = {}       # provider -> (when to ask again, {model: (in, out)})
        self._lists: Dict[str, Tuple[float, Dict[str, dict]]] = {}   # provider -> (when to ask again, {id: entry})

    @property
    def path(self) -> Path:
        from doc_explainer.config.layered import CONFIG_DIR

        return self._path or CONFIG_DIR / "llm_config.yaml"

    def _config(self) -> "LLMConfig":
        from doc_explainer.config.llm import LLMConfig

        return LLMConfig.load(str(self._path) if self._path else None)

    def describe(self) -> dict:
        from doc_explainer.config import keys

        cfg = self._config()
        return {"provider": cfg.provider, "model": cfg.resolved_model, "vision_model": cfg.resolved_vision_model,
                "keys_file": str(keys.path()), "connected": getattr(self._sys.llm, "llm", True) is not None,
                "reasoning_level": cfg.reasoning_level,
                "env_override": [k for k in ("DOC_EXPLAINER_LLM_PROVIDER", "DOC_EXPLAINER_LLM_MODEL", "DOC_EXPLAINER_LLM_REASONING_LEVEL")
                                 if os.getenv(k)],
                "providers": [{"name": name, "default_model": p.get("model") or "",
                               "default_vision_model": p.get("vision_model") or "", "key_env": p.get("api_key_env") or "",
                               "key_set": not p.get("api_key_env") or bool(os.getenv(p["api_key_env"])),
                               "key_source": keys.source(p.get("api_key_env") or "")}
                              for name, p in cfg.providers.items()]}

    def _listed(self, provider: str) -> List[dict]:
        """The provider's list as it sends it (only providers with a listed endpoint can be asked)."""
        profile = self._profile(provider)
        url = profile.get("models_url") or (profile.get("base_url") and profile["base_url"].rstrip("/") + "/models")
        if not url:
            return []
        key = os.getenv(profile.get("api_key_env") or "")
        try:
            response = httpx.get(url, timeout=15,
                                 headers={"Authorization": f"Bearer {key}"} if key else {})
            response.raise_for_status()
            data = response.json()["data"]
            if not isinstance(data, list):
                raise TypeError("data is not a list")
            return data
        except (httpx.HTTPError, ValueError, KeyError, TypeError, AttributeError) as e:
            raise ServiceError("processing_failed", f"Could not get the model list of {provider}: {str(e)[:200]}")

    def models(self, provider: str) -> List[dict]:
        """The models of the provider that can chat."""
        profile = self._profile(provider)
        try:
            listed = [_model(m, profile) for m in self._listed(provider)]
        except (KeyError, TypeError, AttributeError) as e:
            raise ServiceError("processing_failed", f"Could not get the model list of {provider}: {str(e)[:200]}")
        return sorted((m for m in listed if m), key=lambda m: m["id"])

    def listing(self, provider: str) -> Dict[str, dict]:
        """Every entry of the provider's list by id, speech and embeddings too, kept for some hours (prices of speech are read here)."""
        until, entries = self._lists.get(provider, (0.0, {}))
        if time.monotonic() >= until:
            entries = {str(m.get("id")): m for m in self._listed(provider) if isinstance(m, dict)}
            self._lists[provider] = time.monotonic() + _PRICES_KEPT, entries
        return entries

    def price_of(self, provider: str, model: str) -> Optional[Tuple[float, float]]:
        """US dollars for a million tokens in and out, from the provider's list; None = not known. Lists are kept for some hours."""
        profile = self._config().providers.get(provider)
        if profile is None:
            return None
        if not profile.get("api_key_env"):
            return 0.0, 0.0                             # runs on this computer
        until, prices = self._prices.get(provider, (0.0, {}))
        if time.monotonic() >= until:
            try:
                prices = {m["id"]: (m["input_price"], m["output_price"]) for m in self.models(provider)
                          if m["input_price"] is not None and m["output_price"] is not None}
                until = time.monotonic() + _PRICES_KEPT
            except ServiceError:                        # an estimate can wait; the old list is better than none
                until = time.monotonic() + _ASK_AGAIN
            self._prices[provider] = until, prices
        return prices.get(model)

    def account_pages(self) -> dict:
        """Where the provider in use shows the balance and its own list of requests ("" = not known)."""
        cfg = self._config()
        profile = cfg.providers.get(cfg.provider) or {}
        return {"provider": cfg.provider, "credits_url": profile.get("credits_url") or "", "logs_url": profile.get("logs_url") or ""}

    def _profile(self, provider: str) -> dict:
        profile = self._config().providers.get(provider)
        if profile is None:
            raise ServiceError("invalid_params", f"Unknown provider {provider!r}.")
        return profile

    def select(self, provider: str, model: Optional[str] = None, vision_model: Optional[str] = None,
               reasoning_level: Optional[str] = None) -> dict:
        """Try ``model`` (None = the provider's default); if it answers, use it from now on and save the choice.

        A ``vision_model`` that was named is tried with a picture too. ``reasoning_level`` (None = the model's own way) is
        for ``model`` only: another model may refuse it."""
        profile = self._profile(provider)
        env = profile.get("api_key_env")
        if env and not os.getenv(env):
            raise ServiceError("model_not_connected", f"{provider} needs {env}. Add your key in Settings > Model.")
        model = (model or "").strip() or None
        vision_model = (vision_model or "").strip() or None
        cfg = dataclasses.replace(self._config(), provider=provider, model=model, vision_model=vision_model, base_url=None,
                                  reasoning_level=reasoning_level)
        with self._lock:
            try:
                tried = cfg.resolved_model
                wrapper, vision = self._build(cfg), None
                self._sys.try_llm(wrapper)
                if cfg.resolved_vision_model != cfg.resolved_model:
                    tried = cfg.resolved_vision_model
                    vision = self._build(dataclasses.replace(cfg, model=tried, reasoning_level=None))
                if vision_model:
                    self._sys.try_llm(vision or wrapper, image=_test_picture())
            except Exception as e:  # noqa: BLE001 - whatever the provider says, the old model stays
                raise ServiceError("processing_failed", f"{provider} / {tried} did not answer: {str(e)[:300]}")
            self._sys.use_llm(wrapper, vision)
            self._save(provider, model, vision_model, reasoning_level)
        return self.describe()

    def reload_keys(self) -> dict:
        """Read the keys file again (D29). The provider in use gets a model built with its key now (no request is sent), or none when
        its key is gone. No key travels through here: the app wrote the file on this computer."""
        from doc_explainer.config import keys

        with self._lock:
            keys.load()
            cfg = self._config()
            if cfg.missing_key:
                self._sys.llm.disconnect(cfg.missing_key)
            else:
                vision = cfg.resolved_vision_model
                self._sys.use_llm(self._build(cfg), self._build(dataclasses.replace(cfg, model=vision, reasoning_level=None))
                                  if vision != cfg.resolved_model else None)
        return self.describe()

    def _save(self, provider: str, model: Optional[str], vision_model: Optional[str],
              reasoning_level: Optional[str]) -> None:
        """Put the choice in the user's file, keeping what else is there."""
        path = self.path
        path.parent.mkdir(parents=True, exist_ok=True)
        text = path.read_text(encoding="utf-8") if path.exists() else ""
        data = yaml.safe_load(text) or {}
        choice = {**(data.get("llm") or {}), "provider": provider, "model": model,
                  "vision_model": vision_model, "reasoning_level": reasoning_level}
        choice.pop("base_url", None)                    # an endpoint set for the old provider must not follow
        if data:
            path.with_suffix(".yaml.bak").write_text(text, encoding="utf-8")
            path.write_text(yaml.safe_dump({**data, "llm": choice}, sort_keys=False), encoding="utf-8")
        else:                                           # only comments so far: keep them
            path.write_text(text + "\n" + yaml.safe_dump({"llm": choice}, sort_keys=False), encoding="utf-8")
