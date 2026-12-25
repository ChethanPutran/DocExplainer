"""Choosing the language model while the server runs.

A choice is TRIED first (one tiny request); only a model that answers is put into use and written to the user's
``llm_config.yaml``. Clients can pick among the providers in that file, never an endpoint of their own (the server's
API key is sent to it), and never see or send keys: those stay in the server's environment.
"""
from __future__ import annotations

import base64
import dataclasses
import os
import struct
import threading
import zlib
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, List, Optional

import httpx
import yaml

from .errors import ServiceError

# The config package is imported only when used: importing it loads ``.env``, and this module is imported before the
# server has read its own settings, which must not change just because a model page exists.
if TYPE_CHECKING:
    from doc_explainer.config.llm import LLMConfig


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


class LlmSettings:
    def __init__(self, system: Any, config_path: Optional[str] = None,
                 build: Callable[["LLMConfig"], Any] = _real_client):
        self._sys, self._build = system, build
        self._path = Path(config_path).expanduser() if config_path else None
        self._lock = threading.Lock()

    @property
    def path(self) -> Path:
        from doc_explainer.config.layered import CONFIG_DIR

        return self._path or CONFIG_DIR / "llm_config.yaml"

    def _config(self) -> "LLMConfig":
        from doc_explainer.config.llm import LLMConfig

        return LLMConfig.load(str(self._path) if self._path else None)

    def describe(self) -> dict:
        cfg = self._config()
        return {"provider": cfg.provider, "model": cfg.resolved_model, "vision_model": cfg.resolved_vision_model,
                "env_override": [k for k in ("DOC_EXPLAINER_LLM_PROVIDER", "DOC_EXPLAINER_LLM_MODEL") if os.getenv(k)],
                "providers": [{"name": name, "default_model": p.get("model") or "",
                               "default_vision_model": p.get("vision_model") or "", "key_env": p.get("api_key_env") or "",
                               "key_set": not p.get("api_key_env") or bool(os.getenv(p["api_key_env"]))}
                              for name, p in cfg.providers.items()]}

    def models(self, provider: str) -> List[str]:
        """What the provider says it offers (only providers with a listed endpoint can be asked)."""
        profile = self._profile(provider)
        url = profile.get("models_url") or (profile.get("base_url") and profile["base_url"].rstrip("/") + "/models")
        if not url:
            return []
        key = os.getenv(profile.get("api_key_env") or "")
        try:
            response = httpx.get(url, timeout=15,
                                 headers={"Authorization": f"Bearer {key}"} if key else {})
            response.raise_for_status()
            return sorted(str(m["id"]).removeprefix("models/") for m in response.json()["data"])   # (Gemini's prefix)
        except (httpx.HTTPError, ValueError, KeyError, TypeError) as e:
            raise ServiceError("processing_failed", f"Could not get the model list of {provider}: {str(e)[:200]}")

    def _profile(self, provider: str) -> dict:
        profile = self._config().providers.get(provider)
        if profile is None:
            raise ServiceError("invalid_params", f"Unknown provider {provider!r}.")
        return profile

    def select(self, provider: str, model: Optional[str] = None, vision_model: Optional[str] = None) -> dict:
        """Try ``model`` (None = the provider's default); if it answers, use it from now on and save the choice.

        A ``vision_model`` that was named is tried with a picture too."""
        profile = self._profile(provider)
        env = profile.get("api_key_env")
        if env and not os.getenv(env):
            raise ServiceError("processing_failed", f"{provider} needs {env}. Add it to the server's .env and restart the server.")
        model = (model or "").strip() or None
        vision_model = (vision_model or "").strip() or None
        cfg = dataclasses.replace(self._config(), provider=provider, model=model, vision_model=vision_model, base_url=None)
        with self._lock:
            try:
                tried = cfg.resolved_model
                wrapper, vision = self._build(cfg), None
                self._sys.try_llm(wrapper)
                if cfg.resolved_vision_model != cfg.resolved_model:
                    tried = cfg.resolved_vision_model
                    vision = self._build(dataclasses.replace(cfg, model=tried))
                if vision_model:
                    self._sys.try_llm(vision or wrapper, image=_test_picture())
            except Exception as e:  # noqa: BLE001 - whatever the provider says, the old model stays
                raise ServiceError("processing_failed", f"{provider} / {tried} did not answer: {str(e)[:300]}")
            self._sys.use_llm(wrapper, vision)
            self._save(provider, model, vision_model)
        return self.describe()

    def _save(self, provider: str, model: Optional[str], vision_model: Optional[str]) -> None:
        """Put the choice in the user's file, keeping what else is there."""
        path = self.path
        path.parent.mkdir(parents=True, exist_ok=True)
        text = path.read_text(encoding="utf-8") if path.exists() else ""
        data = yaml.safe_load(text) or {}
        choice = {**(data.get("llm") or {}), "provider": provider, "model": model,
                  "vision_model": vision_model}
        choice.pop("base_url", None)                    # an endpoint set for the old provider must not follow
        if data:
            path.with_suffix(".yaml.bak").write_text(text, encoding="utf-8")
            path.write_text(yaml.safe_dump({**data, "llm": choice}, sort_keys=False), encoding="utf-8")
        else:                                           # only comments so far: keep them
            path.write_text(text + "\n" + yaml.safe_dump({"llm": choice}, sort_keys=False), encoding="utf-8")
