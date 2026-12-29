"""Choosing who reads scanned pages, while the server runs (D27 section 4, Y3): ``local`` (RapidOCR) or ``online`` (the vision model).

Nothing kept depends on the choice: it applies to the next scanned page. Saved to the user's ``backend_config.yaml``. Server-wide.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

from .errors import ServiceError
from .user_file import save_section
from ..core.document import ocr
from ..orchestrator import packs

TOKENS_PER_PAGE = 1500           # a page picture and its text, roughly: for the estimate the app shows before a scanned document


class OcrApi:
    def __init__(self, system: Any, llm: Any, backend_path: Optional[str]):
        self._sys, self._llm = system, llm
        self._path = Path(backend_path).expanduser() if backend_path else None

    @property
    def path(self) -> Path:
        from ..config.layered import CONFIG_DIR
        return self._path or CONFIG_DIR / "backend_config.yaml"

    def describe(self) -> dict:
        info = self._llm.describe()
        model = info.get("vision_model") or info.get("model")
        price = self._llm.price_of(info["provider"], model) if model else None
        per_page = None if price is None else (price[0] + price[1]) * TOKENS_PER_PAGE / 2 / 1e6
        packs.activate()                                  # a pack downloaded since the service started
        return {"where": self._sys.scanned.where, "provider": info["provider"], "vision_model": model, "price_per_page": per_page,
                "local_ready": ocr.installed()}

    def choose(self, where: str) -> dict:
        if where not in ("local", "online"):
            raise ServiceError("invalid_params", f"where is {where!r}; use local or online.")
        self._sys.scanned.where = where
        save_section(self.path, "ocr", {"where": where})
        return self.describe()
