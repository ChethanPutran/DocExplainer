"""Equations, figures and tables of a page, and their explanation (docs/design/d14-equations-and-figures.md)."""
from __future__ import annotations

import base64
import logging
from pathlib import Path
from typing import Any, Callable, List, Optional

from doc_explainer.core.document import regions as found
from doc_explainer.core.usage import charged_to

from .errors import ServiceError
from .schemas import GlanceFigure, GlanceOut, RegionExplanationOut, RegionOut, RegionsOut

logger = logging.getLogger(__name__)
FIGURE_PAGES = 12             # where the main figure of a paper is, if it has one


class RegionsApi:
    def __init__(self, system: Any, owned: Callable[[str, str], dict], guard: Callable):
        self._sys, self._owned, self._guard = system, owned, guard

    def list(self, user_id: str, doc_id: str, page: int) -> RegionsOut:
        return RegionsOut(regions=[RegionOut(id=r.id, kind=r.kind, page=r.page, bbox=list(r.bbox), label=r.label, text=r.text)
                                   for r in self._of(self._owned(user_id, doc_id), page)])

    def explain(self, user_id: str, doc_id: str, region_id: str, again: bool = False, language: str = "") -> RegionExplanationOut:
        rec = self._owned(user_id, doc_id)
        parts = region_id.split("-")
        page = int(parts[1]) if len(parts) == 4 and parts[1].isdecimal() and len(parts[1]) < 7 else 0
        region = next((r for r in self._of(rec, page) if r.id == region_id), None)
        if region is None:
            raise ServiceError("region_not_found", "There is no such equation, figure or table in this document.")
        if rec.get("indexed_pages") and region.page > rec["indexed_pages"]:
            raise ServiceError("not_processed", f"Page {region.page} is not processed yet. Process it first, then ask again.")
        with charged_to(user_id, "chat", doc_id):
            answer = self._guard(lambda: self._sys.regions.explain(doc_id, region, lambda: found.picture_of(rec["path"], region), found.VERSION, again, language))
        return RegionExplanationOut(id=region.id, kind=region.kind, page=region.page, label=region.label, **answer)

    def glance(self, user_id: str, doc_id: str) -> GlanceOut:
        """For a quick pass: what a paper says about itself, without the model."""
        rec = self._owned(user_id, doc_id)
        conclusion, page = self._guard(lambda: self._sys.papers.conclusion(doc_id) if self._sys.content_store.exists(doc_id) else ("", 0))
        return GlanceOut(abstract=self._guard(lambda: self._sys.summaries.whole(doc_id)), conclusion=conclusion, conclusion_page=page, figure=self._figure(rec))

    def _figure(self, rec: dict) -> Optional[GlanceFigure]:
        """The first with a caption. A page without one is a loss, not a failure: the rest is still worth reading."""
        path = Path(rec.get("path") or "")
        if Path(rec.get("filename", "")).suffix.lower() != ".pdf" or not path.is_file():
            return None
        try:
            first = next((r for page in range(1, FIGURE_PAGES + 1) for r in found.regions_of(path, page) if r.kind == found.FIGURE and r.text), None)
            return GlanceFigure(page=first.page, caption=first.text, picture=base64.b64encode(found.picture_of(path, first, dpi=130)).decode("ascii")) if first else None
        except Exception as e:  # noqa: BLE001 - whatever is wrong with the file
            logger.warning("No figure for %s: %s", rec["doc_id"], e)
            return None

    def _of(self, rec: dict, page: int) -> List[found.Region]:
        path = Path(rec.get("path") or "")
        if Path(rec.get("filename", "")).suffix.lower() != ".pdf":
            return []
        if not path.is_file():
            raise ServiceError("file_missing", "The server no longer has the file of this document. Open the document again.")
        return self._guard(lambda: found.regions_of(path, page))
