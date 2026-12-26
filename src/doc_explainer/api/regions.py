"""Equations, figures and tables of a page, and their explanation (docs/design/d14-equations-and-figures.md)."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, List

from doc_explainer.core.document import regions as found
from doc_explainer.core.usage import charged_to

from .errors import ServiceError
from .schemas import RegionExplanationOut, RegionOut, RegionsOut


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

    def _of(self, rec: dict, page: int) -> List[found.Region]:
        path = Path(rec.get("path") or "")
        if Path(rec.get("filename", "")).suffix.lower() != ".pdf":
            return []
        if not path.is_file():
            raise ServiceError("file_missing", "The server no longer has the file of this document. Open the document again.")
        return self._guard(lambda: found.regions_of(path, page))
