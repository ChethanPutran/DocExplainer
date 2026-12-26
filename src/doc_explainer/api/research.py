"""The research side of the API: papers, dependencies, the queue, collections and progress. A thin layer over
``ResearchService``: it checks who owns a document and measures it; everything else is decided there."""
from __future__ import annotations

import re
from dataclasses import asdict
from typing import Any, Callable, List, Optional, Tuple

from doc_explainer.core.common.structure import DocumentStructure, NodeKind
from doc_explainer.core.research import difficulty
from doc_explainer.core.usage import charged_to

from .errors import ServiceError
from .schemas import (AreaListOut, AreasBody, CompareBody, PlacementBody, PlacementOut, CollectionBody, CollectionChanges, CollectionList, CollectionOut, DependencyBody, DependencyOut, GroupSuggestions, PaperBody, PaperChanges,
                      PaperDetail, PaperGraph, PaperList, PaperOut, QueueOut, ReferencesBody, ReferencesOut, ReferencesRead, ResearchProgress)
from .time_zone import zone_of

_REFERENCES = re.compile(r"^\W*(?:\d+\W+)?(?:references|bibliography)\W*$", re.I)
_FILE_ID = re.compile(r"(?<!\d)(\d{4}\.\d{4,5})(?:v\d+)?(?!\d)")
_STAMP = re.compile(r"arXiv:(\d{4}\.\d{4,5})(?:v\d+)?\s*\[")        # printed in the margin of page 1; a cited id has no category


def measure(structure: DocumentStructure) -> Tuple[int, float]:
    """(words, difficulty) of what is read: the reference list and what follows it are left out."""
    parts: List[str] = []
    for node in structure.nodes:
        if node.kind is NodeKind.SECTION and _REFERENCES.match(node.title):
            break
        if node.kind in (NodeKind.PARAGRAPH, NodeKind.TABLE, NodeKind.EQUATION):
            parts.append(node.text)
    text = "\n".join(parts)
    return len(text.split()), difficulty(text)


def arxiv_id_of(filename: str, structure: DocumentStructure) -> str:
    first_page = " ".join(n.text for n in structure.nodes if n.page_start == 1 and n.kind is NodeKind.PARAGRAPH)
    found = _STAMP.search(first_page) or _FILE_ID.search(filename)
    return found.group(1) if found else ""


class ResearchApi:
    def __init__(self, system: Any, owned: Callable[[str, str], dict], guard: Callable[[Callable[[], Any]], Any],
                 delete_collection: Callable[[str, str], None]):
        self._sys, self._owned, self._guard = system, owned, guard
        self._delete_collection = delete_collection

    @property
    def _research(self):
        return self._sys.research

    # ------------------------------------------------------------------ papers
    def papers(self, user_id: str, collection_id: Optional[str] = None, status: Optional[str] = None) -> PaperList:
        return PaperList(papers=self._guard(lambda: self._research.papers(user_id, collection_id, status)))

    def add_paper(self, user_id: str, body: PaperBody) -> PaperOut:
        given = body.model_dump(exclude_none=True)
        if body.doc_id:
            record = self._owned(user_id, body.doc_id)
            structure = self._guard(lambda: self._sys.structure(body.doc_id))
            words, hard = measure(structure)
            found = {"title": record["title"], "pages": record.get("pages") or structure.page_count,
                     "arxiv_id": arxiv_id_of(record["filename"], structure)}
            given = {**{k: v for k, v in found.items() if v}, **given, "words": words, "difficulty": hard}
        if not given.get("title"):
            raise ServiceError("invalid_params", "Give the title of the paper, or the document it is.")
        return PaperOut.model_validate(self._guard(lambda: self._research.add_paper(user_id, **given)))

    def paper(self, user_id: str, paper_id: str) -> PaperDetail:
        return PaperDetail.model_validate(self._guard(lambda: self._research.paper(user_id, paper_id)))

    def update_paper(self, user_id: str, paper_id: str, body: PaperChanges) -> PaperOut:
        changes = body.model_dump(exclude_none=True, include=set(PaperChanges.model_fields))
        return PaperOut.model_validate(self._guard(lambda: self._research.update_paper(user_id, paper_id, **changes)))

    def add_reading_time(self, user_id: str, paper_id: str, seconds: float) -> PaperOut:
        return PaperOut.model_validate(self._guard(lambda: self._research.add_reading_time(user_id, paper_id, seconds)))

    def delete_paper(self, user_id: str, paper_id: str) -> None:
        self._guard(lambda: self._research.delete_paper(user_id, paper_id))

    # ------------------------------------------------------------------ where a paper belongs (D21)
    def areas(self, user_id: str) -> AreaListOut:
        return AreaListOut(areas=[asdict(a) for a in self._guard(lambda: self._sys.placements.areas(user_id))])

    def save_areas(self, user_id: str, body: AreasBody) -> AreaListOut:
        found = self._guard(lambda: self._sys.placements.save_areas(user_id, [a.model_dump() for a in body.areas], body.moved))
        return AreaListOut(areas=[asdict(a) for a in found])

    def _placement(self, user_id: str, found: dict) -> PlacementOut:
        doc_id = self._sys.research_store.paper(user_id, found["paper_id"]).doc_id
        return PlacementOut.model_validate({**found, "abstract": self._guard(lambda: self._sys.summaries(doc_id)) if doc_id else ""})

    def placement(self, user_id: str, paper_id: str) -> PlacementOut:
        return self._placement(user_id, self._guard(lambda: self._sys.placements.placement(user_id, paper_id)))

    def compare_placement(self, user_id: str, paper_id: str, body: CompareBody) -> PlacementOut:
        doc_id = self._guard(lambda: self._research.paper(user_id, paper_id))["paper"]["doc_id"]
        if doc_id:
            self._owned(user_id, doc_id)
        with charged_to(user_id, "placement", doc_id):
            return self._placement(user_id, self._guard(lambda: self._sys.placements.compare(
                user_id, paper_id, body.guess.model_dump() if body.guess else None, body.skip, body.again)))

    def save_placement(self, user_id: str, paper_id: str, body: PlacementBody) -> PlacementOut:
        given = body.model_dump()
        return self._placement(user_id, self._guard(lambda: self._sys.placements.save(user_id, paper_id, given, given.pop("relations"))))

    # ------------------------------------------------------------------ dependencies
    def set_dependency(self, user_id: str, paper_id: str, prerequisite_id: str, body: DependencyBody) -> DependencyOut:
        changes = body.model_dump(exclude_none=True, include=set(DependencyBody.model_fields))
        return DependencyOut.model_validate(self._guard(lambda: self._research.set_dependency(user_id, paper_id, prerequisite_id, **changes)))

    def remove_dependency(self, user_id: str, paper_id: str, prerequisite_id: str) -> None:
        self._guard(lambda: self._research.remove_dependency(user_id, paper_id, prerequisite_id))

    def graph(self, user_id: str, collection_id: Optional[str] = None) -> PaperGraph:
        return PaperGraph.model_validate(self._guard(lambda: self._research.graph(user_id, collection_id)))

    # ------------------------------------------------------------------ the queue
    def queue(self, user_id: str) -> QueueOut:
        return QueueOut(items=self._guard(lambda: self._research.queue(user_id)))

    def enqueue(self, user_id: str, paper_ids: List[str]) -> QueueOut:
        return QueueOut(items=self._guard(lambda: self._research.enqueue(user_id, paper_ids)))

    def reorder(self, user_id: str, paper_ids: List[str]) -> QueueOut:
        return QueueOut(items=self._guard(lambda: self._research.reorder(user_id, paper_ids)))

    def dequeue(self, user_id: str, paper_id: str) -> QueueOut:
        return QueueOut(items=self._guard(lambda: self._research.dequeue(user_id, paper_id)))

    # ------------------------------------------------------------------ collections and progress
    def collections(self, user_id: str, time_zone: Optional[str] = None) -> CollectionList:
        return CollectionList(collections=self._guard(lambda: self._research.collections(user_id, zone_of(time_zone))))

    def add_collection(self, user_id: str, body: CollectionBody) -> CollectionOut:
        return CollectionOut.model_validate(self._guard(lambda: self._research.add_collection(user_id, **body.model_dump())))

    def update_collection(self, user_id: str, collection_id: str, body: CollectionChanges) -> CollectionOut:
        changes = body.model_dump(exclude_none=True, include=set(CollectionChanges.model_fields))
        return CollectionOut.model_validate(self._guard(lambda: self._research.update_collection(user_id, collection_id, **changes)))

    def delete_collection(self, user_id: str, collection_id: str) -> None:
        self._delete_collection(user_id, collection_id)                 # with the conversations about it

    def suggest_groups(self, user_id: str) -> GroupSuggestions:
        return GroupSuggestions.model_validate(self._guard(lambda: self._research.suggest_groups(user_id)))

    # ------------------------------------------------------------------ references
    def import_references(self, user_id: str, body: ReferencesBody) -> ReferencesRead:
        return ReferencesRead.model_validate(self._guard(lambda: self._sys.references.load(user_id, body.text, body.collection_id or "", body.dry_run)))

    def export_references(self, user_id: str, collection_id: Optional[str] = None) -> ReferencesOut:
        return ReferencesOut.model_validate(self._guard(lambda: self._sys.references.export(user_id, collection_id or "")))

    def progress(self, user_id: str, time_zone: Optional[str] = None) -> ResearchProgress:
        return ResearchProgress.model_validate(self._guard(lambda: self._research.progress(user_id, zone_of(time_zone))))
