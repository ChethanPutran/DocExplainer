"""The research journey's operations. Each change is one transaction; readiness, order and totals are computed on reading.

Results are plain dictionaries, ready for the API.
"""
from __future__ import annotations

import datetime as dt
import re
import time
import uuid
from dataclasses import asdict, dataclass
from enum import Enum
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence

from ..common.ports import Embedder
from . import estimate, graph, grouping
from .models import (COMPLETED, Collection, Dependency, Depth, Paper, Priority, Readiness, ReadingSession, ResearchError, State,
                     Status, Strength)
from .progress import summarize
from .store import SqliteResearchStore

_ARXIV = re.compile(r"^(?:arxiv:)?(\d{4}\.\d{4,5}|[a-z-]+(?:\.[a-z]{2})?/\d{7})(?:v\d+)?$", re.I)
_PRIORITY = {Priority.HIGH: 0, Priority.NORMAL: 1, Priority.LOW: 2}
_PAPER_FIELDS = {"title", "authors", "year", "arxiv_id", "doi", "url", "pages", "status", "depth", "priority", "deadline"}
_COLLECTION_FIELDS = {"name", "description", "objective", "target_date"}


def title_key(title: str) -> str:
    return " ".join(re.sub(r"[^\w]+", " ", title.lower()).split())


def clean_arxiv(value: str) -> str:
    """The id without prefix or version: v1 and v2 are the same paper."""
    value = (value or "").strip()
    match = _ARXIV.match(value)
    if value and not match:
        raise ResearchError("invalid_params", f"{value!r} is not an arXiv id. An example is 1706.03762.")
    return match.group(1).lower() if match else ""


def clean_doi(value: str) -> str:
    return re.sub(r"^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)", "", (value or "").strip(), flags=re.I).lower()


def clean_date(value: str) -> str:
    value = (value or "").strip()
    if value:
        try:
            return dt.date.fromisoformat(value).isoformat()
        except ValueError:
            raise ResearchError("invalid_params", f"{value!r} is not a date like 2027-01-31.") from None
    return ""


_CLEAN: Dict[str, Callable[[Any], Any]] = {
    "arxiv_id": clean_arxiv, "doi": clean_doi, "deadline": clean_date, "target_date": clean_date,
    "status": Status, "depth": Depth, "priority": Priority,
    **{name: lambda v: str(v).strip() for name in ("title", "authors", "url", "name", "description", "objective")},
}


def _cleaned(values: Mapping[str, Any], allowed: Iterable[str]) -> Dict[str, Any]:
    out = {k: _CLEAN.get(k, lambda v: v)(v) for k, v in values.items() if k in allowed and v is not None}
    for name in ("title", "name"):
        if name in out and not out[name]:
            raise ResearchError("invalid_params", f"The {name} cannot be empty.")
    return out


def _plain(item: Any) -> Dict[str, Any]:
    return {k: v.value if isinstance(v, Enum) else v for k, v in asdict(item).items()}


@dataclass
class _Desk:
    """Everything of one reader, read once, with what follows from it."""
    papers: Dict[str, Paper]
    dependencies: List[Dependency]
    collections: List[Collection]
    members: Dict[str, List[str]]
    sessions: List[ReadingSession]
    placed: Dict[str, Dict[str, Any]]

    def __post_init__(self) -> None:
        self.status = {p.id: p.status for p in self.papers.values()}
        self.needs = graph.prerequisite_map(self.dependencies)
        self.blocking = graph.prerequisite_map(self.dependencies, blocking_only=True)
        self.readiness = {i: graph.readiness(i, self.blocking, self.status) for i in self.papers}
        self.unlocks = graph.unlock_counts(self.blocking, self.status)
        self.spent: Dict[str, float] = {}
        for s in self.sessions:
            self.spent[s.paper_id] = self.spent.get(s.paper_id, 0.0) + s.seconds / 60
        factor = {d: estimate.personal_factor([
            (estimate.base_minutes(p), self.spent.get(p.id, 0.0))
            for p in sorted(self.papers.values(), key=lambda p: -p.completed_at) if p.depth is d and p.status in COMPLETED]) for d in Depth}
        self.minutes = {p.id: estimate.base_minutes(p) * factor[p.depth] for p in self.papers.values()}

    def order_key(self, paper_id: str):
        p = self.papers[paper_id]
        return _PRIORITY[p.priority], p.deadline or "9999", -self.unlocks.get(paper_id, 0), self.minutes[paper_id]


class ResearchService:
    def __init__(self, store: SqliteResearchStore, clock: Callable[[], float] = time.time, embedder: Optional[Embedder] = None,
                 summary_of: Callable[[str], str] = lambda doc_id: ""):
        """``embedder`` and ``summary_of`` (the abstract of a document) are needed for ``suggest_groups`` only."""
        self.store, self.clock, self._embedder, self._summary_of = store, clock, embedder, summary_of
        self._vectors: Dict[str, List[float]] = {}          # of titles and abstracts, so that asking again is quick

    # ------------------------------------------------------------------ reading what is stored
    def _desk(self, user_id: str) -> _Desk:
        with self.store.transaction():                      # one consistent picture
            return _Desk({p.id: p for p in self.store.papers(user_id)}, self.store.dependencies(user_id),
                         self.store.collections(user_id), self.store.members(user_id), self.store.sessions(user_id),
                         {i: parts["final"] for i, parts in self.store.placements(user_id).items() if "final" in parts})

    @staticmethod
    def _known(desk: _Desk, *paper_ids: str) -> None:
        for paper_id in paper_ids:
            if paper_id not in desk.papers:
                raise ResearchError("paper_not_found", f"Paper {paper_id!r} not found.")

    @staticmethod
    def _collection_of(desk: _Desk, collection_id: str) -> Collection:
        found = next((c for c in desk.collections if c.id == collection_id), None)
        if found is None:
            raise ResearchError("collection_not_found", f"Collection {collection_id!r} not found.")
        return found

    @staticmethod
    def _paper_view(desk: _Desk, paper_id: str) -> Dict[str, Any]:
        p, placed = desk.papers[paper_id], desk.placed.get(paper_id, {})
        return {**_plain(p), "areas": placed.get("areas", []), "contribution": placed.get("kind", ""), "placed": bool(placed), "readiness": desk.readiness[paper_id].value,
                "blocked_by": graph.blockers(paper_id, desk.blocking, desk.status) if desk.readiness[paper_id] is Readiness.BLOCKED else [],
                "unlocks": desk.unlocks.get(paper_id, 0), "estimated_minutes": round(desk.minutes[paper_id], 1),
                "estimate_is_rough": estimate.is_rough(p), "spent_minutes": round(desk.spent.get(paper_id, 0.0), 1),
                "collections": [c for c, ids in desk.members.items() if paper_id in ids]}

    # ------------------------------------------------------------------ papers
    def papers(self, user_id: str, collection_id: Optional[str] = None, status: Optional[str] = None) -> List[Dict[str, Any]]:
        desk = self._desk(user_id)
        ids: Iterable[str] = desk.papers
        if collection_id:
            self._collection_of(desk, collection_id)
            ids = desk.members.get(collection_id, [])
        return [self._paper_view(desk, i) for i in ids if not status or desk.papers[i].status is Status(status)]

    def paper(self, user_id: str, paper_id: str) -> Dict[str, Any]:
        """The paper, with what it builds on and what builds on it (suggestions included, rejected ones not)."""
        desk = self._desk(user_id)
        self._known(desk, paper_id)
        shown = [d for d in desk.dependencies if d.state is not State.REJECTED]
        return {"paper": self._paper_view(desk, paper_id),
                "prerequisites": [_plain(d) for d in shown if d.paper_id == paper_id],
                "dependents": [_plain(d) for d in shown if d.prerequisite_id == paper_id]}

    @staticmethod
    def same_paper(papers: Iterable[Paper], arxiv_id: str, doi: str, title: str) -> Optional[Paper]:
        """By arXiv id, then DOI, then title. Equal titles with different ids are different papers."""
        papers = list(papers)
        for name, value in (("arxiv_id", arxiv_id), ("doi", doi)):
            found = next((p for p in papers if value and getattr(p, name) == value), None)
            if found:
                return found
        key = title_key(title)
        return next((p for p in papers if key and title_key(p.title) == key
                     and not (p.arxiv_id and arxiv_id) and not (p.doi and doi)), None)

    def collection_papers(self, user_id: str, collection_id: str) -> List[str]:
        self._collection_of(self._desk(user_id), collection_id)
        return self.store.members(user_id).get(collection_id, [])

    def add_paper(self, user_id: str, title: str, doc_id: str = "", words: int = 0, difficulty: float = 1.0,
                  **details: Any) -> Dict[str, Any]:
        """Add a paper, or complete the one that is already there: a paper exists once, however it is found."""
        given = _cleaned({"title": title, **details}, _PAPER_FIELDS)
        with self.store.transaction():
            papers = self.store.papers(user_id)
            paper = next((p for p in papers if doc_id and p.doc_id == doc_id), None) or self.same_paper(
                papers, given.get("arxiv_id", ""), given.get("doi", ""), given["title"])
            new = paper is None
            if paper is None:
                paper = Paper(id=uuid.uuid4().hex, title=given["title"], created_at=self.clock())
                self.store.add_paper(user_id, paper)
            for name, value in given.items():
                if new or not getattr(paper, name):         # what the reader has set is not overwritten
                    self._set(paper, name, value)
            if doc_id and (new or not paper.doc_id):
                paper.doc_id = doc_id
            if words and paper.doc_id == doc_id:
                paper.words, paper.difficulty = words, difficulty
            if not paper.url and paper.arxiv_id:
                paper.url = f"https://arxiv.org/abs/{paper.arxiv_id}"
            self._check_unique(papers, paper)
            self.store.save_paper(user_id, paper)
            return self._paper_view(self._desk(user_id), paper.id)

    @staticmethod
    def _check_unique(papers: Iterable[Paper], paper: Paper) -> None:
        for name, label in (("arxiv_id", "arXiv id"), ("doi", "DOI")):
            value = getattr(paper, name)
            if value and any(p.id != paper.id and getattr(p, name) == value for p in papers):
                raise ResearchError("paper_exists", f"Another paper already has the {label} {value}.")

    def _set(self, paper: Paper, name: str, value: Any) -> None:
        if name == "status":
            if value in COMPLETED and paper.status not in COMPLETED:
                paper.completed_at = self.clock()
            elif value not in COMPLETED:
                paper.completed_at = 0.0
        setattr(paper, name, value)

    def update_paper(self, user_id: str, paper_id: str, **changes: Any) -> Dict[str, Any]:
        """Only what is given changes; an empty text clears a field."""
        given = _cleaned(changes, _PAPER_FIELDS)
        with self.store.transaction():
            desk = self._desk(user_id)
            self._known(desk, paper_id)
            paper = desk.papers[paper_id]
            for name, value in given.items():
                self._set(paper, name, value)
            if paper.status in COMPLETED or paper.status is Status.SKIPPED:
                paper.queue_position = 0                    # done with it
            elif paper.status is Status.QUEUED and not paper.queue_position:
                paper.queue_position = self._last_position(desk) + 1
            self._check_unique(desk.papers.values(), paper)
            self.store.save_paper(user_id, paper)
            return self._paper_view(self._desk(user_id), paper_id)

    def add_reading_time(self, user_id: str, paper_id: str, seconds: float) -> Dict[str, Any]:
        """The reader has just read for so long. Reading a paper that waits, or was put aside, starts it."""
        with self.store.transaction():
            desk = self._desk(user_id)
            self._known(desk, paper_id)
            paper = desk.papers[paper_id]
            self.store.add_session(user_id, ReadingSession(paper_id, self.clock() - seconds, seconds, paper.depth))
            if paper.status in (Status.NOT_STARTED, Status.QUEUED, Status.PAUSED):
                self._set(paper, "status", Status.IN_PROGRESS)
                self.store.save_paper(user_id, paper)
            return self._paper_view(self._desk(user_id), paper_id)

    def delete_paper(self, user_id: str, paper_id: str) -> None:
        with self.store.transaction():
            self._known(self._desk(user_id), paper_id)
            self.store.delete_paper(user_id, paper_id)

    def forget_document(self, doc_id: str) -> None:
        self.store.unlink_document(doc_id)

    # ------------------------------------------------------------------ dependencies
    def set_dependency(self, user_id: str, paper_id: str, prerequisite_id: str, **changes: Any) -> Dict[str, Any]:
        """Say that ``paper_id`` builds on ``prerequisite_id``, or change what was said. A cycle is refused."""
        with self.store.transaction():
            desk = self._desk(user_id)
            self._known(desk, paper_id, prerequisite_id)
            if paper_id == prerequisite_id:
                raise ResearchError("dependency_cycle", "A paper cannot be its own prerequisite.")
            dependency = next((d for d in desk.dependencies if (d.paper_id, d.prerequisite_id) == (paper_id, prerequisite_id)),
                              Dependency(paper_id, prerequisite_id))
            for name, kind in (("strength", Strength), ("state", State), ("waived", bool), ("reason", str)):
                if changes.get(name) is not None:
                    setattr(dependency, name, kind(changes[name]))
            if dependency.state is State.ACCEPTED:
                loop = graph.path_between(desk.needs, prerequisite_id, paper_id)
                if loop:
                    names = " → ".join(f"“{desk.papers[i].title}”" for i in loop)
                    raise ResearchError("dependency_cycle", f"This would go round in a circle: {names} already build on each other in that order.")
            self.store.put_dependency(user_id, dependency)
            return _plain(dependency)

    def remove_dependency(self, user_id: str, paper_id: str, prerequisite_id: str) -> None:
        if not self.store.delete_dependency(user_id, paper_id, prerequisite_id):
            raise ResearchError("dependency_not_found", "There is no such dependency.")

    def graph(self, user_id: str, collection_id: Optional[str] = None) -> Dict[str, Any]:
        """Papers in reading order with their dependencies, and what they changed about each other. For a collection: its papers and
        everything they build on."""
        desk = self._desk(user_id)
        ids = set(desk.papers)
        if collection_id:
            self._collection_of(desk, collection_id)
            ids = set(desk.members.get(collection_id, []))
            for i in list(ids):
                ids |= graph.ancestors(desk.needs, i)
        order = graph.reading_order(sorted(ids), desk.needs, desk.order_key)
        return {"papers": [self._paper_view(desk, i) for i in order],
                "dependencies": [_plain(d) for d in desk.dependencies
                                 if d.state is not State.REJECTED and d.paper_id in ids and d.prerequisite_id in ids],
                "relations": [_plain(r) for r in self.store.relations(user_id) if r.paper_id in ids and r.earlier_id in ids]}

    # ------------------------------------------------------------------ the queue
    @staticmethod
    def _last_position(desk: _Desk) -> int:
        return max((p.queue_position for p in desk.papers.values()), default=0)

    @staticmethod
    def _queued(desk: _Desk) -> List[str]:
        return [p.id for p in sorted(desk.papers.values(), key=lambda p: p.queue_position) if p.queue_position]

    def queue(self, user_id: str) -> List[Dict[str, Any]]:
        """In the reader's own order. ``recommended_rank`` is where the paper would come by dependencies, priority and deadline;
        ``read_first`` names prerequisites that stand further down in the queue."""
        desk = self._desk(user_id)
        ids = self._queued(desk)
        rank = {i: n for n, i in enumerate(graph.reading_order(ids, desk.needs, desk.order_key), 1)}
        too_early = self._too_early(desk, ids)
        return [{"paper": self._paper_view(desk, i), "recommended_rank": rank[i], "read_first": too_early.get(i, [])} for i in ids]

    @staticmethod
    def _too_early(desk: _Desk, ids: Sequence[str]) -> Dict[str, List[str]]:
        """The papers of a list that stand before something they build on, with what that is. Finished papers cause no warning."""
        out: Dict[str, List[str]] = {}
        for n, i in enumerate(ids):
            if desk.status[i] not in COMPLETED:
                needs = graph.ancestors(desk.needs, i)
                later = [a for a in ids[n + 1:] if a in needs and desk.status[a] not in COMPLETED]
                if later:
                    out[i] = later
        return out

    def enqueue(self, user_id: str, paper_ids: Sequence[str]) -> List[Dict[str, Any]]:
        """Added at the end, in reading order. Papers already there keep their place."""
        with self.store.transaction():
            desk = self._desk(user_id)
            self._known(desk, *paper_ids)
            position = self._last_position(desk)
            for i in graph.reading_order(paper_ids, desk.needs, desk.order_key):
                paper = desk.papers[i]
                if paper.queue_position:
                    continue
                position += 1
                paper.queue_position = position
                if paper.status is Status.NOT_STARTED:
                    paper.status = Status.QUEUED
                self.store.save_paper(user_id, paper)
            return self.queue(user_id)

    def dequeue(self, user_id: str, paper_id: str) -> List[Dict[str, Any]]:
        with self.store.transaction():
            desk = self._desk(user_id)
            self._known(desk, paper_id)
            paper = desk.papers[paper_id]
            paper.queue_position = 0
            if paper.status is Status.QUEUED:
                paper.status = Status.NOT_STARTED
            self.store.save_paper(user_id, paper)
            return self.queue(user_id)

    def reorder(self, user_id: str, paper_ids: Sequence[str]) -> List[Dict[str, Any]]:
        """The reader's order. It never changes a dependency. Queued papers that are not named follow in their old order."""
        with self.store.transaction():
            desk = self._desk(user_id)
            queued = self._queued(desk)
            if set(paper_ids) - set(queued):
                raise ResearchError("invalid_params", "Only papers that are in the queue can be ordered.")
            named = list(dict.fromkeys(paper_ids))
            for position, i in enumerate([*named, *(q for q in queued if q not in set(named))], 1):
                desk.papers[i].queue_position = position
                self.store.save_paper(user_id, desk.papers[i])
            return self.queue(user_id)

    # ------------------------------------------------------------------ collections and progress
    def _progress(self, desk: _Desk, papers: Sequence[Paper], zone: Optional[dt.tzinfo] = None) -> Dict[str, Any]:
        return asdict(summarize(papers, desk.readiness, desk.minutes, desk.sessions, desk.sessions, self.clock(), zone))

    def _collection_view(self, desk: _Desk, c: Collection, zone: Optional[dt.tzinfo] = None) -> Dict[str, Any]:
        ids = desk.members.get(c.id, [])
        return {**asdict(c), "paper_ids": ids, "recommended_order": graph.reading_order(ids, desk.needs, desk.order_key),
                "read_first": self._too_early(desk, ids), "progress": self._progress(desk, [desk.papers[i] for i in ids], zone)}

    def collections(self, user_id: str, zone: Optional[dt.tzinfo] = None) -> List[Dict[str, Any]]:
        desk = self._desk(user_id)
        return [self._collection_view(desk, c, zone) for c in desk.collections]

    def add_collection(self, user_id: str, name: str, **details: Any) -> Dict[str, Any]:
        given = _cleaned({"name": name, **details}, _COLLECTION_FIELDS)
        collection = Collection(id=uuid.uuid4().hex, created_at=self.clock(), **given)
        with self.store.transaction():
            self.store.add_collection(user_id, collection)
            return self._collection_view(self._desk(user_id), collection)

    def update_collection(self, user_id: str, collection_id: str, paper_ids: Optional[Sequence[str]] = None, **changes: Any) -> Dict[str, Any]:
        """``paper_ids`` replaces the papers and their learning order."""
        given = _cleaned(changes, _COLLECTION_FIELDS)
        with self.store.transaction():
            desk = self._desk(user_id)
            collection = self._collection_of(desk, collection_id)
            for name, value in given.items():
                setattr(collection, name, value)
            self.store.save_collection(user_id, collection)
            if paper_ids is not None:
                self._known(desk, *paper_ids)
                self.store.set_members(user_id, collection_id, list(dict.fromkeys(paper_ids)))
            return self._collection_view(self._desk(user_id), collection)

    def delete_collection(self, user_id: str, collection_id: str) -> None:
        """The papers stay."""
        with self.store.transaction():
            self._collection_of(self._desk(user_id), collection_id)
            self.store.delete_collection(user_id, collection_id)

    def suggest_groups(self, user_id: str) -> Dict[str, Any]:
        """Where the papers that are in no collection could go: existing collections (``collection_id``) or new ones. Changes nothing."""
        if self._embedder is None:
            raise RuntimeError("ResearchService was built without an embedder.")
        desk = self._desk(user_id)                          # comparing takes a moment: no transaction is held meanwhile
        placed = {i for ids in desk.members.values() for i in ids}
        loose = [i for i in desk.papers if i not in placed]
        if not loose:
            return {"groups": [], "ungrouped": [], "title_only": 0}
        about = {i: (p.title, self._summary_of(p.doc_id) if p.doc_id else "") for i, p in desk.papers.items()}
        texts = {i: "\n".join(filter(None, parts)) for i, parts in about.items()}
        members = {c.id: desk.members.get(c.id) or [c.id] for c in desk.collections}
        texts.update({c.id: f"{c.name}\n{c.objective}".strip() for c in desk.collections if not desk.members.get(c.id)})
        closeness = grouping.Closeness(self._embed(texts), [(d.paper_id, d.prerequisite_id) for d in desk.dependencies if d.state is State.ACCEPTED])

        fitting: Dict[str, List[str]] = {}
        rest = []
        for i in loose:
            best = grouping.best_group(i, members, closeness)
            fitting.setdefault(best, []).append(i) if best else rest.append(i)
        groups = [{"collection_id": c.id, "name": c.name, "paper_ids": self._in_order(desk, fitting[c.id])} for c in desk.collections if c.id in fitting]
        found = grouping.groups(rest, closeness)
        titles = {i: p.title for i, p in desk.papers.items()}
        taken = [c.name for c in desk.collections]
        for ids in (g for g in found if len(g) > 1):
            name = grouping.name_of(ids, titles, closeness, taken)
            taken.append(name)
            groups.append({"collection_id": "", "name": name, "paper_ids": self._in_order(desk, ids)})
        return {"groups": groups, "ungrouped": [g[0] for g in found if len(g) == 1], "title_only": sum(not about[i][1] for i in loose)}

    @staticmethod
    def _in_order(desk: _Desk, ids: Sequence[str]) -> List[str]:
        return graph.reading_order(ids, desk.needs, desk.order_key)

    def forget_vectors(self) -> None:
        """Another embedder is in use: its vectors cannot be compared with these."""
        self._vectors = {}

    def _embed(self, texts: Mapping[str, str]) -> Dict[str, List[float]]:
        known = self._vectors
        new = [t for t in dict.fromkeys(texts.values()) if t not in known]
        now = {**known, **dict(zip(new, self._embedder.embed(new)))}
        self._vectors = {t: now[t] for t in texts.values()}     # only what is still in use is kept
        return {i: now[t] for i, t in texts.items()}

    def progress(self, user_id: str, zone: Optional[dt.tzinfo] = None) -> Dict[str, Any]:
        """Over all papers. One that is in several collections counts once."""
        desk = self._desk(user_id)
        return self._progress(desk, list(desk.papers.values()), zone)
