"""The glue: each core package declares what it needs as a Protocol; these classes provide it from the real
implementations. This is the only module that knows two core packages at once."""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

from ..core.common.knowledge import Concept, RelationType
from ..core.common.learner import Belief, BeliefChange, Evidence, EvidenceKind, LearnerProfile
from ..core.common.structure import DocumentStructure, NodeKind
from ..core.indexing import JsonContentStore
from ..core.knowledge import KnowledgeView, SqliteKnowledgeStore, normalize_name
from ..core.lab import Passage
from ..core.learner import Candidate, LearnerTracker, classify_question, plan_diagnostic
from ..core.research import PlacementService, ResearchService
from ..core.research.models import COMPLETED, Status
from ..core.tutor import SectionConcepts

_WORD = re.compile(r"[\w\-]+")


def _stem(word: str) -> str:
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us", "is")):
        return word[:-1]
    return word


def _tokens(text: str) -> List[str]:
    return [_stem(w) for w in _WORD.findall(text.lower())]


class StoreGraph:
    """How concepts depend on each other, for the learner model (reads the knowledge store)."""

    def __init__(self, store: SqliteKnowledgeStore):
        self.store = store

    def prerequisites_of(self, doc_id: str, concept_id: str) -> List[Tuple[str, float]]:
        return [(r.src, float(r.strength)) for r in self.store.relations(doc_id, type=RelationType.PREREQUISITE_OF) if r.dst == concept_id]

    def dependents_of(self, doc_id: str, concept_id: str) -> List[Tuple[str, float]]:
        return [(r.dst, float(r.strength)) for r in self.store.relations(doc_id, type=RelationType.PREREQUISITE_OF) if r.src == concept_id]


class LearnerFollowsNames:
    """Keeps what readers showed to know with the right concept while a graph is built again (a ``ConceptWatcher``).

    The new graph counts from ``c1`` again, over many sections and perhaps several runs. Meanwhile the records of a dropped concept stand under
    its name, which no new number can meet; they move on when the name is found again."""
    PARKED = "name:"

    def __init__(self, *stores):
        self.stores = stores                        # each has concept_ids, rename_concepts and drop_concepts

    def dropped(self, doc_id: str, concepts: Sequence[Concept]) -> None:
        self._rename(doc_id, {c.id: self.PARKED + normalize_name(c.name) for c in concepts})

    def found(self, doc_id: str, concepts: Sequence[Concept]) -> None:
        ids: Dict[str, str] = {}
        for c in concepts:
            for name in (c.name, *c.aliases):
                ids.setdefault(self.PARKED + normalize_name(name), c.id)
        self._rename(doc_id, ids)

    def finished(self, doc_id: str) -> None:
        for store in self.stores:
            store.drop_concepts(doc_id, [i for i in store.concept_ids(doc_id) if i.startswith(self.PARKED)])

    def _rename(self, doc_id: str, ids: Dict[str, str]) -> None:
        for store in self.stores:
            kept = store.concept_ids(doc_id) if ids else ()
            mine = {old: new for old, new in ids.items() if old in kept}
            if mine:
                store.rename_concepts(doc_id, mine)


class KnowledgeAdapter:
    """The tutor's view of the knowledge graph."""

    def __init__(self, view: KnowledgeView):
        self.view = view
        self._phrases: Dict[str, Tuple[tuple, List[Tuple[Concept, List[List[str]]]]]] = {}

    def section_concepts(self, doc_id: str, structure: DocumentStructure, section_id: str) -> SectionConcepts:
        k = self.view.section_knowledge(doc_id, structure, section_id)
        return SectionConcepts(introduces=k.introduces, uses_earlier=k.uses_earlier)

    def concepts_in_text(self, doc_id: str, text: str, upto: int) -> List[Concept]:
        """Concepts (already met by ``upto``) whose name or alias appears in ``text`` as whole words."""
        toks = _tokens(text)
        found = []
        for concept, phrases in self._phrase_table(doc_id):
            if concept.introduced_ordinal > upto:
                continue
            for ph in phrases:
                n = len(ph)
                if n and any(toks[i:i + n] == ph for i in range(len(toks) - n + 1)):
                    found.append(concept)
                    break
        return sorted(found, key=lambda c: (-c.importance, c.introduced_ordinal))

    def _phrase_table(self, doc_id: str):
        concepts = self.view.store.concepts(doc_id)
        key = (len(concepts), sum(c.mention_count for c in concepts), sum(len(c.aliases) for c in concepts))
        cached = self._phrases.get(doc_id)
        if cached is None or cached[0] != key:
            table = [(c, [t for t in (_tokens(n) for n in (c.name, *c.aliases)) if t]) for c in concepts]
            self._phrases[doc_id] = cached = (key, table)
        return cached[1]

    def concept(self, doc_id: str, concept_id: str) -> Optional[Concept]:
        return self.view.store.concept(doc_id, concept_id)

    def concepts_upto(self, doc_id: str, ordinal: int) -> List[Concept]:
        return self.view.store.concepts(doc_id, ordinal)

    def prerequisites(self, doc_id: str, concept_id: str, depth: int, upto: int) -> List[Tuple[Concept, int]]:
        return [(p.concept, p.distance) for p in self.view.prerequisites(doc_id, concept_id, depth, upto)]

    def glossary(self, doc_id: str, ordinal: int, concept_ids: Sequence[str]) -> Dict[str, str]:
        return self.view.glossary(doc_id, ordinal, list(concept_ids))

    def diagnostic_candidates(self, doc_id: str, limit: int = 40) -> List[Concept]:
        """Background the text assumes, plus what it leans on most: the things worth asking about."""
        assumed = self.view.assumed(doc_id)
        central = sorted(self.view.store.concepts(doc_id), key=lambda c: (-c.importance, c.introduced_ordinal))
        seen, out = set(), []
        for c in [*assumed, *central]:
            if c.id not in seen:
                seen.add(c.id)
                out.append(c)
        return out[:limit]


class LearnerAdapter:
    """The tutor's view of the learner model: intents in, evidence out."""

    def __init__(self, tracker: LearnerTracker):
        self.tracker = tracker

    def beliefs(self, user_id: str, doc_id: str, concept_ids: Sequence[str]) -> Dict[str, Belief]:
        return self.tracker.beliefs(user_id, doc_id, list(concept_ids))

    def profile(self, user_id: str, doc_id: str) -> LearnerProfile:
        return self.tracker.profile(user_id, doc_id)

    def start(self, user_id, doc_id, level, known_concept_ids, onboarding) -> LearnerProfile:
        return self.tracker.start(user_id, doc_id, level, list(known_concept_ids), onboarding)

    def question_asked(self, user_id: str, doc_id: str, text: str, concept_ids: Sequence[str]) -> None:
        kind = classify_question(text)
        if kind and concept_ids:
            self.tracker.record(user_id, doc_id, Evidence(EvidenceKind.QUESTION_ASKED, list(concept_ids), question_type=kind))

    def explanation_feedback(self, user_id, doc_id, concept_ids, verdict) -> None:
        self.tracker.record(user_id, doc_id, Evidence(EvidenceKind.EXPLANATION_FEEDBACK, list(concept_ids), verdict=verdict))

    def read_section(self, user_id, doc_id, concept_ids) -> None:
        if concept_ids:
            self.tracker.record(user_id, doc_id, Evidence(EvidenceKind.READ_SECTION, list(concept_ids)))

    def quiz_answer(self, user_id, doc_id, concept_id, correct, difficulty) -> List[BeliefChange]:
        return self.tracker.record(user_id, doc_id, Evidence(EvidenceKind.QUIZ_ANSWER, [concept_id], correct=correct, difficulty=difficulty))

    def review_answer(self, user_id, doc_id, concept_id, correct, difficulty) -> List[BeliefChange]:
        """The daily review asks once about a concept that is in several documents, so its answer counts in each that has evidence of its own."""
        def record(doc, concept, **note):
            return self.tracker.record(user_id, doc, Evidence(EvidenceKind.QUIZ_ANSWER, [concept], correct=correct, difficulty=difficulty, payload=note))
        others = self.tracker.same.elsewhere(user_id, doc_id, concept_id) if self.tracker.same is not None else []
        for doc, concept, _ in others:
            if self.tracker.store.get_beliefs(user_id, doc, [concept]).get(concept, Belief(0)).evidence:
                record(doc, concept, linked=doc_id)
        return record(doc_id, concept_id, review=True)

    def plan_diagnostic(self, user_id, doc_id, candidates, k, asked) -> List[str]:
        beliefs = self.tracker.store.get_beliefs(user_id, doc_id)
        return plan_diagnostic(doc_id, [Candidate(cid, imp) for cid, imp in candidates], beliefs, self.tracker.graph, k, asked)

    def recalibrate(self, user_id: str, doc_id: str) -> LearnerProfile:
        return self.tracker.recalibrate(user_id, doc_id)

    def position(self, user_id: str, doc_id: str) -> Optional[int]:
        return self.tracker.position(user_id, doc_id)

    def advance_position(self, user_id: str, doc_id: str, ordinal: int) -> int:
        return self.tracker.advance_position(user_id, doc_id, ordinal)


class StructureLoader:
    """The tutor's view of the stored documents (with a small cache: structures are read on every request)."""

    def __init__(self, content: JsonContentStore, capacity: int = 8):
        self.content, self.capacity = content, capacity
        self._cache: Dict[str, DocumentStructure] = {}

    def load(self, doc_id: str) -> DocumentStructure:
        if doc_id not in self._cache:
            if len(self._cache) >= self.capacity:
                self._cache.pop(next(iter(self._cache)))
            self._cache[doc_id] = self.content.load(doc_id)
        return self._cache[doc_id]

    def forget(self, doc_id: str) -> None:
        self._cache.pop(doc_id, None)


class DocumentSummary:
    """What a document says it is about, for the research journey: its abstract, else its first long paragraph. Documents are large and
    this is short, so it is kept."""
    CHARS, LONG = 1200, 200
    _ABSTRACT = re.compile(r"^\W*abstract\b\W*", re.I)

    def __init__(self, content: JsonContentStore):
        self.content = content
        self._cache: Dict[str, str] = {}

    def __call__(self, doc_id: str) -> str:
        if doc_id not in self._cache:
            if not self.content.exists(doc_id):         # not processed yet: ask again next time
                return ""
            self._cache[doc_id] = self.whole(doc_id)[:self.CHARS]
        return self._cache[doc_id]

    def whole(self, doc_id: str) -> str:
        """The same, not cut off."""
        return self._find(self.content.load(doc_id)) if self.content.exists(doc_id) else ""

    def _find(self, structure: DocumentStructure) -> str:
        after_heading, first_long = False, ""
        for node in structure.nodes:
            text = node.text or node.title
            if node.page_start <= 2 and self._ABSTRACT.match(text):         # further on it is a word like any other
                rest = self._ABSTRACT.sub("", text).strip()
                if len(rest) >= self.LONG:
                    return rest
                after_heading = True
            elif node.kind is NodeKind.PARAGRAPH and len(text) >= self.LONG:
                if after_heading:
                    return text
                first_long = first_long or text
            if first_long and node.page_start > 2:
                break
        return first_long

    def forget(self, doc_id: str) -> None:
        self._cache.pop(doc_id, None)


class PaperTextAdapter:
    """The paper as the lab reads it: paragraphs, tables, equations and captions with their page and section heading, up to the reference
    list (what follows it is not the model)."""
    _REFERENCES = re.compile(r"^\W*(?:\d+\W+)?(?:references|bibliography)\W*$", re.I)
    _KINDS = (NodeKind.PARAGRAPH, NodeKind.TABLE, NodeKind.EQUATION, NodeKind.FIGURE)
    _CONCLUSION = re.compile(r"^\W*(?:(?:\d+|[IVX]+)(?:\.\d+)*\W+)?(?:(?:discussions?|summary|limitations)\W+(?:and\W+)?)?(?:conclusions?|concluding remarks)\b", re.I)
    _DISCUSSION = re.compile(r"^\W*(?:(?:\d+|[IVX]+)(?:\.\d+)*\W+)?discussion\W*$", re.I)       # some papers end with this instead
    CONCLUSION_CHARS = 3000

    def __init__(self, structures: "StructureLoader"):
        self.structures = structures

    def _list_at(self, nodes) -> int:
        """Where the reference list begins; the end if there is none. A parser that does not see its heading as one makes it a paragraph of one
        word; the last of these counts, because a table of contents has the word too."""
        heading = next((i for i, n in enumerate(nodes) if n.kind is NodeKind.SECTION and self._REFERENCES.match(n.title or "")), None)
        if heading is not None:
            return heading
        return max((i for i, n in enumerate(nodes) if n.kind is NodeKind.PARAGRAPH and self._REFERENCES.match(n.text or "")), default=len(nodes))

    def references(self, doc_id: str) -> str:
        """The list itself, up to the next heading (an appendix)."""
        nodes = self.structures.load(doc_id).nodes
        entries: List[str] = []
        for node in nodes[self._list_at(nodes) + 1:]:
            if node.kind is NodeKind.SECTION:
                break
            if node.kind in self._KINDS and (node.text or "").strip():
                entries.append(node.text.strip())
        return "\n".join(entries)

    def conclusion(self, doc_id: str) -> Tuple[str, int]:
        """Its text and page; empty when no heading says so. The last such heading counts, because an introduction can have a "Summary"."""
        nodes = self.structures.load(doc_id).nodes
        nodes = nodes[:self._list_at(nodes)]
        at = next((i for wanted in (self._CONCLUSION, self._DISCUSSION) for i in range(len(nodes) - 1, -1, -1)
                   if nodes[i].kind is NodeKind.SECTION and wanted.match(nodes[i].title or "")), None)
        if at is None:
            return "", 0
        parts: List[str] = []
        for node in nodes[at + 1:]:
            if node.kind is NodeKind.SECTION and node.depth <= nodes[at].depth:
                break
            if node.kind is NodeKind.PARAGRAPH and (node.text or "").strip():
                parts.append(node.text.strip())
        text = "\n\n".join(parts)
        if len(text) > self.CONCLUSION_CHARS:
            text = text[:self.CONCLUSION_CHARS].rsplit(" ", 1)[0] + "..."
        return text, nodes[at].page_start if text else 0

    def passages(self, doc_id: str) -> List[Passage]:
        out: List[Passage] = []
        heading = ""
        nodes = self.structures.load(doc_id).nodes
        for node in nodes[:self._list_at(nodes)]:
            if node.kind is NodeKind.SECTION:
                heading = node.title or heading
            elif node.kind in self._KINDS and (node.text or "").strip():
                out.append(Passage(page=node.page_start or 1, heading=heading, text=node.text.strip()))
        return out


class NewsReader:
    """What an issue of the news needs to know of the reader (``core.news.service.Reader``)."""

    def __init__(self, research: ResearchService, placements: PlacementService, summary_of: DocumentSummary):
        self._research, self._placements, self._summary_of = research, placements, summary_of

    def papers(self, user_id: str) -> List[Dict[str, Any]]:
        return [{"id": p.id, "title": p.title, "abstract": self._summary_of(p.doc_id) if p.doc_id else "", "arxiv_id": p.arxiv_id, "dropped": p.status is Status.SKIPPED}
                for p in self._research.store.papers(user_id)]

    def areas(self, user_id: str) -> List[Dict[str, str]]:
        return [{"id": a.id, "name": a.name, "search": a.search} for a in self._placements.areas(user_id)]

    def next_paper(self, user_id: str) -> Optional[Dict[str, str]]:
        queue = [q["paper"] for q in self._research.queue(user_id)]
        first = next((p for p in queue if not p["blocked_by"]), None)
        return {"id": first["id"], "title": first["title"]} if first else None

    def week(self, user_id: str, start: float, end: float) -> Dict[str, Any]:
        store = self._research.store
        return {"minutes": round(sum(s.seconds for s in store.sessions(user_id) if start <= s.started_at < end) / 60),
                "finished": [p.title for p in store.papers(user_id) if p.status in COMPLETED and start <= p.completed_at < end],
                "placed": sum(start <= parts["final"]["at"] < end for parts in store.placements(user_id).values() if "final" in parts)}
