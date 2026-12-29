"""Decides which concepts of two documents are the same idea, for the learner model (a ``SameConcept``; docs/design/d12, section 3).

Joining two different ideas is worse than missing a pair: the reader would not be told about something they do not know. So only equal names
count, never similar ones, and two definitions have to agree."""
from __future__ import annotations

import math
import threading
from collections import OrderedDict
from typing import Dict, List, Sequence, Tuple

from ..core.common.knowledge import Concept
from ..core.common.ports import Embedder
from ..core.knowledge import SqliteKnowledgeStore, normalize_name
from ..core.learner import SqliteLearnerStore

SAME_DEFINITION = 0.40      # similarity of two definitions from which they agree. Measured: scripts/measure_same_concepts.py
TRUST_DEFINED, TRUST_ALIAS, TRUST_NAME_ONLY = 0.8, 0.6, 0.5
SHORT = 4                   # letters: "RL" or "SE" stand for many things, so their definitions have to agree
KEPT_VECTORS = 2000


def across(name: str) -> str:
    """The name as it is compared between documents: also "self-attention" and "self attention" are one."""
    return normalize_name(name.replace("-", " "))


class _Names:
    """The concepts of one document, by name and by alias."""

    def __init__(self, concepts: Sequence[Concept]):
        self.concepts = {c.id: c for c in concepts}
        self.named: Dict[str, Concept] = {}
        self.aliases: Dict[str, Concept] = {}
        for c in concepts:
            self.named.setdefault(across(c.name), c)
            for a in c.aliases:
                self.aliases.setdefault(across(a), c)


class SameConcepts:
    def __init__(self, knowledge: SqliteKnowledgeStore, learners: SqliteLearnerStore, embedder: Embedder):
        self.knowledge, self.learners, self.embedder = knowledge, learners, embedder
        self._names: Dict[str, Tuple[int, _Names]] = {}
        self._vectors: "OrderedDict[str, List[float]]" = OrderedDict()
        self._lock = threading.RLock()

    def forget_vectors(self) -> None:
        """Another embedder is in use: its vectors cannot be compared with these."""
        with self._lock:
            self._vectors.clear()

    def elsewhere(self, user_id: str, doc_id: str, concept_id: str) -> List[Tuple[str, str, float]]:
        """Only documents in which this reader showed something: concepts of somebody else's documents never show through."""
        mine = self._of(doc_id).concepts.get(concept_id)
        if mine is None:
            return []
        out, refused = [], None
        for other in self.learners.documents(user_id):
            if other == doc_id:
                continue
            theirs, trust = self._match(mine, self._of(other))
            if theirs is None or not trust:
                continue
            if refused is None:
                refused = self.learners.not_same(user_id)
            if self._pair(doc_id, mine, other, theirs) not in refused:
                out.append((other, theirs.id, trust))
        return out

    def refuse(self, user_id: str, doc_id: str, concept_id: str, other_doc_id: str) -> bool:
        """The reader says that the concept in the other document is another one. False if there was nothing to refuse."""
        mine = self._of(doc_id).concepts.get(concept_id)
        theirs = self._match(mine, self._of(other_doc_id))[0] if mine else None
        if theirs is None:
            return False
        self.learners.add_not_same(user_id, self._pair(doc_id, mine, other_doc_id, theirs))
        return True

    # ------------------------------------------------------------------ comparing
    def _match(self, mine: Concept, names: _Names) -> Tuple[Concept | None, float]:
        name = across(mine.name)
        theirs = names.named.get(name)
        if theirs is not None:
            if mine.definition and theirs.definition:
                return (theirs, TRUST_DEFINED) if self._agree(mine.definition, theirs.definition) else (None, 0.0)
            return (theirs, TRUST_NAME_ONLY) if len(name) > SHORT else (None, 0.0)
        theirs = names.aliases.get(name) or next((c for a in mine.aliases if (c := names.named.get(across(a)))), None)
        if theirs is not None and mine.definition and theirs.definition and self._agree(mine.definition, theirs.definition):
            return theirs, TRUST_ALIAS
        return None, 0.0

    def _agree(self, a: str, b: str) -> bool:
        with self._lock:
            missing = [t for t in dict.fromkeys((a, b)) if t not in self._vectors]
            if missing:
                self._vectors.update(zip(missing, self.embedder.embed(missing)))
            x, y = self._vectors[a], self._vectors[b]
            while len(self._vectors) > KEPT_VECTORS:
                self._vectors.popitem(last=False)
        size = math.sqrt(sum(i * i for i in x) * sum(j * j for j in y))
        return bool(size) and sum(i * j for i, j in zip(x, y)) / size >= SAME_DEFINITION

    def _of(self, doc_id: str) -> _Names:
        revision = self.knowledge.revision(doc_id)
        with self._lock:
            kept = self._names.get(doc_id)
            if kept is None or kept[0] != revision:
                self._names[doc_id] = kept = (revision, _Names(self.knowledge.concepts(doc_id)))
            return kept[1]

    @staticmethod
    def _pair(doc_a: str, a: Concept, doc_b: str, b: Concept) -> Tuple[str, str, str, str]:
        """By name, not by id: a graph that is built again numbers its concepts anew."""
        first, second = sorted(((doc_a, across(a.name)), (doc_b, across(b.name))))
        return (*first, *second)
