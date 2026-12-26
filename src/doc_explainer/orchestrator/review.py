"""What a reader should review, over all their documents (docs/design/d13-daily-review.md).

Only reads: the schedule comes from the answers in ``learner.db``. The review of one document and the daily one both use ``of_document``,
so they cannot disagree."""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import tzinfo
from typing import Dict, List, Optional, Sequence, Set, Tuple

from ..core.common.knowledge import Concept
from ..core.common.learner import EvidenceKind
from ..core.knowledge import SqliteKnowledgeStore
from ..core.learner import LearnerTracker
from ..core.learner.schedule import Review, day_of, review


@dataclass(frozen=True)
class ReviewItem:
    doc_id: str
    concept: Concept
    p_known: float
    evidence: int
    when: Review
    position: int               # nothing after this place of the document may be used

    @property
    def key(self) -> Tuple[str, str]:
        return self.doc_id, self.concept.id


@dataclass(frozen=True)
class Today:
    due: List[ReviewItem]       # in the order in which they are asked
    count: int                  # how many of them today: the rest waits
    later: List[ReviewItem]     # not due, the most forgotten first
    answered: Set[Tuple[str, str]]          # had a graded answer today

    @property
    def next_due_at(self) -> Optional[float]:
        return min((i.when.due_at for i in self.later), default=None)


class ReviewPlanner:
    def __init__(self, knowledge: SqliteKnowledgeStore, tracker: LearnerTracker, structures, daily_limit: int):
        self.knowledge, self.tracker, self.structures, self.daily_limit = knowledge, tracker, structures, daily_limit

    def of_document(self, user_id: str, doc_id: str, now: float, zone: Optional[tzinfo] = None) -> List[ReviewItem]:
        """Every concept that the reader met and showed something about, the most forgotten first."""
        answers: Dict[str, List[Tuple[float, bool]]] = defaultdict(list)
        met: Dict[str, float] = {}
        for e in self.tracker.store.shown(user_id, doc_id):
            answers[e.concept_id] += [(e.at, e.correct)] if e.kind == EvidenceKind.QUIZ_ANSWER.value and e.correct is not None else []
            met.setdefault(e.concept_id, e.at)
        position = self.tracker.position(user_id, doc_id)
        concepts = {c.id: c for c in self.knowledge.concepts(doc_id, position) if c.id in met}
        beliefs = self.tracker.beliefs(user_id, doc_id, list(concepts))
        items = [ReviewItem(doc_id, c, beliefs[c.id].p_known, beliefs[c.id].evidence, review(answers[c.id], met[c.id], now, zone),
                            self._end_of_section(doc_id, c) if position is None else position) for c in concepts.values()]
        return sorted(items, key=_most_forgotten)

    def today(self, user_id: str, doc_ids: Sequence[str], now: float, zone: Optional[tzinfo] = None,
              asked: Sequence[Tuple[str, str]] = ()) -> Today:
        """Over all these documents. ``asked``: questions the reader still has, which are left out and count for the limit."""
        items = [i for d in doc_ids for i in self.of_document(user_id, d, now, zone)]
        due, later = [], []
        for i in items:
            (due if i.when.due else later).append(i)
        done = self.tracker.store.reviewed(user_id)
        today = day_of(now, zone)
        used = sum(day_of(at, zone) == today for at in done)
        due = sorted(self._once(user_id, due), key=lambda i: (-i.when.days / i.when.interval, *i.key))
        open_ = [i for i in due if i.key not in asked]
        count = max(0, min(len(open_), self.daily_limit - used - (len(due) - len(open_))))
        first = _mixed(open_[:count], asked[-1][0] if asked else "")
        return Today(first + open_[count:], count, sorted(later, key=_most_forgotten),
                     {i.key for i in items if i.when.graded and i.when.days == 0})

    def _once(self, user_id: str, items: List[ReviewItem]) -> List[ReviewItem]:
        """The same concept in several documents is asked once, from the one with the most evidence."""
        if self.tracker.same is None:
            return items
        kept: Dict[Tuple[str, str], ReviewItem] = {}
        for i in sorted(items, key=lambda i: (-i.evidence, *i.key)):
            if not any((d, c) in kept for d, c, _ in self.tracker.same.elsewhere(user_id, i.doc_id, i.concept.id)):
                kept[i.key] = i
        return list(kept.values())

    def _end_of_section(self, doc_id: str, concept: Concept) -> int:
        """Where a reader who never marked a section as read is taken to be: at the end of the section that introduces the concept."""
        structure = self.structures.load(doc_id)
        node = next((n for n in structure.nodes if n.ordinal == concept.introduced_ordinal), None)
        section = structure.section_of(node.id) if node else None
        return structure.own_end(section.id) if section else concept.introduced_ordinal


def _most_forgotten(i: ReviewItem) -> tuple:
    return round(i.when.retention, 6), i.p_known, *i.key


def _mixed(items: List[ReviewItem], before: str = "") -> List[ReviewItem]:
    """In this order, but no two of one document after each other as long as that can be avoided."""
    rest, out, last = list(items), [], before
    left = Counter(i.doc_id for i in rest)
    while rest:
        others = [i for i in rest if i.doc_id != last] or rest
        crowded = next((i for i in others if 2 * left[i.doc_id] > len(rest)), None)     # must go now, or its last ones end up together
        chosen = crowded or others[0]
        rest.remove(chosen)
        left[chosen.doc_id] -= 1
        out.append(chosen)
        last = chosen.doc_id
    return out
