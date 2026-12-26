"""What a reader showed to know in one document counts in the next one, as a better starting point (docs/design/d12-carried-knowledge.md).

Only the start changes, for concepts without evidence of their own, and nothing is stored: beliefs stay where the evidence is."""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Protocol, Sequence, Tuple

from ..common.learner import Belief


class SameConcept(Protocol):
    """Which concepts of the reader's other documents are the same idea (supplied by the orchestrator)."""

    def elsewhere(self, user_id: str, doc_id: str, concept_id: str) -> List[Tuple[str, str, float]]:
        """[(document, concept there, how sure we are that it is the same, 0 to 1)]"""


@dataclass(frozen=True)
class Source:
    doc_id: str
    belief: Belief                  # as it stands there, faded to today
    trust: float


def choose(sources: Sequence[Source]) -> Optional[Source]:
    """The one with the most evidence. They are never added up: one may have started from another, and the same quiz answer would count twice."""
    known = [s for s in sources if s.belief.evidence > 0 and s.trust > 0]
    return max(known, key=lambda s: (s.belief.evidence, s.trust, s.belief.updated_at), default=None)


def start(prior: float, source: Source) -> Belief:
    """Between what we would assume anyway and what they showed elsewhere. ``evidence`` stays 0: there is none in this document."""
    return Belief(prior + source.trust * (source.belief.p_known - prior), 0, 0.0, source.doc_id)
