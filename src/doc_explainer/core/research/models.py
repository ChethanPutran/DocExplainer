"""What the research journey is made of: papers, what they build on, collections and reading sessions."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class Status(str, Enum):
    NOT_STARTED = "not_started"
    QUEUED = "queued"
    IN_PROGRESS = "in_progress"
    PAUSED = "paused"
    SKIMMED = "skimmed"
    READ = "read"
    UNDERSTOOD = "understood"
    REPRODUCED = "reproduced"
    SKIPPED = "skipped"


# Only these unlock the papers that build on this one. Skimming does not: the reader can waive a prerequisite instead.
COMPLETED = frozenset({Status.READ, Status.UNDERSTOOD, Status.REPRODUCED})
ACTIVE = frozenset({Status.IN_PROGRESS, Status.PAUSED})


class Readiness(str, Enum):
    READY = "ready"
    BLOCKED = "blocked"             # advice, never a lock: the paper can still be opened
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"


class Strength(str, Enum):
    REQUIRED = "required"           # the only one that blocks
    RECOMMENDED = "recommended"
    OPTIONAL = "optional"


class State(str, Enum):
    SUGGESTED = "suggested"         # found by the model; changes nothing until the reader accepts it
    ACCEPTED = "accepted"
    REJECTED = "rejected"           # kept, so that it is not suggested again


class Depth(str, Enum):
    QUICK = "quick"
    NORMAL = "normal"
    DEEP = "deep"


class Priority(str, Enum):
    HIGH = "high"
    NORMAL = "normal"
    LOW = "low"


@dataclass
class Paper:
    id: str
    title: str
    authors: str = ""
    year: int = 0                   # 0 = not known
    arxiv_id: str = ""
    doi: str = ""
    url: str = ""
    doc_id: str = ""                # empty until the paper is opened in the app
    pages: int = 0
    words: int = 0
    difficulty: float = 1.0         # 1.0 (plain prose) .. 2.0 (dense mathematics)
    status: Status = Status.NOT_STARTED
    depth: Depth = Depth.NORMAL
    priority: Priority = Priority.NORMAL
    deadline: str = ""              # YYYY-MM-DD, or empty
    queue_position: int = 0         # 0 = not in the queue
    completed_at: float = 0.0
    created_at: float = 0.0


@dataclass
class Dependency:
    paper_id: str
    prerequisite_id: str
    strength: Strength = Strength.REQUIRED
    reason: str = ""
    teaches: str = ""
    evidence: str = ""
    confidence: float = 1.0
    source: str = "user"            # user | ai
    state: State = State.ACCEPTED
    waived: bool = False            # the reader decided to go on without it


@dataclass
class Collection:
    id: str
    name: str
    description: str = ""
    objective: str = ""
    target_date: str = ""           # YYYY-MM-DD, or empty
    created_at: float = 0.0


@dataclass
class ReadingSession:
    paper_id: str
    started_at: float
    seconds: float
    depth: Depth = Depth.NORMAL


@dataclass
class Area:
    """A part of the field, as the reader divides it."""
    id: str
    name: str
    question: str = ""
    search: str = ""                # words for the arXiv search (D22); empty = its growth is not followed


@dataclass
class Relation:
    """What a paper changed about an earlier one. Not a prerequisite: it blocks nothing and orders nothing."""
    paper_id: str
    earlier_id: str
    relation: str                   # one of ``placing.RELATIONS``
    change: str = ""
    quote: str = ""
    page: int = 0
    source: str = "user"            # user | ai


class ResearchError(ValueError):
    """Something the reader should be told, with a stable ``code``."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
