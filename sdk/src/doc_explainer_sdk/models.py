"""Typed results. These mirror the server's wire format; the SDK owns its copy so it never has to
import the backend. Unknown fields from a newer server are ignored."""
from __future__ import annotations
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

from pydantic import BaseModel, ConfigDict, Field


class _Model(BaseModel):
    model_config = ConfigDict(extra="ignore")


class ExplanationLevel(str, Enum):
    BEGINNER = "beginner"
    INTERMEDIATE = "intermediate"
    ADVANCED = "advanced"
    EXPERT = "expert"


class ExplanationDepth(str, Enum):
    ADAPTIVE = "adaptive"
    FIXED = "fixed"


class ExplanationStyle(_Model):
    """How to explain: pass one to ``explain(style=...)``; results carry the style that was used."""
    level: str
    depth: str
    description: str = ""
    examples: Optional[List[Any]] = None


class ResourceSuggestion(_Model):
    concept: str
    resource_type: str
    difficulty: str


class ExplanationMetadata(_Model):
    estimated_complexity: float = 0.0
    user_knowledge_matched: bool = False
    gap_bridging: bool = False
    processing_time_ms: float = 0.0


class Resource(_Model):
    title: str
    url: str
    type: str
    description: str = ""
    difficulty: Any = None
    source: str = ""            # "This document", "YouTube", "Wikipedia", ...


class Explanation(_Model):
    explanation: str
    style: Optional[ExplanationStyle] = None
    context_used: dict = Field(default_factory=dict)
    known_concepts_used: List[str] = Field(default_factory=list)
    unknown_concepts_explained: List[str] = Field(default_factory=list)
    follow_up_questions: List[str] = Field(default_factory=list)
    suggested_resources: List[ResourceSuggestion] = Field(default_factory=list)
    metadata: Optional[ExplanationMetadata] = None
    resources: List[Resource] = Field(default_factory=list)


class ExplanationResult(_Model):
    text: str
    explanation: Explanation
    processing_time_ms: float = 0.0


class Document(_Model):
    doc_id: str
    title: str
    filename: str
    size_bytes: int
    uploaded_at: str
    knowledge: str = "none"     # ready | partial | failed | none: was the knowledge graph built?
    sections: int = 0
    concepts: int = 0
    pages: int = 0
    indexed_pages: int = 0      # less than pages: only the start of the document is processed so far


class LlmProvider(_Model):
    name: str
    default_model: str = ""
    default_vision_model: str = ""
    key_env: str = ""           # the server's environment variable holding the key ("" = none needed)
    key_set: bool = False
    key_source: str = ""        # environment | app (the keys file the app writes) | dotenv | "" = not set


class EmbeddingsInfo(_Model):
    """Where documents are embedded for searching."""
    where: str                                              # local | online
    name: str                                               # of the embedder in use
    provider: str = ""                                      # online: the one in use; local: the one a switch would use
    model: Optional[str] = None
    documents: int = 0                                      # with vectors
    stale: int = 0                                          # whose vectors another embedder made (embedded again before searched)
    characters: int = 0                                     # of all their text as it is embedded
    price_per_million_tokens: Optional[float] = None        # of ``model``, from the provider's list
    estimate: Optional[float] = None                        # US dollars to embed every document with ``model``
    redo: Dict[str, Any] = Field(default_factory=dict)      # embedding again after a switch: running, done, total, error


class OcrInfo(_Model):
    """Who reads scanned pages."""
    where: str                                              # local | online
    provider: str = ""
    vision_model: Optional[str] = None
    price_per_page: Optional[float] = None                  # US dollars for one scanned page online, roughly; None = not known
    local_ready: bool = True                                # False = RapidOCR is not here (the program without Python: a pack, D26 X8)


class SpeechInfo(_Model):
    provider: str
    transcription_model: Optional[str] = None
    speech_model: Optional[str] = None
    voice: Optional[str] = None
    price_per_hour: Optional[float] = None                  # US dollars for an hour of recorded sound; None = not offered or not known
    price_per_million_characters: Optional[float] = None


class LlmModel(_Model):
    id: str
    input_price: Optional[float] = None      # US dollars for a million tokens; None = the provider does not say
    output_price: Optional[float] = None
    vision: Optional[bool] = None            # reads pictures; None = the provider does not say
    reasoning_levels: Optional[List[str]] = None   # [] = it does not reason; None = the provider does not say
    context: int = 0                         # tokens; 0 = not known


class LlmInfo(_Model):
    provider: str
    model: str
    vision_model: str = ""
    reasoning_level: Optional[str] = None    # None = the model's own way
    env_override: List[str] = Field(default_factory=list)
    providers: List[LlmProvider] = Field(default_factory=list)
    keys_file: str = ""                  # where the app writes keys, on the server's computer
    connected: bool = True               # False: the server has no model, its key is missing


class UsageAmount(_Model):
    cost: float = 0.0                    # US dollars
    estimated: float = 0.0               # the part of it worked out from listed prices, because the provider did not report it
    requests: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    unpriced: int = 0                    # requests whose cost is not known at all


class UsageDay(UsageAmount):
    day: str                             # such as 2026-12-31


class UsageActivity(UsageAmount):
    activity: str                        # chat, summary, knowledge, quiz, settings or other


class UsageModel(UsageAmount):
    provider: str = ""
    model: str = ""


class UsagePart(UsageAmount):
    kind: str                            # session, deleted_session or activity
    session_id: str = ""
    activity: str = ""
    title: str = ""


class UsageDocument(UsageAmount):
    kind: str                            # document, deleted (all deleted ones together) or none (not for a document)
    doc_id: str = ""
    title: str = ""
    parts: List[UsagePart] = Field(default_factory=list)


class Balance(_Model):
    """What is left in the account of the provider in use. US dollars."""
    given: float                         # what the reader read on the provider's website, and when
    given_at: float
    left: float                          # that, without what was spent since
    elsewhere: Optional[float] = None    # spent outside this app between the last two balances given; None = not known
    a_day: Optional[float] = None        # recent spending; None = not recorded for long enough
    days_left: Optional[float] = None
    a_question: Optional[float] = None   # what a chat question cost lately
    questions_left: Optional[int] = None


class UsageReport(_Model):
    since: float = 0.0                   # the first request that was recorded; 0 = none yet
    total: UsageAmount = Field(default_factory=UsageAmount)
    days: List[UsageDay] = Field(default_factory=list)           # every day of the period, oldest first
    documents: List[UsageDocument] = Field(default_factory=list)     # these three: the most expensive first
    activities: List[UsageActivity] = Field(default_factory=list)
    models: List[UsageModel] = Field(default_factory=list)
    provider: str = ""                   # the one in use, with its own pages about the account
    credits_url: str = ""
    logs_url: str = ""
    balance: Optional[Balance] = None    # None = the reader has not given one


class JobError(_Model):
    code: str
    message: str


class Job(_Model):
    """A document registration running on the server.

    ``state``: queued -> running -> succeeded | failed | cancelled; paused is a rest stop that ``resume_job`` continues from. When succeeded, ``document`` is set; when
    failed, ``error`` is. ``reused`` means identical content was already registered (nothing ran).
    """
    job_id: str
    state: str
    filename: str
    created_at: str
    kind: str = "register_document"
    started_at: Optional[str] = None
    finished_at: Optional[str] = None
    queue_position: Optional[int] = None  # 1 = next to run, while queued
    reused: bool = False
    progress: float = 0.0       # 0..1 across parsing, indexing and building the knowledge graph
    stage: str = ""             # what the server is doing now
    document: Optional[Document] = None
    error: Optional[JobError] = None

    @property
    def done(self) -> bool:
        return self.state in ("succeeded", "failed", "cancelled")


class Context(_Model):
    user_knowledge: dict = Field(default_factory=dict)
    session_data: dict = Field(default_factory=dict)
    document_context: dict = Field(default_factory=dict)
    concept_graph_info: dict = Field(default_factory=dict)


class ConceptResult(_Model):
    concept: str
    data: Any = None


class Health(_Model):
    status: str
    version: str
    api_version: str
    protocols: List[str] = Field(default_factory=list)
    supported_types: List[str] = Field(default_factory=list)  # file extensions the server can read
    jobs_pending: int = 0


# ----------------------------------------------------------------------------- the document's structure and knowledge
class Section(_Model):
    id: str
    ordinal: int                # reading-order position; this is what "section_id" means everywhere
    title: str
    depth: int
    parent_id: Optional[str] = None
    page_start: int
    page_end: int


class Structure(_Model):
    doc_id: str
    title: str
    format: str
    pages: int
    sections: List[Section]


class ConceptInfo(_Model):
    id: str
    name: str
    introduced_ordinal: int
    section_id: str = ""
    definition: str = ""
    importance: int = 0
    aliases: List[str] = Field(default_factory=list)


class Relation(_Model):
    src: str
    dst: str
    type: str                   # prerequisite_of | part_of | example_of | contrasts_with | related_to
    strength: int = 1


class Knowledge(_Model):
    """The knowledge graph as a reader at ``as_of`` would know it (None = the whole document)."""
    as_of: Optional[int] = None
    concepts: List[ConceptInfo]
    relations: List[Relation]


class SectionDependency(_Model):
    section_id: str
    title: str
    concepts: List[str]
    weight: int


class SectionText(_Model):
    """What a section says, with its subsections."""
    ordinal: int
    title: str
    page_start: int
    page_end: int
    text: str


class SectionKnowledge(_Model):
    section_id: str
    title: str
    introduces: List[ConceptInfo]
    uses_earlier: List[ConceptInfo]
    depends_on: List[SectionDependency]     # earlier sections this one relies on


class GrowthPoint(_Model):
    step: int
    section_id: str
    ordinal_end: int
    words: int
    new_concepts: int
    total_concepts: int
    total_relations: int
    novelty: float
    reuse: float


# ----------------------------------------------------------------------------- the learner
class DocumentRef(_Model):
    doc_id: str
    title: str


class Belief(_Model):
    concept_id: str
    name: str
    p_known: float
    evidence: int
    carried_from: Optional[DocumentRef] = None     # no evidence here: it starts from what you showed in this other document


class Learner(_Model):
    level: str
    prior: float
    position: Optional[int] = None
    concepts: List[Belief]
    total: int = 0                 # concepts in the whole document
    known_before: int = 0          # of those, how many you know from other documents


class ReviewItem(_Model):
    concept_id: str
    name: str
    p_known: float
    retention: float               # 1 on the day of the last answer, 0.6 on the day it is due
    last_seen: float
    due: bool
    due_at: float = 0.0


class DueItem(ReviewItem):
    doc_id: str
    title: str


class DailyReview(_Model):
    due: int                       # over all documents
    today: int                     # of those, how many are left for today
    items: List[DueItem]           # what is due, in the order in which it is asked
    next_due_at: Optional[float] = None


class TermPlace(_Model):
    page: Optional[int] = None     # None: the document has no pages
    section: str = ""
    passage: str = ""


class Term(_Model):
    name: str
    aliases: List[str] = Field(default_factory=list)
    definition: str = ""           # empty: the text has given none up to that position
    introduced: Optional[TermPlace] = None
    defined: Optional[TermPlace] = None
    p_known: float
    evidence: int = 0
    carried_from: Optional[DocumentRef] = None


class Region(_Model):
    """An equation, a figure or a table on a page of a PDF."""
    id: str
    kind: str                      # equation | figure | table
    page: int                      # from 1
    bbox: List[float]              # x0, y0, x1, y1 in points, from the top left corner of the page
    label: str = ""
    text: str = ""


class GlanceFigure(_Model):
    """The first figure with a caption."""
    page: int
    caption: str
    picture: str                   # a PNG in base64


class Glance(_Model):
    """What a paper says about itself, for a quick pass."""
    abstract: str = ""
    conclusion: str = ""
    conclusion_page: int = 0       # 0 = none was found
    figure: Optional[GlanceFigure] = None


class Regions(_Model):
    regions: List[Region]


class RegionPlace(_Model):
    page: int
    section: str = ""
    passage: str = ""
    sentence: str = ""


class RegionSymbol(_Model):
    symbol: str                    # LaTeX
    meaning: str
    place: Optional[RegionPlace] = None    # None: the usual meaning, the document does not state it


class RegionPart(_Model):
    name: str
    meaning: str


class RegionExplanation(_Model):
    id: str
    kind: str
    page: int
    label: str = ""
    latex: str = ""                # equations: this and the next three
    in_words: str = ""
    symbols: List[RegionSymbol] = Field(default_factory=list)
    purpose: str = ""
    shows: str = ""                # figures and tables: this and the next four
    parts: List[RegionPart] = Field(default_factory=list)
    finding: str = ""
    place: Optional[RegionPlace] = None
    caution: str = ""
    model: str = ""
    created_at: float = 0.0


class CellEntry(_Model):
    value: str
    state: str                     # stated | unconfirmed | by_reader
    quote: str = ""
    page: int = 0                  # 0 = no place
    section: str = ""
    passage: str = ""


class Cell(_Model):
    state: str                     # stated | unconfirmed | not_stated (an answer) | by_reader | unread (nobody has looked yet)
    entries: List[CellEntry] = Field(default_factory=list)
    outdated: bool = False
    model: str = ""
    at: float = 0.0


class Card(_Model):
    """What a paper says about a few things, each with its place."""
    doc_id: str
    cells: Dict[str, Cell]


class ComparisonInfo(_Model):
    id: str
    name: str
    collection_id: str = ""
    papers: int
    created_at: float = 0.0
    updated_at: float = 0.0


class ComparisonRow(_Model):
    doc_id: str = ""
    paper_id: str = ""
    title: str
    state: str                     # ready | not_opened | deleted
    cells: Dict[str, Cell] = Field(default_factory=dict)


class MissingCells(_Model):
    doc_id: str
    columns: List[str]


class Comparison(ComparisonInfo):
    columns: List[str]
    rows: List[ComparisonRow]
    missing: List[MissingCells] = Field(default_factory=list)      # to read with ``read_card``: one request to the model for each
    request_cost: Optional[float] = None                           # in US dollars; None = not known


class ComparisonFile(_Model):
    filename: str
    text: str


class Terms(_Model):
    terms: List[Term]


class SearchHit(_Model):
    kind: str                      # title | text | note | question | answer
    doc_id: str = ""               # empty: a paper that has not been opened yet
    paper_id: str = ""
    title: str                     # of the document
    snippet: str = ""
    marks: List[Tuple[int, int]] = Field(default_factory=list)      # the words found, in the snippet
    passage: str = ""              # text: the whole paragraph
    page: Optional[int] = None
    section: str = ""
    at: Optional[float] = None
    session_id: str = ""
    ref: str = ""                  # the message or note
    locked: bool = False           # on a page that is not unlocked yet: no text


class SearchGroup(_Model):
    kind: str                      # titles | text | notes | conversations
    hits: List[SearchHit]
    more: bool = False


class SearchResults(_Model):
    groups: List[SearchGroup]
    complete: bool = True          # False: documents from before are still being added


class ReviewExport(_Model):
    filename: str
    text: str
    cards: int
    left_out: int                  # concepts without a definition in the text


class HistoryPoint(_Model):
    at: float
    kind: str
    concept_id: str
    name: str = ""
    before: float = 0.0
    after: float = 0.0


class Export(_Model):
    filename: str
    markdown: str


class QuizQuestion(_Model):
    id: str
    concept_id: str
    concept: str
    question: str
    options: List[str]
    difficulty: float
    kind: str                   # practice | diagnostic | review
    doc_id: str = ""
    title: str = ""             # of the document (review)
    page: Optional[int] = None


class Diagnostic(_Model):
    level: str
    prior: float
    questions: List[QuizQuestion]


class AnswerResult(_Model):
    correct: bool
    correct_index: int
    explanation: str = ""
    already_answered: bool = False
    page: Optional[int] = None  # the passage that the question comes from
    passage: str = ""


# ----------------------------------------------------------------------------- conversations
class Citation(_Model):
    """A statement of an answer and the passage of the document it rests on."""
    at: int                        # position in the text of the answer, behind the statement
    page: Optional[int] = None     # None: the document has no pages
    section: str = ""
    passage: str                   # the paragraph
    sentence: str = ""             # the part of it closest to the statement
    doc_id: str = ""               # of which document, when the question was put to several
    title: str = ""


class Coverage(_Model):
    """What a question to several documents could see of one of them."""
    doc_id: str = ""
    paper_id: str = ""
    title: str
    state: str                     # used | searched (nothing fitted) | not_read | not_opened (a paper without a document) | not_ready
    pages: int = 0
    searched_pages: int = 0        # fewer than ``pages``: the rest is not processed yet


class ChatResult(ExplanationResult):
    session_id: str = ""
    message_id: int = 0
    citations: List[Citation] = Field(default_factory=list)
    coverage: List[Coverage] = Field(default_factory=list)         # only for a question to several documents


class Session(_Model):
    id: str
    doc_id: str
    title: str
    created_at: float
    updated_at: float
    messages: int = 0
    notes: int = 0


class Message(_Model):
    id: int
    role: str                   # user | assistant
    text: str
    kind: str                   # ask | explain | summarize
    created_at: float
    meta: dict = Field(default_factory=dict)       # follow_ups, section_id, concept_ids, resources, citations


class Note(_Model):
    id: str
    kind: str                   # note | summary
    text: str
    created_at: float


class SessionDetail(_Model):
    session: Session
    messages: List[Message]
    notes: List[Note]


class StreamEvent(_Model):
    """One event of a streamed reply. ``type``: "session" (data: the Session), "status" (data: stage, text),
    "delta" (data: text), "done" (data: the ChatResult)."""
    type: str
    data: dict = Field(default_factory=dict)

    @property
    def text(self) -> str:
        return str(self.data.get("text", ""))

    @property
    def result(self) -> Optional[ChatResult]:
        return ChatResult.model_validate(self.data) if self.type == "done" else None


# ----------------------------------------------------------------------------- research journey
class Paper(_Model):
    id: str
    title: str
    authors: str = ""
    year: int = 0                        # 0 = not known
    arxiv_id: str = ""
    doi: str = ""
    url: str = ""
    doc_id: str = ""                     # empty until the paper is opened in the app
    pages: int = 0
    words: int = 0
    difficulty: float = 1.0
    status: str
    depth: str
    priority: str
    deadline: str = ""
    queue_position: int = 0              # 0 = not in the queue
    completed_at: float = 0.0
    created_at: float = 0.0
    readiness: str                       # ready | blocked | in_progress | completed. Blocked is advice, not a lock
    blocked_by: List[str] = Field(default_factory=list)
    unlocks: int = 0                     # unfinished papers waiting for this one, directly or not
    estimated_minutes: float = 0.0
    estimate_is_rough: bool = False      # the length is a guess
    spent_minutes: float = 0.0
    collections: List[str] = Field(default_factory=list)
    areas: List[str] = Field(default_factory=list)               # where the reader placed it, the main area first
    contribution: str = ""               # the kind of contribution, as the reader placed it
    placed: bool = False


class Area(_Model):
    id: str
    name: str
    question: str = ""
    search: str = ""                     # words for counting new papers on arXiv; empty = not followed


class AreaList(_Model):
    areas: List[Area] = Field(default_factory=list)


class PaperRelation(_Model):
    """What a paper changed about an earlier one. It blocks nothing."""
    paper_id: str
    earlier_id: str
    relation: str                        # improves | replaces | combines | applies | analyses
    change: str = ""
    quote: str = ""
    page: int = 0
    source: str = "user"                 # user | ai


class GuessedRelation(_Model):
    paper_id: str
    relation: str
    change: str = ""


class PlacementGuess(_Model):
    areas: List[str] = Field(default_factory=list)
    kind: str = ""
    idea: str = ""
    earlier: List[GuessedRelation] = Field(default_factory=list)
    skipped: bool = False


class FoundIdea(_Model):
    value: str = ""
    quote: str = ""
    page: int = 0                        # 0 = its quote is not in the paper
    section: str = ""


class FoundEquation(_Model):
    latex: str = ""
    meaning: str = ""
    quote: str = ""
    page: int = 0
    section: str = ""


class EarlierWork(_Model):
    title: str                           # stands in the paper's reference list
    relation: str
    change: str = ""
    quote: str = ""
    page: int = 0
    section: str = ""
    paper_id: str = ""                   # the reader's paper it is; empty = not in the list


class PlacementFound(_Model):
    """What the model read. A judgement about the areas and the kind; quotes are checked."""
    areas: List[str] = Field(default_factory=list)
    kind: str = ""
    kind_reason: str = ""
    idea: FoundIdea = Field(default_factory=FoundIdea)
    own_names: List[str] = Field(default_factory=list)           # names invented by the paper that the idea uses all the same
    equation: FoundEquation = Field(default_factory=FoundEquation)
    earlier: List[EarlierWork] = Field(default_factory=list)
    has_references: bool = True          # False: no reference list was found, so no earlier works either
    outdated: bool = False
    at: float = 0.0


class PlacementFinal(_Model):
    areas: List[str] = Field(default_factory=list)
    kind: str = ""
    idea: str = ""
    equation: str = ""
    at: float = 0.0


class Placement(_Model):
    paper_id: str
    state: str                           # none | guessed | found | placed
    guess: Optional[PlacementGuess] = None
    found: Optional[PlacementFound] = None
    final: Optional[PlacementFinal] = None
    relations: List[PaperRelation] = Field(default_factory=list)
    abstract: str = ""


class Dependency(_Model):
    paper_id: str
    prerequisite_id: str
    strength: str                        # required | recommended | optional. Only required blocks
    reason: str = ""
    teaches: str = ""
    evidence: str = ""
    confidence: float = 1.0
    source: str = "user"                 # user | ai
    state: str = "accepted"              # suggested | accepted | rejected
    waived: bool = False


class PaperDetail(_Model):
    paper: Paper
    prerequisites: List[Dependency] = Field(default_factory=list)
    dependents: List[Dependency] = Field(default_factory=list)


class PaperGraph(_Model):
    papers: List[Paper] = Field(default_factory=list)            # in reading order
    dependencies: List[Dependency] = Field(default_factory=list)
    relations: List[PaperRelation] = Field(default_factory=list)      # what they changed about each other


class QueueItem(_Model):
    paper: Paper
    recommended_rank: int                # its place by dependencies, priority and deadline
    read_first: List[str] = Field(default_factory=list)          # prerequisites that stand further down in the queue


class ResearchProgress(_Model):
    total: int = 0                       # without the skipped ones; a paper in several collections counts once
    completed: int = 0
    in_progress: int = 0
    remaining: int = 0
    blocked: int = 0
    skipped: int = 0
    percent: float = 0.0
    spent_minutes: float = 0.0
    remaining_minutes: float = 0.0
    weekly_minutes: List[float] = Field(default_factory=list)    # oldest first; the last is the current week
    projected_date: str = ""             # empty = nothing left, or too little reading to judge by


class Collection(_Model):
    id: str
    name: str
    description: str = ""
    objective: str = ""
    target_date: str = ""
    created_at: float = 0.0
    paper_ids: List[str] = Field(default_factory=list)           # in the reader's learning order
    recommended_order: List[str] = Field(default_factory=list)   # the same papers by dependencies, priority and deadline
    read_first: Dict[str, List[str]] = Field(default_factory=dict)   # paper -> prerequisites that stand after it
    progress: ResearchProgress


class SuggestedGroup(_Model):
    collection_id: str = ""              # empty = a new collection
    name: str
    paper_ids: List[str] = Field(default_factory=list)           # in reading order


class Reference(_Model):
    line: int
    state: str                     # new | known | unreadable
    key: str = ""
    title: str = ""
    authors: str = ""
    year: int = 0
    paper_id: str = ""
    filled: List[str] = Field(default_factory=list)
    problem: str = ""


class ReferencesRead(_Model):
    entries: List[Reference] = Field(default_factory=list)
    saved: bool


class IncompleteReference(_Model):
    paper_id: str
    key: str
    missing: List[str]


class ReferencesFile(_Model):
    filename: str
    text: str
    count: int
    incomplete: List[IncompleteReference] = Field(default_factory=list)


class GroupSuggestions(_Model):
    """Where the papers that are in no collection could go."""
    groups: List[SuggestedGroup] = Field(default_factory=list)
    ungrouped: List[str] = Field(default_factory=list)           # papers that fit nowhere
    title_only: int = 0                  # how many of them were compared by title only


# ----------------------------------------------------------------------------- the lab (D09)
class SpecSource(_Model):
    page: Optional[int] = None
    quote: str = ""
    stated: bool = False                 # the quote was found in the paper
    by_reader: bool = False              # the reader set it


class SpecTask(_Model):
    modality: str
    kind: str


class SpecPort(_Model):
    name: str
    description: str = ""
    shape: str = ""
    dtype: str = ""
    source: SpecSource = Field(default_factory=SpecSource)


class SpecBlock(_Model):
    id: str
    name: str = ""
    kind: str = ""
    repeat: int = 1
    after: List[str] = Field(default_factory=list)
    params: Dict[str, Any] = Field(default_factory=dict)
    description: str = ""
    source: SpecSource = Field(default_factory=SpecSource)


class SpecFact(_Model):
    name: str
    value: str = ""
    source: SpecSource = Field(default_factory=SpecSource)


class SpecResult(_Model):
    metric: str
    value: str = ""
    dataset: str = ""
    model: str = ""
    source: SpecSource = Field(default_factory=SpecSource)


class Spec(_Model):
    """The model a paper proposes, as read from it; every fact has its source."""
    title: str = ""
    summary: str = ""
    task: SpecTask
    inputs: List[SpecPort] = Field(default_factory=list)
    outputs: List[SpecPort] = Field(default_factory=list)
    blocks: List[SpecBlock] = Field(default_factory=list)
    training: List[SpecFact] = Field(default_factory=list)
    datasets: List[SpecFact] = Field(default_factory=list)
    results: List[SpecResult] = Field(default_factory=list)
    open_questions: List[str] = Field(default_factory=list)


class LabAuth(_Model):
    """Who Modelwright takes Doc Explainer for (the token in the server's environment) and what that may do."""
    ok: bool
    enabled: bool = False
    project: str = ""
    role: str = ""
    can_build: bool = False
    can_train: bool = False
    message: str = ""


class LabStatus(_Model):
    reachable: bool
    url: str = ""
    message: str = ""
    capabilities: Optional[Dict[str, Any]] = None
    auth: Optional[LabAuth] = None


class LabModel(_Model):
    """A graph in Modelwright built for a paper: its own model (``baseline``) or a reader's idea (``variant``)."""
    id: str
    doc_id: str
    graph_id: str
    name: str
    role: str
    idea: str = ""
    based_on: str = ""
    valid: bool
    problems: List[str] = Field(default_factory=list)       # left for the reader to fix in the Studio
    changes: List[str] = Field(default_factory=list)        # what was chosen or changed, in words
    created_at: float
    project: str = ""                                       # the Modelwright project it was made in
    open_url: str = ""


class LabExperiment(_Model):
    id: str
    doc_id: str
    remote_id: str
    name: str
    model_ids: List[str]
    created_at: float
    project: str = ""
    status: str = ""


class LabProject(_Model):
    """A Modelwright project the server's token can open (D09 §5a)."""
    id: str
    name: str
    role: str = ""
    can_build: bool = False
    can_train: bool = False


class PaperProject(_Model):
    project: str                                            # where the paper's new models go
    chosen: bool = False                                    # chosen for this paper; else the last chosen, or the server's setting


class LabExperimentDetail(_Model):
    experiment: LabExperiment
    result: Dict[str, Any] = Field(default_factory=dict)
    reported: List[SpecResult] = Field(default_factory=list)


class ReviewSource(_Model):
    paper_id: str
    doc_id: str = ""
    label: str                           # "Vaswani et al. 2017"
    kind: str                            # paper | note | highlight (these two are the reader's own; their words are not kept)
    quote: str = ""
    page: int = 0
    section: str = ""
    passage: str = ""


class ReviewMark(_Model):
    id: str
    start: int
    end: int
    kind: str                            # no_source | number (not in the sources of the sentence)
    detail: str = ""
    seen: bool = False


class ReviewSection(_Model):
    id: str
    title: str
    point: str = ""
    papers: List[str] = Field(default_factory=list)
    text: str = ""                       # with [[1]] for the first of ``sources``
    sources: List[ReviewSource] = Field(default_factory=list)
    marks: List[ReviewMark] = Field(default_factory=list)
    edited: bool = False
    new_text: str = ""                   # written again; waits for a choice
    new_sources: List[ReviewSource] = Field(default_factory=list)


class ReviewPaper(_Model):
    paper_id: str
    title: str
    label: str
    doc_id: str = ""
    state: str                           # read | unread | not_opened | deleted
    notes: int = 0                       # in the conversations about it


class NotUsed(_Model):
    paper_id: str
    reason: str = ""


class LiteratureReviewInfo(_Model):
    id: str
    name: str
    collection_id: str = ""
    created_at: float
    updated_at: float


class LiteratureReview(LiteratureReviewInfo):
    question: str = ""
    language: str = ""
    words: int
    papers: List[ReviewPaper]
    sections: List[ReviewSection]
    not_used: List[NotUsed]
    request_cost: Optional[float] = None


class LiteratureReviewFile(_Model):
    filename: str
    text: str
    bib_filename: str
    bib: str
    open_marks: int                      # sentences the reader has not looked at; they carry a remark in the file
    incomplete: List[IncompleteReference] = Field(default_factory=list)


# ---- the news (D22)
class NewsPaper(_Model):
    arxiv_id: str
    title: str
    abstract: str = ""
    votes: int = 0
    comments: int = 0
    why: str = ""                        # what it does, by the model; "" = not written
    paper_id: str = ""                   # the reader has it already
    near_title: str = ""                 # the paper of the reader it is close to


class NewsGrowth(_Model):
    area_id: str
    name: str
    new: Optional[int] = None
    usual: Optional[int] = None          # on the same days of an average week of the four before
    trend: str = ""                      # more | fewer | same; "" = cannot be said


class NewsSentence(_Model):
    text: str
    papers: List[str]                    # arXiv ids


class NewsWeek(_Model):
    minutes: int = 0
    finished: List[str] = Field(default_factory=list)
    placed: int = 0


class NewsIssue(_Model):
    id: str
    start: str
    end: str
    read: bool
    created_at: float
    missing: List[str] = Field(default_factory=list)       # papers | growth: this service did not answer
    growth: List[NewsGrowth] = Field(default_factory=list)
    discussed: Optional[NewsPaper] = None
    close: List[NewsPaper] = Field(default_factory=list)
    summary: List[NewsSentence] = Field(default_factory=list)
    summary_state: str = "none"          # written | missing (can be asked for) | none (no papers)
    titles: Dict[str, str] = Field(default_factory=dict)   # of the papers the summary is about
    week: NewsWeek


class NewsArea(_Model):
    id: str
    name: str
    search: str


class NewsDays(_Model):
    start: str
    end: str


class NewsDue(NewsDays):
    """What to ask the public services for."""
    days: List[str]
    before: List[NewsDays]
    areas: List[NewsArea]


class NewsNext(_Model):
    id: str
    title: str


class News(_Model):
    issues: List[NewsIssue]           # newest first
    unread: int
    due: Optional[NewsDue] = None
    next_paper: Optional[NewsNext] = None                  # of the reading queue
