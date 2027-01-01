"""Wire models, shared by the REST routes and the JSON-RPC methods.

Request models are strict (unknown fields are rejected); response models mirror what clients get.
The SDK keeps its own copy of the response models, so it never imports the backend.
"""
from __future__ import annotations

import base64
import binascii
from typing import Annotated, Any, Dict, List, Literal, Optional, Tuple

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, field_validator

from doc_explainer.core.common.enums import ExplanationDepth, ExplanationLevel
from doc_explainer.core.common.language import is_language
from doc_explainer.core.research.models import Depth, Priority, State, Status, Strength
from doc_explainer.core.synthesis.review import MAX_SECTIONS, WORDS


class _Request(BaseModel):
    model_config = ConfigDict(extra="forbid")


class _Response(BaseModel):
    model_config = ConfigDict(extra="ignore")


# ----------------------------------------------------------------------------- requests
class StyleBody(_Request):
    level: ExplanationLevel
    depth: ExplanationDepth
    description: str = ""
    examples: Optional[List[str]] = None


def _a_language(name: str) -> str:
    if not is_language(name):
        raise ValueError("the name of a language has only letters, spaces and hyphens")
    return name


_Language = Annotated[str, Field(max_length=40), AfterValidator(_a_language)]           # it goes into the prompt; "" = that of the document


class ExplainBody(_Request):
    selected_text: str = Field(min_length=1, max_length=20000)
    section_id: int = Field(default=0, ge=0)
    style: Optional[StyleBody] = None
    session_id: Optional[str] = Field(default=None, max_length=64)    # record the exchange in this session


class SummarizeBody(_Request):
    selected_text: str = Field(min_length=1, max_length=20000)
    section_id: int = Field(default=0, ge=0)
    session_id: Optional[str] = Field(default=None, max_length=64)


class AskBody(_Request):
    question: str = Field(min_length=1, max_length=4000)
    section_id: int = Field(default=0, ge=0)
    session_id: Optional[str] = Field(default=None, max_length=64)


class ChatBody(_Request):
    """One turn of the conversation. ``kind``: what the reader wants done with ``text``."""
    kind: Literal["explain", "summarize", "ask"] = "ask"
    text: str = Field(min_length=1, max_length=20000)
    section_id: int = Field(default=0, ge=0)
    session_id: Optional[str] = Field(default=None, max_length=64)     # None = the session used last (or a new one)
    level: Optional[ExplanationLevel] = None
    background: str = Field(default="", max_length=500)       # the reader about themselves; for the tutor, not stored
    context: Literal["earlier", "selection"] = "earlier"      # selection = send only ``text`` (fewer tokens)
    language: _Language = ""
    visualize: bool = False      # also describe a diagram, as a ```visual block in the reply
    image: Optional[str] = Field(default=None, max_length=6_000_000)   # a PNG the question is about, in base64

    @field_validator("image")
    @classmethod
    def _a_png(cls, value):
        if value is not None:
            try:
                data = base64.b64decode(value, validate=True)
            except binascii.Error:
                raise ValueError("image must be base64")
            if not data.startswith(b"\x89PNG"):
                raise ValueError("image must be a PNG")
        return value


class LibraryChatBody(_Request):
    """A question to several documents: those in ``doc_ids``, else those of a collection, else all."""
    text: str = Field(min_length=1, max_length=20000)
    collection_id: Optional[str] = Field(default=None, max_length=64)
    doc_ids: List[Annotated[str, Field(min_length=1, max_length=64)]] = Field(default_factory=list, max_length=200)
    only_read: bool = False      # nothing after the reader's position in each document
    session_id: Optional[str] = Field(default=None, max_length=64)     # None = the session used last (or a new one)
    level: Optional[ExplanationLevel] = None
    background: str = Field(default="", max_length=500)
    language: _Language = ""
    visualize: bool = False


class LibraryScopeParams(_Request):
    collection_id: Optional[str] = Field(default=None, max_length=64)


class SessionCreateBody(_Request):
    title: str = Field(default="", max_length=200)


class SessionRenameBody(_Request):
    title: str = Field(min_length=1, max_length=200)


class NoteBody(_Request):
    text: str = Field(min_length=1, max_length=20000)
    kind: Literal["note", "summary"] = "note"


# Parameter models for JSON-RPC: the REST path/query parameters become fields.
class RegisterParams(_Request):
    filename: str = Field(min_length=1, max_length=255)
    content_b64: str = Field(min_length=1)
    build_graph: bool = True
    pages: Optional[int] = Field(default=None, ge=1)


class DocIdParams(_Request):
    doc_id: str = Field(min_length=1, max_length=64)


class IndexBody(_Request):
    up_to_page: int = Field(ge=1)


class IndexParams(DocIdParams, IndexBody):
    pass


class LlmBody(_Request):
    provider: str = Field(min_length=1, max_length=40)
    model: Optional[str] = Field(default=None, max_length=200)        # None = the provider's default
    vision_model: Optional[str] = Field(default=None, max_length=200)  # for pictures; None = the provider's
    reasoning_level: Optional[Literal["none", "minimal", "low", "medium", "high", "xhigh", "max"]] = None  # None = the model's own way


class LlmModelsParams(_Request):
    provider: str = Field(min_length=1, max_length=40)


class LlmProvider(_Response):
    name: str
    default_model: str = ""
    default_vision_model: str = ""
    key_env: str = ""
    key_set: bool = False
    key_source: str = ""                                    # environment | app (the keys file, D29) | dotenv | "" = not set


class LlmInfo(_Response):
    provider: str
    model: str
    vision_model: str = ""
    reasoning_level: Optional[str] = None                   # None = the model's own way
    env_override: List[str] = Field(default_factory=list)   # environment variables that win over the saved choice
    providers: List[LlmProvider] = Field(default_factory=list)
    keys_file: str = ""                                     # the file the app writes keys into, on the service's computer (D29)
    connected: bool = True                                  # False: no model, its key is missing


class LlmModel(_Response):
    id: str
    input_price: Optional[float] = None      # US dollars for a million tokens; None = the provider does not say
    output_price: Optional[float] = None
    vision: Optional[bool] = None            # reads pictures; None = the provider does not say
    reasoning_levels: Optional[List[str]] = None             # [] = it does not reason; None = the provider does not say
    context: int = 0                         # tokens; 0 = not known


class LlmModels(_Response):
    models: List[LlmModel] = Field(default_factory=list)


class SpeechInfo(_Response):
    """Speech through the chat model's provider (D27): what it offers, and the prices from its list (None = not offered or not known)."""
    provider: str
    transcription_model: Optional[str] = None
    speech_model: Optional[str] = None
    voice: Optional[str] = None
    price_per_hour: Optional[float] = None                  # US dollars for an hour of recorded sound
    price_per_million_characters: Optional[float] = None    # US dollars for a million characters read aloud


class TranscribeBody(_Request):
    audio_b64: str = Field(min_length=8, max_length=8_000_000)       # a WAV file, base64 (two minutes of 16 kHz mono fit)
    language: Optional[str] = Field(default=None, min_length=2, max_length=5, pattern=r"^[a-z]{2,3}$")   # ISO 639-1; None = found out


class Transcript(_Response):
    text: str


class SayBody(_Request):
    text: str = Field(min_length=1, max_length=4000)
    voice: Optional[str] = Field(default=None, max_length=80)        # a voice of the provider's speech model; None = the configured one


class SpeechSound(_Response):
    audio_b64: str                                          # a WAV file, base64


def decode_b64(value: str, name: str) -> bytes:
    try:
        return base64.b64decode(value, validate=True)
    except (binascii.Error, ValueError):
        from .errors import ServiceError
        raise ServiceError("invalid_params", f"{name} is not valid base64.")


class EmbeddingsInfo(_Response):
    """Where documents are embedded for searching (D27 section 3)."""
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


class OcrInfo(_Response):
    """Who reads scanned pages (D27 section 4)."""
    where: str                                              # local | online
    provider: str = ""
    vision_model: Optional[str] = None
    price_per_page: Optional[float] = None                  # US dollars for one scanned page online, roughly; None = not known
    local_ready: bool = True                                # False = RapidOCR is not here (the program without Python: a pack, D26 X8)


class OcrBody(_Request):
    where: Literal["local", "online"]


class EmbeddingsBody(_Request):
    where: Literal["local", "online"]
    provider: Optional[str] = Field(default=None, min_length=1, max_length=40)    # None = the chat model's
    model: Optional[str] = Field(default=None, max_length=200)                    # None = the provider's embedding_model


class BalanceBody(_Request):
    amount: Optional[float] = Field(default=None, ge=0, le=1_000_000)  # US dollars left now; None = forget it


class UsageParams(_Request):
    days: int = Field(default=0, ge=0, le=3660)                        # today and the days before it; 0 = everything
    time_zone: Optional[str] = Field(default=None, max_length=64)      # where the reader's days begin


class UsageAmount(_Response):
    cost: float = 0.0                    # US dollars
    estimated: float = 0.0               # the part of it worked out from listed prices, because the provider did not report it
    requests: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    unpriced: int = 0                    # requests whose cost is not known at all


class UsageDay(UsageAmount):
    day: str                             # such as 2026-12-31


class UsageActivity(UsageAmount):
    activity: str                        # chat, library, summary, knowledge, quiz, lab, synthesis, settings or other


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


class Balance(_Response):
    """What is left in the account of the provider in use. US dollars."""
    given: float                         # what the reader read on the provider's website, and when
    given_at: float
    left: float                          # that, without what was spent since
    elsewhere: Optional[float] = None    # spent outside this app between the last two balances given; None = not known
    a_day: Optional[float] = None        # recent spending; None = not recorded for long enough
    days_left: Optional[float] = None
    a_question: Optional[float] = None   # what a chat question cost lately
    questions_left: Optional[int] = None


class UsageReport(_Response):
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


class SectionAtParams(DocIdParams):
    page: int = Field(ge=0)
    position: int = Field(ge=0)


class ExplainParams(DocIdParams, ExplainBody):
    pass


class ChatParams(DocIdParams, ChatBody):
    pass


class SessionIdParams(DocIdParams):
    session_id: str = Field(min_length=1, max_length=64)


class SessionCreateParams(DocIdParams, SessionCreateBody):
    pass


class LibrarySessionCreateBody(LibraryScopeParams, SessionCreateBody):
    pass


class LibrarySessionParams(_Request):
    session_id: str = Field(min_length=1, max_length=64)


class SummaryBody(_Request):
    language: _Language = ""


class SessionSummaryParams(SessionIdParams, SummaryBody):
    pass


class LibrarySessionSummaryParams(LibrarySessionParams, SummaryBody):
    pass


class LibrarySessionRenameParams(LibrarySessionParams, SessionRenameBody):
    pass


class LibraryNoteParams(LibrarySessionParams, NoteBody):
    pass


class LibraryNoteIdParams(LibrarySessionParams):
    note_id: str = Field(min_length=1, max_length=64)


class LibraryNoteEditParams(LibraryNoteIdParams):
    text: str = Field(min_length=1, max_length=20000)


class SessionRenameParams(SessionIdParams, SessionRenameBody):
    pass


class NoteParams(SessionIdParams, NoteBody):
    pass


class NoteIdParams(SessionIdParams):
    note_id: str = Field(min_length=1, max_length=64)


class NoteEditParams(NoteIdParams):
    text: str = Field(min_length=1, max_length=20000)


class SummarizeParams(DocIdParams, SummarizeBody):
    pass


class AskParams(DocIdParams, AskBody):
    pass


class ContextParams(DocIdParams):
    section_id: int = Field(default=0, ge=0)


class ConceptParams(DocIdParams):
    name: str = Field(min_length=1, max_length=200)


class NotSameBody(_Request):
    other_doc_id: str = Field(min_length=1, max_length=200)


class NotSameParams(ConceptParams, NotSameBody):
    pass


class KnownBody(_Request):
    known: bool


class KnownParams(ConceptParams, KnownBody):
    pass


class PrerequisiteParams(ConceptParams):
    max_depth: int = Field(default=3, ge=1, le=10)


class LearningPathParams(ConceptParams):
    pass


class RecommendParams(ConceptParams):
    limit: int = Field(default=5, ge=1, le=50)


class KnowledgeParams(DocIdParams):
    upto: Optional[int] = Field(default=None, ge=0)        # reading-order position; None = the whole document


class RegionsParams(DocIdParams):
    page: int = Field(ge=1)


class RegionExplainBody(_Request):
    again: bool = False            # ask the model again, though there is an explanation
    language: _Language = ""


class RegionExplainParams(DocIdParams, RegionExplainBody):
    region_id: str = Field(max_length=100)


class SectionParams(DocIdParams):
    section_id: int = Field(ge=0)


class QuizBody(_Request):
    section_id: Optional[int] = Field(default=None, ge=0)
    count: int = Field(default=5, ge=1, le=10)
    language: _Language = ""


class QuizParams(DocIdParams, QuizBody):
    pass


class AnswerBody(_Request):
    choice: int = Field(ge=0, le=9)


class AnswerParams(DocIdParams, AnswerBody):
    question_id: str = Field(min_length=1, max_length=64)


class DiagnosticBody(_Request):
    level: str = Field(default="intermediate", pattern="^(beginner|intermediate|advanced|expert)$")
    known_topics: List[str] = Field(default_factory=list, max_length=30)
    questions: int = Field(default=6, ge=1, le=12)
    language: _Language = ""


class DiagnosticParams(DocIdParams, DiagnosticBody):
    pass


class FeedbackBody(_Request):
    verdict: str = Field(pattern="^(too_easy|too_hard|just_right)$")
    concept_ids: List[str] = Field(min_length=1, max_length=20)


class FeedbackParams(DocIdParams, FeedbackBody):
    pass


class ProgressBody(_Request):
    section_id: int = Field(ge=0)


class ProgressParams(DocIdParams, ProgressBody):
    pass


class JobIdParams(_Request):
    job_id: str = Field(min_length=1, max_length=64)


class NoParams(_Request):
    pass


class TimeZoneParams(_Request):
    time_zone: Optional[str] = Field(default=None, max_length=64)      # such as Asia/Kolkata; the server's when left out


class SessionExportParams(SessionIdParams, TimeZoneParams):
    pass


class LibraryExportParams(LibrarySessionParams, TimeZoneParams):
    pass


# ----------------------------------------------------------------------------- responses
class ExplanationStyleOut(_Response):
    level: str
    depth: str
    description: str = ""
    examples: Optional[List[Any]] = None


class ResourceSuggestionOut(_Response):
    concept: str
    resource_type: str
    difficulty: str


class ExplanationMetadataOut(_Response):
    estimated_complexity: float = 0.0
    user_knowledge_matched: bool = False
    gap_bridging: bool = False
    processing_time_ms: float = 0.0


class ResourceOut(_Response):
    title: str
    url: str
    type: str
    description: str = ""
    difficulty: Any = None
    source: str = ""


class ExplanationOut(_Response):
    explanation: str
    style: Optional[ExplanationStyleOut] = None
    context_used: dict = Field(default_factory=dict)
    known_concepts_used: List[str] = Field(default_factory=list)
    unknown_concepts_explained: List[str] = Field(default_factory=list)
    follow_up_questions: List[str] = Field(default_factory=list)
    suggested_resources: List[ResourceSuggestionOut] = Field(default_factory=list)
    metadata: Optional[ExplanationMetadataOut] = None
    resources: List[ResourceOut] = Field(default_factory=list)


class ExplanationResult(_Response):
    text: str
    explanation: ExplanationOut
    processing_time_ms: float = 0.0


class CitationOut(_Response):
    """A statement of an answer and the passage of the document it rests on."""
    at: int                        # position in the text of the answer, behind the statement
    page: Optional[int] = None     # None: the document has no pages
    section: str = ""
    passage: str                   # the paragraph
    sentence: str = ""             # the part of it closest to the statement
    doc_id: str = ""               # of which document, when the question was put to several
    title: str = ""


class RegionOut(_Response):
    """An equation, a figure or a table on a page of a PDF."""
    id: str
    kind: str                      # equation | figure | table
    page: int                      # from 1
    bbox: List[float]              # x0, y0, x1, y1 in points, from the top left corner of the page
    label: str = ""                # its number in the document
    text: str = ""                 # as the file has it; for a figure or table, the caption


class GlanceFigure(_Response):
    """The first figure with a caption."""
    page: int
    caption: str
    picture: str                   # a PNG in base64


class GlanceOut(_Response):
    """What a paper says about itself, for a quick pass."""
    abstract: str = ""
    conclusion: str = ""
    conclusion_page: int = 0       # 0 = none was found
    figure: Optional[GlanceFigure] = None


class RegionsOut(_Response):
    regions: List[RegionOut]


class RegionPlaceOut(_Response):
    page: int
    section: str = ""
    passage: str
    sentence: str = ""             # the words that say it


class RegionSymbolOut(_Response):
    symbol: str                    # LaTeX
    meaning: str
    place: Optional[RegionPlaceOut] = None     # None: the usual meaning, the document does not state it


class RegionPartOut(_Response):
    name: str
    meaning: str


class RegionExplanationOut(_Response):
    id: str
    kind: str
    page: int
    label: str = ""
    latex: str = ""                # equations, from here
    in_words: str = ""
    symbols: List[RegionSymbolOut] = Field(default_factory=list)
    purpose: str = ""
    shows: str = ""                # figures and tables, from here
    parts: List[RegionPartOut] = Field(default_factory=list)
    finding: str = ""
    place: Optional[RegionPlaceOut] = None     # where the authors say what they conclude; None: not found
    caution: str = ""
    model: str = ""
    created_at: float = 0.0


class CoverageOut(_Response):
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
    citations: List[CitationOut] = Field(default_factory=list)
    coverage: List[CoverageOut] = Field(default_factory=list)      # only for a question to several documents


class DocumentInfo(_Response):
    doc_id: str
    title: str
    filename: str
    size_bytes: int
    uploaded_at: str
    knowledge: str = "none"        # ready | partial | failed | none: whether the knowledge graph was built
    sections: int = 0
    concepts: int = 0
    pages: int = 0
    indexed_pages: int = 0         # pages 1..this are processed (equal to pages when all of it is)


class JobError(_Response):
    code: str
    message: str


class JobInfo(_Response):
    """A document registration running in the background.

    state: queued -> running -> succeeded | failed. ``document`` is set on success, ``error`` on
    failure. ``queue_position`` is 1-based while queued. ``reused`` means identical content was
    already registered, so nothing was re-processed.
    """
    job_id: str
    kind: str = "register_document"
    state: str
    filename: str
    created_at: str
    started_at: Optional[str] = None
    finished_at: Optional[str] = None
    queue_position: Optional[int] = None
    reused: bool = False
    progress: float = 0.0          # 0..1 across parsing, indexing and building the knowledge graph
    stage: str = ""                # what it is doing now
    document: Optional["DocumentInfo"] = None
    error: Optional[JobError] = None


class SessionOut(_Response):
    id: str
    doc_id: str
    title: str
    created_at: float
    updated_at: float
    messages: int = 0
    notes: int = 0


class SessionList(_Response):
    sessions: List[SessionOut]


class MessageOut(_Response):
    id: int
    role: str                      # user | assistant
    text: str
    kind: str                      # ask | explain | summarize
    created_at: float
    meta: dict = Field(default_factory=dict)     # follow_ups, section_id, concept_ids, resources


class NoteOut(_Response):
    id: str
    kind: str                      # note | summary
    text: str
    created_at: float


class SessionDetail(_Response):
    session: SessionOut
    messages: List[MessageOut]
    notes: List[NoteOut]


class JobList(_Response):
    jobs: List[JobInfo]


class DocumentList(_Response):
    documents: List[DocumentInfo]


class SectionRef(_Response):
    section_id: int


class ContextOut(_Response):
    user_knowledge: dict = Field(default_factory=dict)
    session_data: dict = Field(default_factory=dict)
    document_context: dict = Field(default_factory=dict)
    concept_graph_info: dict = Field(default_factory=dict)


class ConceptResult(_Response):
    concept: str
    data: Any = None


class Health(_Response):
    status: str
    version: str
    api_version: str
    protocols: List[str]
    supported_types: List[str] = Field(default_factory=list)
    jobs_pending: int = 0


# ----------------------------------------------------------------------------- structure and knowledge
class SectionOut(_Response):
    id: str
    ordinal: int
    title: str
    depth: int
    parent_id: Optional[str] = None
    page_start: int
    page_end: int


class StructureOut(_Response):
    doc_id: str
    title: str
    format: str
    pages: int
    sections: List[SectionOut]


class ConceptOut(_Response):
    id: str
    name: str
    introduced_ordinal: int
    section_id: str = ""
    definition: str = ""
    importance: int = 0
    aliases: List[str] = Field(default_factory=list)


class TermPlaceOut(_Response):
    page: Optional[int] = None     # None: the document has no pages
    section: str = ""
    passage: str = ""              # the paragraph, to find it on the page


class TermOut(_Response):
    name: str
    aliases: List[str] = Field(default_factory=list)
    definition: str = ""           # the latest one up to the position; empty: the text has given none so far
    introduced: Optional[TermPlaceOut] = None
    defined: Optional[TermPlaceOut] = None
    p_known: float
    evidence: int = 0
    carried_from: Optional[DocumentRef] = None


class TermsOut(_Response):
    terms: List[TermOut]


class RelationOut(_Response):
    src: str
    dst: str
    type: str
    strength: int = 1


class KnowledgeOut(_Response):
    as_of: Optional[int] = None
    concepts: List[ConceptOut]
    relations: List[RelationOut]


class SectionDependencyOut(_Response):
    section_id: str
    title: str
    concepts: List[str]
    weight: int


class SectionTextOut(_Response):
    ordinal: int                # the section_id it was asked for with
    title: str
    page_start: int
    page_end: int
    text: str                   # with its subsections, in reading order


class SectionKnowledgeOut(_Response):
    section_id: str
    title: str
    introduces: List[ConceptOut]
    uses_earlier: List[ConceptOut]
    depends_on: List[SectionDependencyOut]


class GrowthPointOut(_Response):
    step: int
    section_id: str
    ordinal_end: int
    words: int
    new_concepts: int
    total_concepts: int
    total_relations: int
    novelty: float
    reuse: float


class GrowthOut(_Response):
    points: List[GrowthPointOut]


# ----------------------------------------------------------------------------- the learner
class DocumentRef(_Response):
    doc_id: str
    title: str


class BeliefOut(_Response):
    concept_id: str
    name: str
    p_known: float
    evidence: int
    carried_from: Optional[DocumentRef] = None     # no evidence here: the starting point comes from this other document of the reader


class LearnerOut(_Response):
    level: str
    prior: float
    position: Optional[int] = None
    concepts: List[BeliefOut]
    total: int = 0                 # concepts in the whole document
    known_before: int = 0          # of those, how many the reader knows from other documents


class ReviewItemOut(_Response):
    concept_id: str
    name: str
    p_known: float
    retention: float               # what is still remembered: 1 on the day of the last answer, 0.6 on the day it is due
    last_seen: float               # unix time of the last graded answer, or of the first meeting if there is none
    due: bool
    due_at: float = 0.0            # unix time: the midnight at which the due day begins


class ReviewOut(_Response):
    items: List[ReviewItemOut]     # weakest retention first


class DueItemOut(ReviewItemOut):
    doc_id: str
    title: str


class DailyReviewOut(_Response):
    due: int                       # over all documents of the reader
    today: int                     # of those, how many are left for today
    items: List[DueItemOut]        # what is due, in the order in which it is asked
    next_due_at: Optional[float] = None         # when the next one is due that is not due yet


class ReviewQuestionsBody(TimeZoneParams):
    count: int = Field(default=5, ge=1, le=5)
    have: List[str] = Field(default_factory=list, max_length=50)       # questions the reader still has in front of them
    language: _Language = ""
    anyway: bool = False                                               # nothing is due: ask about what is remembered least


class ReviewExportParams(_Request):
    doc_id: Optional[str] = Field(default=None, max_length=64)


class ReviewExportOut(_Response):
    filename: str
    text: str
    cards: int
    left_out: int                  # concepts without a definition in the text


# ----------------------------------------------------------------------------- search
class SearchBody(_Request):
    q: str = Field(min_length=1, max_length=300)
    kinds: Optional[str] = Field(default=None, max_length=100)              # separated by commas: titles,text,notes,conversations; all when left out
    doc_id: Optional[str] = Field(default=None, max_length=64)
    collection_id: Optional[str] = Field(default=None, max_length=64)
    interactive: Optional[str] = Field(default=None, max_length=20000)      # documents read page by page (ids, commas): what is locked stays hidden
    limit: int = Field(default=5, ge=1, le=50)                              # in each group


class SearchHit(_Response):
    kind: str                      # title | text | note | question | answer
    doc_id: str = ""               # empty: a paper that has not been opened yet
    paper_id: str = ""
    title: str                     # of the document
    snippet: str = ""
    marks: List[Tuple[int, int]] = Field(default_factory=list)              # the words found, in the snippet
    passage: str = ""              # text: the whole paragraph, to find it on the page
    page: Optional[int] = None
    section: str = ""
    at: Optional[float] = None     # notes and conversations: when
    session_id: str = ""
    ref: str = ""                  # the message or note
    locked: bool = False           # on a page the reader has not unlocked: no text


class SearchGroup(_Response):
    kind: str                      # titles | text | notes | conversations
    hits: List[SearchHit]
    more: bool = False


class SearchOut(_Response):
    groups: List[SearchGroup]
    complete: bool = True          # False: documents from before are still being added to the index


class HistoryPointOut(_Response):
    at: float
    kind: str
    concept_id: str
    name: str
    before: float
    after: float


class HistoryOut(_Response):
    points: List[HistoryPointOut]  # oldest first


class ExportOut(_Response):
    filename: str
    markdown: str


class LimitParams(DocIdParams):
    limit: int = Field(default=50, ge=1, le=500)


class ReviewParams(LimitParams, TimeZoneParams):
    pass


class QuizQuestionOut(_Response):
    id: str
    concept_id: str
    concept: str
    question: str
    options: List[str]
    difficulty: float
    kind: str
    doc_id: str = ""
    title: str = ""                # of the document
    page: Optional[int] = None


class QuizOut(_Response):
    questions: List[QuizQuestionOut]


class DiagnosticOut(_Response):
    level: str
    prior: float
    questions: List[QuizQuestionOut]


class AnswerOut(_Response):
    correct: bool
    correct_index: int
    explanation: str = ""
    already_answered: bool = False
    page: Optional[int] = None     # the passage that the question comes from
    passage: str = ""


class Ack(_Response):
    ok: bool = True


# ----------------------------------------------------------------------------- research journey
# An empty text clears a field; a field that is left out does not change.
_Id = Annotated[str, Field(min_length=1, max_length=64)]


class PaperChanges(_Request):
    title: Optional[str] = Field(default=None, max_length=500)
    authors: Optional[str] = Field(default=None, max_length=2000)
    year: Optional[int] = Field(default=None, ge=0, le=3000)
    arxiv_id: Optional[str] = Field(default=None, max_length=40)
    doi: Optional[str] = Field(default=None, max_length=200)
    url: Optional[str] = Field(default=None, max_length=2000, pattern=r"^(https?://\S+)?$")
    pages: Optional[int] = Field(default=None, ge=0, le=100000)
    status: Optional[Status] = None
    depth: Optional[Depth] = None
    priority: Optional[Priority] = None
    deadline: Optional[str] = Field(default=None, max_length=10)       # YYYY-MM-DD


class PaperBody(PaperChanges):
    doc_id: Optional[str] = Field(default=None, max_length=64)         # the title and the length are then read from the document


class DependencyBody(_Request):
    strength: Optional[Strength] = None                                # required, unless said otherwise
    state: Optional[State] = None
    waived: Optional[bool] = None
    reason: Optional[str] = Field(default=None, max_length=2000)


class QueueBody(_Request):
    paper_ids: List[_Id] = Field(min_length=1, max_length=1000)


class CollectionBody(_Request):
    name: str = Field(min_length=1, max_length=200)
    description: str = Field(default="", max_length=5000)
    objective: str = Field(default="", max_length=5000)
    target_date: str = Field(default="", max_length=10)


class CollectionChanges(_Request):
    name: Optional[str] = Field(default=None, max_length=200)
    description: Optional[str] = Field(default=None, max_length=5000)
    objective: Optional[str] = Field(default=None, max_length=5000)
    target_date: Optional[str] = Field(default=None, max_length=10)
    paper_ids: Optional[List[_Id]] = Field(default=None, max_length=1000)     # replaces the papers and their order


class PaperIdParams(_Request):
    paper_id: _Id


class AreaBody(_Request):
    id: str = Field(default="", max_length=64)                         # empty = a new one
    name: str = Field(min_length=1, max_length=200)
    question: str = Field(default="", max_length=1000)
    search: str = Field(default="", max_length=500)


class AreasBody(_Request):
    areas: List[AreaBody] = Field(min_length=1, max_length=30)
    moved: Dict[_Id, _Id] = Field(default_factory=dict)                # an area taken away -> the one its papers get


class GuessedRelationBody(_Request):
    earlier_id: _Id
    relation: str = Field(max_length=20)
    change: str = Field(default="", max_length=120)


class GuessBody(_Request):
    areas: List[_Id] = Field(default_factory=list, max_length=3)
    kind: str = Field(default="", max_length=40)
    idea: str = Field(default="", max_length=5000)
    earlier: List[GuessedRelationBody] = Field(default_factory=list, max_length=20)


class CompareBody(_Request):
    guess: Optional[GuessBody] = None
    skip: bool = False                                                 # go on without a guess
    again: bool = False                                                # read the paper once more


class CompareParams(CompareBody, PaperIdParams):
    pass


class RelationBody(_Request):
    earlier_id: str = Field(default="", max_length=64)                 # a paper of the reader; or ``title``: it is added to the list
    title: str = Field(default="", max_length=500)
    relation: str = Field(max_length=20)
    change: str = Field(default="", max_length=120)
    quote: str = Field(default="", max_length=1000)
    page: int = Field(default=0, ge=0, le=100000)
    source: str = Field(default="user", pattern="^(user|ai)$")


class PlacementBody(_Request):
    areas: List[_Id] = Field(default_factory=list, max_length=3)
    kind: str = Field(default="", max_length=40)
    idea: str = Field(default="", max_length=5000)
    equation: str = Field(default="", max_length=2000)
    relations: List[RelationBody] = Field(default_factory=list, max_length=50)      # all of them: those of before are replaced


class PlacementParams(PlacementBody, PaperIdParams):
    pass


class PaperChangesParams(PaperChanges, PaperIdParams):
    pass


class ReadingTimeBody(_Request):
    seconds: float = Field(gt=0, le=3600)                              # reported every minute or so, not once a day


class ReadingTimeParams(ReadingTimeBody, PaperIdParams):
    pass


class DependencyIdParams(PaperIdParams):
    prerequisite_id: _Id


class DependencyParams(DependencyBody, DependencyIdParams):
    pass


class PaperFilterParams(_Request):
    collection_id: Optional[_Id] = None
    status: Optional[Status] = None


class PaperGraphParams(_Request):
    collection_id: Optional[_Id] = None


class CollectionIdParams(_Request):
    collection_id: _Id


class CollectionChangesParams(CollectionChanges, CollectionIdParams):
    pass


class PaperOut(_Response):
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


class AreaOut(_Response):
    id: str
    name: str
    question: str = ""
    search: str = ""                     # words for counting new papers on arXiv; empty = not followed


class AreaListOut(_Response):
    areas: List[AreaOut] = Field(default_factory=list)


class PaperRelationOut(_Response):
    """What a paper changed about an earlier one. It blocks nothing."""
    paper_id: str
    earlier_id: str
    relation: str                        # improves | replaces | combines | applies | analyses
    change: str = ""
    quote: str = ""
    page: int = 0
    source: str = "user"                 # user | ai


class GuessedRelation(_Response):
    paper_id: str
    relation: str
    change: str = ""


class PlacementGuess(_Response):
    areas: List[str] = Field(default_factory=list)
    kind: str = ""
    idea: str = ""
    earlier: List[GuessedRelation] = Field(default_factory=list)
    skipped: bool = False


class FoundIdea(_Response):
    value: str = ""
    quote: str = ""
    page: int = 0                        # 0 = its quote is not in the paper
    section: str = ""


class FoundEquation(_Response):
    latex: str = ""
    meaning: str = ""
    quote: str = ""
    page: int = 0
    section: str = ""


class EarlierWork(_Response):
    title: str                           # stands in the paper's reference list
    relation: str
    change: str = ""
    quote: str = ""
    page: int = 0
    section: str = ""
    paper_id: str = ""                   # the reader's paper it is; empty = not in the list


class PlacementFound(_Response):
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


class PlacementFinal(_Response):
    areas: List[str] = Field(default_factory=list)
    kind: str = ""
    idea: str = ""
    equation: str = ""
    at: float = 0.0


class PlacementOut(_Response):
    paper_id: str
    state: str                           # none | guessed | found | placed
    guess: Optional[PlacementGuess] = None
    found: Optional[PlacementFound] = None
    final: Optional[PlacementFinal] = None
    relations: List[PaperRelationOut] = Field(default_factory=list)
    abstract: str = ""


class DependencyOut(_Response):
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


class PaperDetail(_Response):
    paper: PaperOut
    prerequisites: List[DependencyOut] = Field(default_factory=list)
    dependents: List[DependencyOut] = Field(default_factory=list)


class PaperGraph(_Response):
    papers: List[PaperOut] = Field(default_factory=list)            # in reading order
    dependencies: List[DependencyOut] = Field(default_factory=list)
    relations: List[PaperRelationOut] = Field(default_factory=list)      # what they changed about each other


class QueueItemOut(_Response):
    paper: PaperOut
    recommended_rank: int                # its place by dependencies, priority and deadline
    read_first: List[str] = Field(default_factory=list)          # prerequisites that stand further down in the queue


class ResearchProgress(_Response):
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


class CollectionOut(_Response):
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


class SuggestedGroup(_Response):
    collection_id: str = ""              # empty = a new collection
    name: str
    paper_ids: List[str] = Field(default_factory=list)           # in reading order


class GroupSuggestions(_Response):
    """Where the papers that are in no collection could go."""
    groups: List[SuggestedGroup] = Field(default_factory=list)
    ungrouped: List[str] = Field(default_factory=list)           # papers that fit nowhere
    title_only: int = 0                  # how many of them were compared by title only


class ReferencesBody(_Request):
    text: str = Field(min_length=1, max_length=5_000_000)              # a BibTeX file
    collection_id: Optional[_Id] = None                                # put its papers there as well
    dry_run: bool = True                                               # only say what would happen


class ReferenceOut(_Response):
    line: int                            # of the file
    state: str                           # new | known (its empty fields are filled) | unreadable
    key: str = ""
    title: str = ""
    authors: str = ""
    year: int = 0
    paper_id: str = ""
    filled: List[str] = Field(default_factory=list)                    # of a known paper
    problem: str = ""


class ReferencesRead(_Response):
    entries: List[ReferenceOut] = Field(default_factory=list)
    saved: bool


class IncompleteReference(_Response):
    paper_id: str
    key: str
    missing: List[str]


class ReferencesOut(_Response):
    filename: str
    text: str
    count: int
    incomplete: List[IncompleteReference] = Field(default_factory=list)      # nothing is made up for them


class PaperList(_Response):
    papers: List[PaperOut] = Field(default_factory=list)


class QueueOut(_Response):
    items: List[QueueItemOut] = Field(default_factory=list)


class CollectionList(_Response):
    collections: List[CollectionOut] = Field(default_factory=list)


# ----------------------------------------------------------------------------- the lab (D09)
class SpecSource(_Response):
    page: Optional[int] = None
    quote: str = ""
    stated: bool = False                                               # the quote was found in the paper
    by_reader: bool = False                                            # the reader set it


class SpecTask(_Response):
    modality: str
    kind: str


class SpecPort(_Response):
    name: str
    description: str
    shape: str
    dtype: str
    source: SpecSource


class SpecBlock(_Response):
    id: str
    name: str
    kind: str
    repeat: int
    after: List[str]
    params: Dict[str, Any]
    description: str
    source: SpecSource


class SpecFact(_Response):
    name: str
    value: str
    source: SpecSource


class SpecResult(_Response):
    metric: str
    value: str
    dataset: str
    model: str
    source: SpecSource


class Spec(_Response):
    title: str
    summary: str
    task: SpecTask
    inputs: List[SpecPort]
    outputs: List[SpecPort]
    blocks: List[SpecBlock]
    training: List[SpecFact]
    datasets: List[SpecFact]
    results: List[SpecResult]
    open_questions: List[str]


class SpecBody(_Request):
    spec: Dict[str, Any]                                               # the whole spec as the reader corrected it


class SpecParams(SpecBody, DocIdParams):
    pass


class BuildModelBody(_Request):
    role: Literal["baseline", "variant"]
    idea: Optional[str] = Field(default=None, max_length=2000)         # a variant: what to try
    based_on: Optional[str] = Field(default=None, max_length=64)       # a variant: the model it changes
    name: Optional[str] = Field(default=None, max_length=100)


class BuildModelParams(BuildModelBody, DocIdParams):
    pass


class LabModelIdParams(DocIdParams):
    model_id: str = Field(min_length=1, max_length=64)


class ExperimentBody(_Request):
    model_ids: List[Annotated[str, Field(min_length=1, max_length=64)]] = Field(min_length=2, max_length=5)
    dataset: str = Field(min_length=1, max_length=500)                 # as Modelwright names it (a dataset id or a path it may read)
    seeds: List[int] = Field(min_length=1, max_length=20)
    data_seed: int = Field(ge=0)                                       # the same validation split for every run
    metric: str = Field(min_length=1, max_length=80)
    settings: Dict[str, Any] = Field(default_factory=dict)             # training settings of Modelwright, the same for every model
    name: Optional[str] = Field(default=None, max_length=120)


class ExperimentParams(ExperimentBody, DocIdParams):
    pass


class ExperimentIdParams(DocIdParams):
    experiment_id: str = Field(min_length=1, max_length=64)


class LabAuth(_Response):
    """Who Modelwright takes Doc Explainer for (the token in the server's environment) and what that may do."""
    ok: bool
    enabled: bool = False
    project: str = ""
    role: str = ""
    can_build: bool = False
    can_train: bool = False
    message: str = ""


class LabStatus(_Response):
    reachable: bool
    url: str
    message: str
    capabilities: Optional[Dict[str, Any]] = None
    auth: Optional[LabAuth] = None


class LabProject(_Response):
    """A Modelwright project the server's token can open (D09 §5a)."""
    id: str
    name: str
    role: str
    can_build: bool
    can_train: bool


class LabProjectList(_Response):
    projects: List[LabProject]


class PaperProject(_Response):
    project: str                                                       # where the paper's new models go
    chosen: bool                                                       # the reader chose it for this paper (else: the last chosen, or the setting)


class PaperProjectBody(_Request):
    project: str = Field(min_length=1, max_length=64)


class PaperProjectParams(PaperProjectBody, DocIdParams):
    pass


class LabModelOut(_Response):
    id: str
    doc_id: str
    graph_id: str
    name: str
    role: str
    idea: str
    based_on: str
    valid: bool
    problems: List[str]
    changes: List[str]
    created_at: float
    project: str                                                       # the Modelwright project it was made in
    open_url: str


class LabModelList(_Response):
    models: List[LabModelOut]


class LabExperimentOut(_Response):
    id: str
    doc_id: str
    remote_id: str
    name: str
    model_ids: List[str]
    created_at: float
    project: str
    status: str


class LabExperimentList(_Response):
    experiments: List[LabExperimentOut]


class LabExperimentDetail(_Response):
    experiment: LabExperimentOut
    result: Dict[str, Any]                                             # Modelwright's result, as it gives it
    reported: List[SpecResult]                                         # what the paper reports


# ----------------------------------------------------------------------------- cards of papers and comparisons (D15)
_Column = Annotated[str, Field(min_length=1, max_length=200)]       # problem, method, data, results, limitations, code, or a question


class CardBody(_Request):
    columns: Optional[List[_Column]] = Field(default=None, max_length=20)      # None = the six of every card
    again: bool = False                  # read again what is there already, except what the reader wrote


class CardParams(DocIdParams, CardBody):
    pass


class CardChanges(_Request):
    changes: Dict[_Column, Optional[Annotated[str, Field(max_length=5000)]]] = Field(max_length=20)    # empty or null: take the reader's text away


class CardChangesParams(DocIdParams, CardChanges):
    pass


class PaperRef(_Request):
    paper_id: str = Field(default="", max_length=100)
    doc_id: str = Field(default="", max_length=100)     # for a document that is not among the reader's papers


class ComparisonBody(_Request):
    name: str = Field(min_length=1, max_length=200)
    papers: List[PaperRef] = Field(min_length=1, max_length=50)
    columns: Optional[List[_Column]] = Field(default=None, max_length=20)
    collection_id: Optional[str] = Field(default=None, max_length=100)


class ComparisonChanges(_Request):
    name: Optional[str] = Field(default=None, max_length=200)
    papers: Optional[List[PaperRef]] = Field(default=None, max_length=50)       # replaces the papers and their order
    columns: Optional[List[_Column]] = Field(default=None, max_length=20)


class ComparisonIdParams(_Request):
    comparison_id: str = Field(max_length=100)


class ComparisonChangesParams(ComparisonIdParams, ComparisonChanges):
    pass


class ComparisonExportParams(ComparisonIdParams):
    format: Literal["md", "csv"] = "md"


class CellEntry(_Response):
    value: str
    state: str                           # stated | unconfirmed (its quote is not in the paper) | by_reader
    quote: str = ""
    page: int = 0                        # 0 = no place
    section: str = ""
    passage: str = ""


class CellOut(_Response):
    state: str                           # stated | unconfirmed | not_stated (an answer) | by_reader | unread (nobody has looked yet)
    entries: List[CellEntry] = Field(default_factory=list)
    outdated: bool = False               # read with an older prompt
    model: str = ""
    at: float = 0.0


class CardOut(_Response):
    doc_id: str
    cells: Dict[str, CellOut]            # by column; a column that is not there has not been read


class ComparisonInfo(_Response):
    id: str
    name: str
    collection_id: str = ""
    papers: int
    created_at: float
    updated_at: float


class ComparisonList(_Response):
    comparisons: List[ComparisonInfo]


class ComparisonRow(_Response):
    doc_id: str = ""
    paper_id: str = ""
    title: str
    state: str                           # ready | not_opened | deleted
    cells: Dict[str, CellOut] = Field(default_factory=dict)


class MissingCells(_Response):
    doc_id: str
    columns: List[str]


class ComparisonOut(ComparisonInfo):
    columns: List[str]
    rows: List[ComparisonRow]
    missing: List[MissingCells]          # to read: one request to the model for each
    request_cost: Optional[float] = None     # what one has cost lately, in US dollars; None = not known


class ComparisonFile(_Response):
    filename: str
    text: str


# ----------------------------------------------------------------------------- drafts of a literature review (D16)
class SectionFrame(_Request):
    id: str = Field(default="", max_length=64)          # of a section that is there; it keeps its text
    title: str = Field(min_length=1, max_length=200)
    point: str = Field(default="", max_length=1000)
    papers: List[_Id] = Field(default_factory=list, max_length=100)


class LiteratureReviewBody(_Request):
    name: str = Field(min_length=1, max_length=200)
    paper_ids: List[_Id] = Field(min_length=1, max_length=100)
    collection_id: Optional[_Id] = None
    question: str = Field(default="", max_length=1000)
    language: _Language = ""                             # "" = that of the question
    words: int = Field(default=WORDS, ge=200, le=10_000)


class LiteratureReviewChanges(_Request):
    name: Optional[str] = Field(default=None, max_length=200)
    paper_ids: Optional[List[_Id]] = Field(default=None, max_length=100)
    question: Optional[str] = Field(default=None, max_length=1000)
    language: Optional[_Language] = None
    words: Optional[int] = Field(default=None, ge=200, le=10_000)
    sections: Optional[List[SectionFrame]] = Field(default=None, max_length=MAX_SECTIONS)       # replaces the outline and its order


class LiteratureReviewIdParams(_Request):
    review_id: str = Field(max_length=64)


class LiteratureReviewChangesParams(LiteratureReviewIdParams, LiteratureReviewChanges):
    pass


class OutlineBody(_Request):
    replace: bool = False                # also if sections have a text, which is lost then


class OutlineParams(LiteratureReviewIdParams, OutlineBody):
    pass


class OwnWords(_Request):
    """A highlight, or a note on the page. Used for the one request and not stored."""
    doc_id: _Id
    text: str = Field(default="", max_length=5000)
    note: str = Field(default="", max_length=5000)
    page: int = Field(default=0, ge=0)


class WriteBody(_Request):
    use_notes: bool = False              # the notes in the conversations about these papers
    own: List[OwnWords] = Field(default_factory=list, max_length=500)


class WriteParams(LiteratureReviewIdParams, WriteBody):
    section_id: str = Field(max_length=64)


class SectionText(_Request):
    text: Optional[str] = Field(default=None, max_length=40_000)        # with [[1]] for the first source
    take_new: Optional[bool] = None      # of two texts: the new one, or the one that was there
    seen: List[Annotated[str, Field(max_length=32)]] = Field(default_factory=list, max_length=200)


class SectionTextParams(LiteratureReviewIdParams, SectionText):
    section_id: str = Field(max_length=64)


class LiteratureReviewExportParams(LiteratureReviewIdParams):
    format: Literal["md", "tex"] = "md"
    name: str = Field(default="", max_length=200)


class ReviewSource(_Response):
    paper_id: str
    doc_id: str = ""
    label: str                           # "Vaswani et al. 2017"
    kind: str                            # paper | note | highlight (these two are the reader's own; their words are not kept)
    quote: str = ""
    page: int = 0
    section: str = ""
    passage: str = ""


class ReviewMark(_Response):
    id: str
    start: int
    end: int
    kind: str                            # no_source | number (not in the sources of the sentence)
    detail: str = ""
    seen: bool = False


class ReviewSection(_Response):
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


class ReviewPaper(_Response):
    paper_id: str
    title: str
    label: str
    doc_id: str = ""
    state: str                           # read | unread | not_opened | deleted
    notes: int = 0                       # in the conversations about it


class NotUsed(_Response):
    paper_id: str
    reason: str = ""


class LiteratureReviewInfo(_Response):
    id: str
    name: str
    collection_id: str = ""
    created_at: float
    updated_at: float


class LiteratureReviewList(_Response):
    reviews: List[LiteratureReviewInfo]


class LiteratureReviewOut(LiteratureReviewInfo):
    question: str = ""
    language: str = ""
    words: int
    papers: List[ReviewPaper]
    sections: List[ReviewSection]
    not_used: List[NotUsed]
    request_cost: Optional[float] = None


class LiteratureReviewFile(_Response):
    filename: str
    text: str
    bib_filename: str
    bib: str
    open_marks: int                      # sentences the reader has not looked at; they carry a remark in the file
    incomplete: List[IncompleteReference] = Field(default_factory=list)


# ---------------------------------------------------------------------------------------------- the news (D22)
_Day = Annotated[str, Field(pattern=r"^\d{4}-\d{2}-\d{2}$")]
_Every = Literal["week", "half"]


class NewsPaperBody(_Request):
    arxiv_id: str = Field(min_length=1, max_length=40)
    title: str = Field(min_length=1, max_length=500)
    abstract: str = Field(default="", max_length=10_000)
    votes: int = Field(default=0, ge=0)
    comments: int = Field(default=0, ge=0)


class NewsCountBody(_Request):
    """New papers of an area; None = arXiv did not answer."""
    area_id: _Id
    new: Optional[int] = Field(default=None, ge=0)
    before: Optional[int] = Field(default=None, ge=0)      # on the same days of the four weeks before, together


class NewsBody(_Request):
    """What the app found out about a period that is due."""
    start: _Day
    end: _Day
    every: _Every = "week"
    papers: Optional[List[NewsPaperBody]] = Field(default=None, max_length=1000)        # None = Hugging Face did not answer
    counts: List[NewsCountBody] = Field(default_factory=list, max_length=30)
    language: _Language = ""
    time_zone: Optional[str] = Field(default=None, max_length=64)


class NewsSummaryBody(_Request):
    language: _Language = ""
    time_zone: Optional[str] = Field(default=None, max_length=64)


class NewsChanges(_Request):
    read: bool


class NewsParams(_Request):
    every: _Every = "week"
    time_zone: Optional[str] = Field(default=None, max_length=64)


class NewsIdParams(_Request):
    issue_id: _Id


class NewsSummaryParams(NewsSummaryBody, NewsIdParams):
    pass


class NewsChangesParams(NewsChanges, NewsIdParams):
    pass


class NewsPaper(_Response):
    arxiv_id: str
    title: str
    abstract: str = ""
    votes: int = 0
    comments: int = 0
    why: str = ""                        # what it does, by the model; "" = not written
    paper_id: str = ""                   # the reader has it already
    near_title: str = ""                 # the paper of the reader it is close to


class NewsGrowth(_Response):
    area_id: str
    name: str
    new: Optional[int] = None
    usual: Optional[int] = None          # on the same days of an average week of the four before
    trend: str = ""                      # more | fewer | same; "" = cannot be said


class NewsSentence(_Response):
    text: str
    papers: List[str]                    # arXiv ids


class NewsWeek(_Response):
    minutes: int = 0
    finished: List[str] = Field(default_factory=list)
    placed: int = 0


class NewsIssueOut(_Response):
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


class NewsArea(_Response):
    id: str
    name: str
    search: str


class NewsDays(_Response):
    start: str
    end: str


class NewsDue(NewsDays):
    """What to ask the public services for."""
    days: List[str]
    before: List[NewsDays]
    areas: List[NewsArea]


class NewsNext(_Response):
    id: str
    title: str


class NewsOut(_Response):
    issues: List[NewsIssueOut]           # newest first
    unread: int
    due: Optional[NewsDue] = None
    next_paper: Optional[NewsNext] = None                  # of the reading queue
