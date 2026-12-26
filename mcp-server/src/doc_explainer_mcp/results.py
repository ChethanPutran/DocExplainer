"""What the tools return. Always an object, with a schema, and never too large for the client."""
from __future__ import annotations

import json
from typing import List, Literal, Optional, Tuple, TypeVar

from pydantic import BaseModel, Field

MAX_RESULT_BYTES = 48_000       # the promise is 50 KB; the rest is room for the envelope
MAX_TEXT_BYTES = 24_000         # one answer or summary
MAX_PASSAGE_BYTES = 1_500


class DocumentItem(BaseModel):
    doc_id: str
    title: str
    pages: int = Field(description="0 if not known")
    ready: bool = Field(description="false: only the first pages_processed pages can be searched")
    pages_processed: int


class DocumentList(BaseModel):
    documents: List[DocumentItem]
    count: int = Field(description="How many match, also when the list was cut")
    truncated: bool = False


class DocumentDetail(DocumentItem):
    filename: str
    size_bytes: int
    uploaded_at: str
    sections: int
    concepts: int
    knowledge_graph: str = Field(description="ready, partial, failed or none; quizzes and the learning status need it")


class OutlineSection(BaseModel):
    section_id: int
    title: str
    page: int
    page_end: int
    depth: int = Field(description="1 = top level")


class Outline(BaseModel):
    doc_id: str
    title: str
    pages: int
    sections: List[OutlineSection]
    count: int
    truncated: bool = False


class JobItem(BaseModel):
    job_id: str
    state: str = Field(description="queued, running, paused, succeeded, failed or cancelled")
    filename: str
    progress_percent: int
    stage: str
    created_at: str
    finished_at: Optional[str] = None
    queue_position: Optional[int] = None
    doc_id: Optional[str] = Field(default=None, description="Set when the job succeeded")
    error: Optional[str] = None


class JobList(BaseModel):
    jobs: List[JobItem]
    count: int
    truncated: bool = False


class ReadingPosition(BaseModel):
    section_id: int
    title: str
    page: int


class ConceptKnown(BaseModel):
    name: str
    known: float = Field(description="Probability from 0 to 1 that the reader knows it")
    evidence: int = Field(description="Observations behind it; 0 = only a starting guess")


class ReviewConcept(BaseModel):
    name: str
    remembered: float = Field(description="Probability from 0 to 1 that it is still remembered")
    due: bool
    last_seen: str = Field(description="UTC")


class LearningStatus(BaseModel):
    doc_id: str
    title: str
    level: str
    reading_position: Optional[ReadingPosition] = None
    concepts: List[ConceptKnown] = Field(description="The most important concepts so far, best known first")
    review: List[ReviewConcept] = Field(description="Most forgotten first")
    count: int = Field(description="How many concepts there are, also when the list was cut")
    truncated: bool = False
    note: Optional[str] = None


class Citation(BaseModel):
    page: Optional[int] = None
    section: str
    passage: str
    position: int = Field(description="The statement it supports ends at this character of the answer")


class QuizItem(BaseModel):
    question_id: str
    concept: str
    question: str
    options: List[str]
    difficulty: float


class _ModelResult(BaseModel):
    """Finished, or only ``status`` and ``answer_id`` while the model is still writing."""
    status: Literal["done", "running"]
    answer_id: Optional[str] = Field(default=None, description="While running: pass it to get_answer")
    doc_id: Optional[str] = None
    note: Optional[str] = Field(default=None, description="What the reader should know about how this was made")
    truncated: Optional[bool] = Field(default=None, description="true: this result was shortened")


class AskResult(_ModelResult):
    answer: Optional[str] = None
    citations: Optional[List[Citation]] = None
    searched: Optional[str] = Field(default=None, description="Which part of the document was used")


class SummaryResult(_ModelResult):
    section_id: Optional[int] = None
    section_title: Optional[str] = None
    page: Optional[int] = None
    page_end: Optional[int] = None
    summary: Optional[str] = None
    section_cut: Optional[bool] = Field(default=None, description="true: only the beginning of the section was summarized")
    characters_read: Optional[int] = None
    characters_total: Optional[int] = None


class QuizResult(_ModelResult):
    questions: Optional[List[QuizItem]] = None
    covers: Optional[str] = Field(default=None, description="Which part of the document the questions are about")


class StoredAnswer(AskResult, SummaryResult, QuizResult):
    """The fields of the tool that started it; the others are left out."""
    tool: Optional[str] = Field(default=None, description="ask_document, summarize_section or make_quiz")


R = TypeVar("R", bound=BaseModel)


def compact(model: BaseModel) -> dict:
    return model.model_dump(mode="json", exclude_none=True)


def size_of(value: object) -> int:
    """Bytes of the JSON with escaped characters, the longest form a client may measure."""
    return len(json.dumps(value))


def cut(text: str, limit: int) -> Tuple[str, bool]:
    """``text`` within ``limit`` bytes of JSON, and whether something is missing."""
    if size_of(text) <= limit:
        return text, False
    low, high = 0, min(len(text), limit)
    while low < high:                                   # the longest beginning that fits
        middle = (low + high + 1) // 2
        low, high = (middle, high) if size_of(text[:middle] + "…") <= limit else (low, middle - 1)
    return text[:low].rstrip() + "…", True


def fit(result: R, *lists: str) -> R:
    """Shorten the named lists from the end, the longest first, until the result is small enough."""
    while size_of(compact(result)) > MAX_RESULT_BYTES:
        name = max(lists, key=lambda n: size_of([i.model_dump(mode="json") for i in getattr(result, n) or []]))
        items = getattr(result, name)
        if not items:
            break
        result = result.model_copy(update={name: items[:len(items) * 9 // 10], "truncated": True})
    return result
