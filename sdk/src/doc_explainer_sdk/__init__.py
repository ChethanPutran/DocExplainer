"""Doc Explainer SDK: a typed client for the Doc Explainer service (REST or JSON-RPC)."""
from importlib.metadata import PackageNotFoundError as _NotInstalled, version as _package_version
from .client import AsyncDocExplainerClient, DocExplainerClient
from .errors import (AuthenticationError, DocExplainerError, InvalidRequestError, JobCancelledError, JobTimeoutError,
                     NotFoundError, ProcessingError, ProtocolError, ServerBusyError, ServerError,
                     ServerUnavailableError)
from .models import (AnswerResult, Belief, ChatResult, Citation, Collection, Coverage, Dependency, GroupSuggestions, SuggestedGroup, UsageReport, LlmModel, Paper, PaperDetail, PaperGraph, QueueItem, ResearchProgress, Export, HistoryPoint, DailyReview, DueItem, ReviewExport, ReviewItem, SearchGroup, SearchHit, SearchResults, Term, TermPlace, LiteratureReview, LiteratureReviewFile, LiteratureReviewInfo, ReferencesFile, ReferencesRead, Region, RegionExplanation, Card, Cell, Comparison, ComparisonInfo, ConceptInfo, ConceptResult, Context, Diagnostic, Document, Explanation,
                     ExplanationDepth, ExplanationLevel, ExplanationResult, ExplanationStyle, GrowthPoint, Health, Job,
                     JobError, Knowledge, Learner, Message, Note, QuizQuestion, Relation, Resource, Section, SectionDependency,
                     SectionKnowledge, SectionText, Session, SessionDetail, StreamEvent, Structure)

__all__ = [
    "DocExplainerClient", "AsyncDocExplainerClient",
    "DocExplainerError", "ServerUnavailableError", "ServerBusyError", "JobTimeoutError", "AuthenticationError", "NotFoundError",
    "InvalidRequestError", "ProcessingError", "ServerError", "ProtocolError",
    "Document", "Explanation", "ExplanationResult", "ExplanationStyle", "ExplanationLevel",
    "ExplanationDepth", "Job", "JobError", "Context", "ConceptResult", "Health", "Resource", "Structure",
    "Section", "ConceptInfo", "Relation", "Knowledge", "SectionKnowledge", "SectionText", "SectionDependency", "GrowthPoint", "Learner",
    "Belief", "Export", "HistoryPoint", "DailyReview", "DueItem", "ReviewExport", "ReviewItem", "SearchGroup", "SearchHit", "SearchResults", "Term", "TermPlace", "LiteratureReview", "LiteratureReviewFile", "LiteratureReviewInfo", "ReferencesFile", "ReferencesRead", "Region", "RegionExplanation", "Card", "Cell", "Comparison", "ComparisonInfo", "QuizQuestion", "Diagnostic", "AnswerResult", "ChatResult", "Citation", "Coverage", "Session", "SessionDetail", "Message", "Note",
    "StreamEvent", "JobCancelledError", "LlmModel", "UsageReport",
    "Paper", "PaperDetail", "PaperGraph", "Dependency", "QueueItem", "Collection", "GroupSuggestions", "SuggestedGroup", "ResearchProgress",
]
try:
    __version__ = _package_version("doc-explainer-sdk")
except _NotInstalled:       # run from a source tree that was never installed
    __version__ = "unknown"
