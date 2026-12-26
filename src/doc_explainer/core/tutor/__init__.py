"""Answer questions at the reader's position, pitched to what they know; quiz them; learn from both."""
from .across import InScope, LibraryAnswer, LibraryTutor, NothingToSearch
from .policy import AdaptationPlan, FocusConcept, plan_adaptation, with_level
from .ports import KnowledgeReader, LearnerPort, SectionConcepts, StructureSource
from .quiz import QuizQuestion, QuizResult, QuizService
from .quiz_store import SqliteQuizStore
from .regions import RegionExplainer, SqliteRegionStore
from .tutor import Answer, TutorService

__all__ = ["TutorService", "Answer", "QuizService", "QuizQuestion", "QuizResult", "SqliteQuizStore", "plan_adaptation",
           "AdaptationPlan", "FocusConcept", "InScope", "LibraryAnswer", "LibraryTutor", "NothingToSearch", "RegionExplainer", "SqliteRegionStore", "KnowledgeReader", "LearnerPort", "SectionConcepts", "StructureSource"]
