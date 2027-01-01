"""System: the composition root. It builds every store and service from one config and exposes the operations.

This is the only place that knows about all the core packages. Each of them depends on interfaces, never on
another; here the real implementations are chosen and connected.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from ..core.chat import ChatService, SqliteChatStore
from ..core.llm.factories.llm_factory import LLMFactory
from ..core.common.ports import Embedder, JsonLLM
from ..core.common.structure import DocumentStructure
from ..core.indexing import (ChromaVectorIndex, Indexer, JsonContentStore, OnnxEmbedder, SentenceTransformerEmbedder, SqliteStructureStore)
from ..core.knowledge import (Canonicalizer, ConceptExtractor, KnowledgeView, SqliteKnowledgeStore, TemporalKnowledgeBuilder)
from ..core.learner import LearnerTracker, SqliteLearnerStore
from ..core.lab import LabService, ModelStudio, SqliteLabStore
from ..core.news import NewsService, SqliteNewsStore
from ..core.research import PlacementService, References, ResearchService, SqliteResearchStore
from ..core.usage import UsageLedger
from ..core.search import SqliteSearchStore
from ..core.synthesis import CardService, ReviewService, SqliteReviewStore, SqliteSynthesisStore
from ..core.tutor import LibraryTutor, QuizService, RegionExplainer, SqliteQuizStore, SqliteRegionStore, TutorService
from .adapters import DocumentSummary, KnowledgeAdapter, LearnerAdapter, LearnerFollowsNames, NewsReader, PaperTextAdapter, StoreGraph, StructureLoader
from .ingestion import IngestionPipeline, IngestReport
from .llm_client import LLMJsonClient
from .review import ReviewPlanner
from .embedders import CurrentVectors, SwitchableEmbedder
from .ocr_online import ScannedPages, VisionPageReader
from ..core.document.parsers import default_registry
from .same_concepts import SameConcepts
from .search import SearchFeeder


@dataclass
class SystemConfig:
    data_dir: Path
    # No defaults for the model settings: they come from config/defaults/*.yaml via api.factory. They are only
    # needed when the System builds its own LLM / embedder (tests inject fakes instead).
    llm_provider: Optional[str] = None
    llm_model: Optional[str] = None
    llm_kwargs: Dict[str, Any] = field(default_factory=dict)     # temperature, api key, base url, rate limits, ...
    llm_vision_model: Optional[str] = None                       # for pictures; None or llm_model = the same one
    llm_missing: str = ""                                        # the key is missing: no model, each call says this (D29)
    embedding_model: Optional[str] = None
    embedding_check_for_updates: Optional[bool] = None
    embedding_engine: Optional[str] = None                         # onnx | torch
    # online embeddings (D27): builds the embedder with the usage ledger; None = the local engine above. Built by the API layer, which knows
    # the provider table and the key.
    online_embedder: Optional[Callable[[UsageLedger], Embedder]] = None
    ocr_where: Optional[str] = None                              # scanned pages: online = the vision model; None = on this computer
    knowledge_enabled: bool = True
    # The lab's settings (``config.backend.LabConfig``); None = the packaged defaults. Not imported here: importing the configuration
    # loads .env, which must not happen before the server has read its own settings (ISS-0004, ISS-0054).
    lab: Optional[Any] = None
    synthesis: Optional[Any] = None                              # ``config.backend.SynthesisConfig``; None = the packaged defaults
    research: Optional[Any] = None                               # ``config.backend.ResearchConfig``; None = the packaged defaults
    learner: Optional[Any] = None                                # ``config.backend.LearnerConfig``; None = the packaged defaults
    review: Optional[Any] = None                                 # ``config.backend.ReviewConfig``; None = the packaged defaults


ENGINES = {"onnx": OnnxEmbedder, "torch": SentenceTransformerEmbedder}


def make_embedder(config: SystemConfig) -> Embedder:
    """The configured engine; an unknown name is an error, never a quiet choice of another engine."""
    engine = (config.embedding_engine or "").strip().lower()
    if engine not in ENGINES:
        raise ValueError(f"embeddings.engine is {config.embedding_engine!r}; use one of: {', '.join(ENGINES)}")
    return ENGINES[engine](config.embedding_model, check_for_updates=bool(config.embedding_check_for_updates))


class System:
    def __init__(self, config: SystemConfig, llm: Optional[JsonLLM] = None, embedder: Optional[Embedder] = None,
                 studio: Optional[ModelStudio] = None):
        d = Path(config.data_dir)
        d.mkdir(parents=True, exist_ok=True)
        self.config = config
        if embedder is None and not config.embedding_model:
            raise ValueError("SystemConfig.embedding_model is required when no embedder is given")
        if llm is None and not (config.llm_provider and config.llm_model):
            raise ValueError("SystemConfig.llm_provider and llm_model are required when no llm is given")
        self.usage = UsageLedger(d / "usage.db")
        if embedder is None:
            embedder = config.online_embedder(self.usage) if config.online_embedder else make_embedder(config)
        self.embedder = SwitchableEmbedder(embedder)
        def create(model):
            kwargs = dict(config.llm_kwargs)
            if model != config.llm_model:               # the level was chosen for the main model; another may refuse it
                kwargs.pop("reasoning_level", None)
            return LLMFactory.create(config.llm_provider, instance_name="system", model_name=model, **kwargs)

        seeing = config.llm_vision_model
        if llm is None and config.llm_missing:
            llm = LLMJsonClient(None, usage=self.usage, missing=config.llm_missing)
        self.llm = llm or LLMJsonClient(create(config.llm_model),
                                        create(seeing) if seeing and seeing != config.llm_model else None, usage=self.usage)
        # storage
        self.vectors = CurrentVectors(ChromaVectorIndex(d / "vectors"), self.embedder)
        self.structure_store = SqliteStructureStore(d / "structure.db")
        self.content_store = JsonContentStore(d / "content")
        self.knowledge_store = SqliteKnowledgeStore(d / "knowledge.db")
        self.learner_store = SqliteLearnerStore(d / "learner.db")
        self.quiz_store = SqliteQuizStore(d / "quiz.db")
        self.chat_store = SqliteChatStore(d / "chat.db")
        self.research_store = SqliteResearchStore(d / "research.db")
        self.lab_store = SqliteLabStore(d / "lab.db")
        self.search = SearchFeeder(SqliteSearchStore(d / "search.db"))
        self.search.watch(self.content_store, self.chat_store)
        # services
        self.indexer = Indexer(self.embedder, self.vectors, self.structure_store, self.content_store)
        self.knowledge_builder = TemporalKnowledgeBuilder(ConceptExtractor(self.llm), Canonicalizer(self.embedder), self.knowledge_store,
                                                          watcher=LearnerFollowsNames(self.learner_store, self.quiz_store))
        self.scanned = ScannedPages(config.ocr_where or "local", VisionPageReader(self.llm))
        self.ingestion = IngestionPipeline(self.indexer, self.knowledge_builder if config.knowledge_enabled else None,
                                           registry=default_registry(self.scanned))
        self.view = KnowledgeView(self.knowledge_store)
        self.graph = StoreGraph(self.knowledge_store)
        learner = config.learner
        if learner is None:
            from ..config.backend import LearnerConfig
            learner = LearnerConfig()
        self.same = SameConcepts(self.knowledge_store, self.learner_store, self.embedder)
        self.tracker = LearnerTracker(self.learner_store, self.graph, same=self.same if learner.carry_over else None)
        self.structures = StructureLoader(self.content_store)
        review = config.review
        if review is None:
            from ..config.backend import ReviewConfig
            review = ReviewConfig()
        self.reviews = ReviewPlanner(self.knowledge_store, self.tracker, self.structures, review.daily_limit)
        self.knowledge = KnowledgeAdapter(self.view)
        self.learner = LearnerAdapter(self.tracker)
        self.tutor = TutorService(self.llm, self.embedder, self.vectors, self.knowledge, self.learner, self.structures)
        self.quiz = QuizService(self.llm, self.embedder, self.vectors, self.knowledge, self.learner, self.quiz_store)
        self.chat = ChatService(self.chat_store, self.llm)
        self.summaries = DocumentSummary(self.content_store)
        self.library_tutor = LibraryTutor(self.llm, self.embedder, self.vectors, self.knowledge, self.learner, self.structures, self.summaries)
        self.region_store = SqliteRegionStore(d / "regions.db")
        self.regions = RegionExplainer(self.llm, self.embedder, self.vectors, self.structures, self.region_store)
        self.research = ResearchService(self.research_store, embedder=self.embedder, summary_of=self.summaries)
        self.references = References(self.research)
        placing = config.research
        if placing is None:
            from ..config.backend import ResearchConfig
            placing = ResearchConfig()
        self.papers = PaperTextAdapter(self.structures)
        self.placements = PlacementService(self.research, self.llm, self.papers, areas=placing.areas,
                                           max_paper_chars=placing.max_paper_chars, max_reference_chars=placing.max_reference_chars)
        self.news = NewsService(SqliteNewsStore(d / "news.db"), self.llm, self.embedder, NewsReader(self.research, self.placements, self.summaries))
        self.embedder.on_switch(self.same.forget_vectors)          # vectors of two embedders are never compared
        self.embedder.on_switch(self.research.forget_vectors)
        self.studio = studio            # Modelwright; None = not set up (the lab then says so)
        lab = config.lab
        if lab is None:
            from ..config.backend import LabConfig
            lab = LabConfig()
        self.lab = LabService(self.lab_store, self.llm, PaperTextAdapter(self.structures), studio,
                              max_paper_chars=lab.max_paper_chars, repair_rounds=lab.repair_rounds)

        synthesis = config.synthesis
        if synthesis is None:
            from ..config.backend import SynthesisConfig
            synthesis = SynthesisConfig()
        synthesis_store = SqliteSynthesisStore(d / "synthesis.db")
        self.drafts = ReviewService(SqliteReviewStore(synthesis_store), self.llm)
        self.cards = CardService(synthesis_store, self.llm, PaperTextAdapter(self.structures),
                                 max_paper_chars=synthesis.max_paper_chars)

    # ------------------------------------------------------------------ the language model
    def try_llm(self, wrapper, image: Optional[str] = None) -> None:
        """One tiny request to a model not yet in use; raises if it does not answer."""
        "".join(LLMJsonClient(wrapper, usage=self.usage).stream_text("You are checking a connection.", "Reply with the word OK.", image=image))

    def use_llm(self, wrapper, vision=None) -> None:
        self.llm.use(wrapper, vision)

    # ------------------------------------------------------------------ documents
    def supported_extensions(self) -> List[str]:
        return self.ingestion.supported_extensions()

    def ingest(self, path, doc_id: str, build_knowledge: bool = True, progress=None,
               up_to_page: Optional[int] = None, after_page: int = 0) -> IngestReport:
        self.structures.forget(doc_id)
        self.summaries.forget(doc_id)
        return self.ingestion.run(path, doc_id, build_knowledge, progress, up_to_page, after_page)

    def remove(self, doc_id: str) -> None:
        self.ingestion.remove(doc_id)
        self.structures.forget(doc_id)
        self.summaries.forget(doc_id)
        self.chat.forget_document(doc_id)
        self.research.forget_document(doc_id)
        self.lab.forget_document(doc_id)
        self.cards.forget_document(doc_id)
        self.learner_store.delete_document(doc_id)
        self.quiz_store.delete_document(doc_id)
        self.region_store.delete_document(doc_id)

    def structure(self, doc_id: str) -> DocumentStructure:
        return self.structures.load(doc_id)

    def section_at(self, doc_id: str, page: int) -> int:
        """Reading-order ordinal of the section that holds ``page`` (what the API calls a section id)."""
        section = self.structure(doc_id).section_at_page(page)
        return section.ordinal if section is not None else 0


def build_system(config: SystemConfig, llm: Optional[JsonLLM] = None, embedder: Optional[Embedder] = None,
                 studio: Optional[ModelStudio] = None) -> System:
    return System(config, llm=llm, embedder=embedder, studio=studio)
