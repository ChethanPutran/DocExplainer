"""LibraryTutor: one question to several documents, with a source in each (docs/design/d11-ask-across-documents.md).

It answers from the documents it is given and nothing else: which ones those are, whose they are and how far each may be read is decided by the
caller. Finding the passages is local; the answer is one model call. Nothing about the reader is recorded."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterator, List, Optional, Sequence, Tuple

from ..common.dataclasses import ExplanationStyle
from ..common.enums import ExplanationDepth, ExplanationLevel
from ..common.explanation import Explanation, ExplanationMetadata
from ..common.language import OF_ANSWERS, is_foreign
from ..common.learner import LEVEL_PRIORS
from ..common.ports import Embedder, Hit, TextLLM, VectorIndex
from ..common.structure import NodeKind
from . import prompts
from .citations import Citation, Sources
from .policy import AdaptationPlan, FocusConcept, plan_adaptation, with_level
from .ports import KnowledgeReader, LearnerPort, StructureSource
from .translate import for_search, vocabulary_of
from .written import SHORT_QUESTION, Written

PER_DOCUMENT, PASSAGES, MAX_CHARS = 4, 12, 12_000
FEW = 6                         # up to so many documents, each one is heard and introduced with its abstract
MAX_NAMED = 40                  # titles of documents without a passage in the prompt


class NothingToSearch(ValueError):
    """There is no text to answer from, so the model was not asked."""


@dataclass(frozen=True)
class InScope:
    """A document the question is put to."""
    doc_id: str
    title: str
    byline: str = ""                    # authors, year
    upto: Optional[int] = None          # nothing after this reading position; None = all that is processed
    part: str = ""                      # which part can be searched, in words; "" = all of it


@dataclass
class LibraryAnswer:
    text: str
    explanation: Explanation
    plan: AdaptationPlan
    used: List[str]                     # the documents that have a passage in the prompt
    citations: List[Citation] = field(default_factory=list)


def find_passages(vectors: VectorIndex, vector: Sequence[float], documents: Sequence[InScope]) -> List[Tuple[InScope, Hit]]:
    """The passages closest to the question, best first. The scores of all documents can be compared: same model, same measure."""
    found = [(d, h) for d in documents for h in vectors.search(d.doc_id, vector, k=PER_DOCUMENT, max_ordinal=d.upto)]
    found.sort(key=lambda x: -x[1].score)
    first: List[Tuple[InScope, Hit]] = []
    if len(documents) <= FEW:           # else "how do these three differ?" is answered from the one that uses the words of the question
        heard = set()
        for d, h in found:
            if d.doc_id not in heard:
                heard.add(d.doc_id)
                first.append((d, h))
    chosen, size = [], 0
    for d, h in first + [x for x in found if x not in first]:
        length = len(h.chunk.text.strip())
        if len(chosen) < PASSAGES and (len(chosen) < len(first) or size + length <= MAX_CHARS):
            chosen.append((d, h))
            size += length
    return sorted(chosen, key=lambda x: -x[1].score)


class LibraryTutor:
    def __init__(self, llm: TextLLM, embedder: Embedder, vectors: VectorIndex, knowledge: KnowledgeReader, learner: LearnerPort,
                 structures: StructureSource, about: Callable[[str], str] = lambda doc_id: "", clock=time.time):
        self.llm, self.embedder, self.vectors, self.knowledge = llm, embedder, vectors, knowledge
        self.learner, self.structures, self.about, self.clock = learner, structures, about, clock

    def stream(self, user_id: str, question: str, documents: Sequence[InScope], level: Optional[str] = None, background: str = "",
               visualize: bool = False, history: Sequence[Tuple[str, str]] = (),
               missing: Sequence[str] = (), language: str = "") -> Iterator[Tuple[str, object]]:
        """The events of ``TutorService.stream``; "done" brings a ``LibraryAnswer``. ``missing``: titles that belong to what the reader asks about
        but cannot be searched, so that the model does not speak about them from memory."""
        yield ("status", "searching")
        asked = [t for role, t in history if role == "user"]
        before = asked[-1] if asked and len(question.split()) < SHORT_QUESTION else ""
        search = None
        if language and documents:                                          # (a few of them show in which language the library is)
            shown = [self.structures.load(d.doc_id) for d in documents[:FEW]]
            sample = next((n.text for s in shown for n in s.nodes if n.kind is NodeKind.PARAGRAPH and n.text), "")
            search = for_search(self.llm, question, before, vocabulary_of(shown), documents[0].title, sample)
        query = search or (f"{before}\n{question}" if before else question)
        found = find_passages(self.vectors, self.embedder.embed([query])[0], documents) if documents else []
        if not found:
            raise NothingToSearch("There is no text to answer from in these documents.")
        sources, blocks = Sources(), []
        by_document: Dict[str, List[Hit]] = {}
        for d, h in found:
            by_document.setdefault(d.doc_id, []).append(h)
        named = {d.doc_id: d for d in documents}
        for doc_id, hits in by_document.items():
            d = named[doc_id]
            about = " ".join(self.about(doc_id).split()) if len(documents) <= FEW else ""
            blocks.append(f'FROM "{d.title}"{f" ({d.byline})" if d.byline else ""}{f" [SEARCHED ONLY IN PART: {d.part}]" if d.part else ""}:\n' + (f"What it is about: {about}\n" if about else "")
                          + "\n" + sources.number_hits(hits, 2 * MAX_CHARS, self.structures.load(doc_id), doc_id, d.title))
        silent = [d.title for d in documents if d.doc_id not in by_document]
        plan = self._plan(user_id, search or question, [named[d] for d in by_document], level)
        plan.background = " ".join(background.split())
        system, user = prompts.library_prompt(plan, question, blocks, silent[:MAX_NAMED], list(missing)[:MAX_NAMED], history,
                                              [(d.title, d.part) for d in documents if d.part and d.doc_id not in by_document][:MAX_NAMED], any(d.part for d in documents))
        yield ("status", "thinking")
        started, written = self.clock(), Written(self.llm, system, user + (prompts.VISUAL if visualize else "") + prompts.in_language(language))
        yield from written.events()
        yield ("status", "finishing")
        explanation = Explanation(
            explanation=written.text,
            style=ExplanationStyle(level=ExplanationLevel(plan.level), depth=ExplanationDepth(plan.depth), description=f"{plan.level} reader."),
            context_used={"mode": "library", "documents": list(by_document),
                          "sources": [{"doc_id": d.doc_id, "page": h.chunk.page, "section": h.chunk.section_path} for d, h in found]},
            known_concepts_used=[], unknown_concepts_explained=[], follow_up_questions=written.follow_ups[:3], suggested_resources=[],
            metadata=ExplanationMetadata(estimated_complexity=round(1 - plan.mastery, 3), user_knowledge_matched=False, gap_bridging=False,
                                         processing_time_ms=round((self.clock() - started) * 1000, 1)),
            resources=[])
        foreign = bool(language) and is_foreign(written.text, vocabulary_of(self.structures.load(d) for d in by_document), OF_ANSWERS)
        yield ("done", LibraryAnswer(written.text, explanation, plan, list(by_document),
                                     sources.cite(written.text, written.found, self.embedder, not foreign)))

    def _plan(self, user_id: str, question: str, documents: Sequence[InScope], level: Optional[str]) -> AdaptationPlan:
        """What the reader is believed to know of the concepts the question names, in any of these documents; without that, the middle."""
        focus: Dict[str, FocusConcept] = {}
        for d in documents if not level else ():
            upto = d.upto if d.upto is not None else self.structures.load(d.doc_id).nodes[-1].ordinal
            concepts = self.knowledge.concepts_in_text(d.doc_id, question, upto)
            beliefs = self.learner.beliefs(user_id, d.doc_id, [c.id for c in concepts])
            for c in concepts:
                b, best = beliefs[c.id], focus.get(c.name.lower())
                if (b.evidence or b.carried_from) and (best is None or b.p_known > best.p_known):
                    focus[c.name.lower()] = FocusConcept(c, b.p_known, b.evidence)
        plan = plan_adaptation(list(focus.values()), "ask", LEVEL_PRIORS["intermediate"])
        return with_level(plan, level) if level else plan
