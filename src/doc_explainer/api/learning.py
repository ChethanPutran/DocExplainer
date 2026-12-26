"""The knowledge / learner / quiz side of the API: structure, the knowledge graph over time, the learner's state,
quizzes and the diagnostic. A thin layer: it checks ownership, calls the ``System`` and shapes the results."""
from __future__ import annotations

import re
import sys
import time
from collections import Counter
from typing import Any, Callable, Dict, List, Optional

from doc_explainer.core.common.knowledge import Concept
from doc_explainer.core.common.learner import Evidence, EvidenceKind
from doc_explainer.core.knowledge import normalize_name
from doc_explainer.core.learner.anki import Card, to_text
from doc_explainer.core.tutor.policy import KNOWN
from doc_explainer.core.tutor.quiz import Pick
from doc_explainer.core.usage import charged_to

from .errors import ServiceError
from .time_zone import zone_of
from .schemas import (Ack, AnswerOut, BeliefOut, ConceptOut, ConceptResult, ContextOut, DailyReviewOut, DiagnosticBody, DiagnosticOut, DocumentRef, DueItemOut, FeedbackBody,
                      GrowthOut, GrowthPointOut, HistoryOut, HistoryPointOut, KnowledgeOut, ReviewExportOut, ReviewItemOut, ReviewOut, ReviewQuestionsBody, LearnerOut, QuizOut, QuizQuestionOut, RelationOut, SectionDependencyOut,
                      SectionKnowledgeOut, SectionOut, SectionTextOut, StructureOut, TermOut, TermPlaceOut, TermsOut)

MAX_LEARNER_CONCEPTS = 60
SAYS_YES, SAYS_NO = 0.95, 0.05  # what the reader says about themselves is taken as nearly certain (and blended by the tracker)
MAX_DUE_ITEMS = 200


def _concept_out(c: Concept, structure, defined: Optional[Dict[str, tuple]] = None) -> ConceptOut:
    """``defined``: the definitions up to a position, when it is the document as of there."""
    section = structure.section_of(c.first_node_id) if c.first_node_id in structure else None
    return ConceptOut(id=c.id, name=c.name, introduced_ordinal=c.introduced_ordinal, section_id=section.id if section else "",
                      definition=c.definition if defined is None else defined.get(c.id, ("",))[0], importance=c.importance, aliases=list(c.aliases))


class LearningApi:
    def __init__(self, system: Any, owned: Callable[[str, str], dict], documents: Callable[[str], List[dict]]):
        self._sys, self._owned, self._documents = system, owned, documents

    # ------------------------------------------------------------------ the document
    def structure(self, user_id: str, doc_id: str) -> StructureOut:
        self._owned(user_id, doc_id)
        s = self._sys.structure(doc_id)
        return StructureOut(doc_id=doc_id, title=s.title, format=s.source_format, pages=s.page_count, sections=[
            SectionOut(id=n.id, ordinal=n.ordinal, title=n.title, depth=n.depth, parent_id=n.parent_id if n.parent_id != "doc" else None,
                       page_start=n.page_start, page_end=n.page_end) for n in s.sections()])

    def knowledge(self, user_id: str, doc_id: str, upto: Optional[int]) -> KnowledgeOut:
        """The knowledge graph as a reader at position ``upto`` would know it (whole document if omitted)."""
        self._owned(user_id, doc_id)
        s = self._sys.structure(doc_id)
        g = self._sys.view.graph_at(doc_id, upto)
        defined = self._sys.view.definitions(doc_id, upto) if upto is not None else None
        return KnowledgeOut(as_of=upto, concepts=[_concept_out(c, s, defined) for c in g.concepts],
                            relations=[RelationOut(src=r.src, dst=r.dst, type=r.type.value, strength=r.strength) for r in g.relations])

    def terms(self, user_id: str, doc_id: str, upto: Optional[int]) -> TermsOut:
        """The concepts a reader who has seen everything up to ``upto`` has met, with what the text has said about them by then."""
        self._owned(user_id, doc_id)
        s = self._sys.structure(doc_id)
        concepts, defined = self._sys.knowledge_store.concepts(doc_id, upto), self._sys.view.definitions(doc_id, upto)
        beliefs = self._sys.tracker.beliefs(user_id, doc_id, [c.id for c in concepts])

        def place(node_id: str) -> Optional[TermPlaceOut]:
            if node_id not in s:
                return None
            node, section = s.node(node_id), s.section_of(node_id)
            return TermPlaceOut(page=node.page_start if s.page_count > 1 else None, section=section.title if section else "", passage=node.text or node.title)
        return TermsOut(terms=[TermOut(name=c.name, aliases=list(c.aliases), definition=defined.get(c.id, ("", ""))[0],
                                       introduced=place(c.first_node_id), defined=place(defined.get(c.id, ("", ""))[1]),
                                       p_known=round(beliefs[c.id].p_known, 3), evidence=beliefs[c.id].evidence,
                                       carried_from=self._from(user_id, beliefs[c.id].carried_from)) for c in concepts])

    def section_knowledge(self, user_id: str, doc_id: str, section_ordinal: int) -> SectionKnowledgeOut:
        self._owned(user_id, doc_id)
        s = self._sys.structure(doc_id)
        section = s.section_by_ordinal(section_ordinal)
        if section is None:
            raise ServiceError("invalid_params", f"{section_ordinal} is not the position of a section.")
        k = self._sys.view.section_knowledge(doc_id, s, section.id)
        names = {c.id: c.name for c in self._sys.knowledge_store.concepts(doc_id)}
        deps = self._sys.view.section_dependencies(doc_id, s).get(section.id, [])
        defined = self._sys.view.definitions(doc_id, s.own_end(section.id))
        return SectionKnowledgeOut(
            section_id=section.id, title=section.title,
            introduces=[_concept_out(c, s, defined) for c in k.introduces], uses_earlier=[_concept_out(c, s, defined) for c in k.uses_earlier],
            depends_on=[SectionDependencyOut(section_id=d.section_id, title=d.title, concepts=[names.get(i, i) for i in d.concept_ids], weight=d.weight)
                        for d in deps])

    def section_text(self, user_id: str, doc_id: str, section_ordinal: int) -> SectionTextOut:
        """What the section says, with its subsections. The whole document is stored, so pages not processed yet have text too."""
        self._owned(user_id, doc_id)
        s = self._sys.structure(doc_id)
        section = s.section_by_ordinal(section_ordinal)
        if section is None:
            raise ServiceError("invalid_params", f"{section_ordinal} is not the position of a section.")
        return SectionTextOut(ordinal=section.ordinal, title=section.title, page_start=section.page_start, page_end=section.page_end,
                              text=s.text_of(section.id, include_subsections=True))

    def growth(self, user_id: str, doc_id: str) -> GrowthOut:
        self._owned(user_id, doc_id)
        return GrowthOut(points=[GrowthPointOut(step=p.step, section_id=p.section_id, ordinal_end=p.ordinal_end, words=p.words,
                                                new_concepts=p.new_concepts, total_concepts=p.total_concepts,
                                                total_relations=p.total_relations, novelty=p.novelty, reuse=p.reuse)
                                 for p in self._sys.view.growth(doc_id)])

    # ------------------------------------------------------------------ concepts
    def _concept(self, doc_id: str, name: str) -> Concept:
        c = self._sys.view.find(doc_id, name)
        if c is None:
            raise ServiceError("concept_not_found", f"No concept called {name!r} in this document.")
        return c

    def prerequisites(self, user_id: str, doc_id: str, name: str, depth: int = 3) -> ConceptResult:
        self._owned(user_id, doc_id)
        c = self._concept(doc_id, name)
        return ConceptResult(concept=c.name, data=[{"name": p.concept.name, "distance": p.distance, "strength": p.strength}
                                                   for p in self._sys.view.prerequisites(doc_id, c.id, depth)])

    def learning_path(self, user_id: str, doc_id: str, name: str) -> ConceptResult:
        """What to understand, in the order the document teaches it, to understand this concept."""
        self._owned(user_id, doc_id)
        c = self._concept(doc_id, name)
        return ConceptResult(concept=c.name, data=[{"name": x.name, "definition": x.definition, "ordinal": x.introduced_ordinal}
                                                   for x in self._sys.view.learning_path(doc_id, c.id)])

    def recommendations(self, user_id: str, doc_id: str, name: str, limit: int = 5) -> ConceptResult:
        self._owned(user_id, doc_id)
        c = self._concept(doc_id, name)
        return ConceptResult(concept=c.name, data=[{"name": o.name, "relation": r.type.value, "strength": r.strength}
                                                   for o, r in self._sys.view.related(doc_id, c.id, limit)])

    # ------------------------------------------------------------------ the learner
    def learner(self, user_id: str, doc_id: str) -> LearnerOut:
        self._owned(user_id, doc_id)
        t = self._sys.tracker
        profile, position = t.profile(user_id, doc_id), t.position(user_id, doc_id)
        concepts = sorted(self._sys.knowledge_store.concepts(doc_id, position), key=lambda c: -c.importance)[:MAX_LEARNER_CONCEPTS]
        everything = self._sys.knowledge_store.concepts(doc_id)
        beliefs = t.beliefs(user_id, doc_id, [c.id for c in everything])
        return LearnerOut(level=profile.level, prior=round(profile.prior, 3), position=position, total=len(everything),
                          known_before=sum(1 for b in beliefs.values() if b.carried_from and b.p_known >= KNOWN),
                          concepts=[BeliefOut(concept_id=c.id, name=c.name, p_known=round(beliefs[c.id].p_known, 3), evidence=beliefs[c.id].evidence,
                                              carried_from=self._from(user_id, beliefs[c.id].carried_from)) for c in concepts])

    def _from(self, user_id: str, doc_id: str) -> Optional[DocumentRef]:
        if not doc_id:
            return None
        rec = self._owned(user_id, doc_id)
        return DocumentRef(doc_id=doc_id, title=rec.get("title") or rec.get("filename", ""))

    def not_same(self, user_id: str, doc_id: str, name: str, other_doc_id: str) -> Ack:
        """The concept of this name in the other document is another one: nothing is carried over between the two."""
        self._owned(user_id, doc_id)
        self._owned(user_id, other_doc_id)
        self._sys.same.refuse(user_id, doc_id, self._concept(doc_id, name).id, other_doc_id)
        return Ack()

    def say_known(self, user_id: str, doc_id: str, name: str, known: bool) -> Ack:
        """The reader's own word about a concept."""
        self._owned(user_id, doc_id)
        self._sys.tracker.record(user_id, doc_id, Evidence(EvidenceKind.SELF_REPORT, [self._concept(doc_id, name).id], value=SAYS_YES if known else SAYS_NO))
        return Ack()

    # ------------------------------------------------------------------ review
    def review(self, user_id: str, doc_id: str, limit: int = 20, time_zone: Optional[str] = None, now_ts: Optional[float] = None) -> ReviewOut:
        """Concepts of one document that the reader showed something about, the most forgotten first (spaced repetition)."""
        self._owned(user_id, doc_id)
        items = self._sys.reviews.of_document(user_id, doc_id, time.time() if now_ts is None else now_ts, zone_of(time_zone))
        return ReviewOut(items=[ReviewItemOut(**self._review_item(i)) for i in items[:limit]])

    @staticmethod
    def _review_item(i) -> Dict[str, Any]:
        return dict(concept_id=i.concept.id, name=i.concept.name, p_known=round(i.p_known, 3), retention=round(i.when.retention, 3),
                    last_seen=i.when.last_seen, due=i.when.due, due_at=i.when.due_at)

    def _titles(self, user_id: str) -> Dict[str, str]:
        """The reader's documents that have a graph."""
        return {r["doc_id"]: r.get("title") or r.get("filename", "") for r in self._documents(user_id) if self._sys.knowledge_store.concepts(r["doc_id"])}

    def daily_review(self, user_id: str, time_zone: Optional[str] = None, now_ts: Optional[float] = None) -> DailyReviewOut:
        """What is due in all documents of the reader."""
        titles = self._titles(user_id)
        t = self._sys.reviews.today(user_id, list(titles), time.time() if now_ts is None else now_ts, zone_of(time_zone))
        return DailyReviewOut(due=len(t.due), today=t.count, next_due_at=t.next_due_at,
                              items=[DueItemOut(doc_id=i.doc_id, title=titles[i.doc_id], **self._review_item(i)) for i in t.due[:MAX_DUE_ITEMS]])

    def review_questions(self, user_id: str, body: ReviewQuestionsBody, now_ts: Optional[float] = None) -> QuizOut:
        """The next questions of the review: at most one model call, for those that are not there already."""
        titles = self._titles(user_id)
        asked = self._sys.quiz_store.concepts_of(user_id, body.have)
        t = self._sys.reviews.today(user_id, list(titles), time.time() if now_ts is None else now_ts, zone_of(body.time_zone), asked)
        items = t.due[:t.count]
        if body.anyway:
            items = [i for i in (*t.due, *t.later) if i.key not in asked and i.key not in t.answered]
        picks = [Pick(i.doc_id, i.concept, i.position) for i in items[:body.count]]
        ready = {(p.doc_id, p.concept.id): q for p in picks if (q := self._sys.quiz.kept(user_id, p, body.language))}
        missing = [p for p in picks if (p.doc_id, p.concept.id) not in ready]
        if missing:
            with charged_to(user_id, "quiz", Counter(p.doc_id for p in missing).most_common(1)[0][0]):
                ready.update({(q.doc_id, q.concept_id): q for q in self._sys.quiz.write(user_id, missing, language=body.language)})
        found = [ready[k] for p in picks if (k := (p.doc_id, p.concept.id)) in ready]
        return QuizOut(questions=[self._q(q, titles[q.doc_id]) for q in found])

    def export_review(self, user_id: str, doc_id: Optional[str] = None) -> ReviewExportOut:
        """The concepts the reader has met, with their definitions, for Anki. No model call."""
        if doc_id:
            self._owned(user_id, doc_id)
        cards, left_out = [], 0
        for d, title in self._titles(user_id).items():
            if doc_id and d != doc_id:
                continue
            position = self._sys.tracker.position(user_id, d)
            concepts = self._sys.knowledge_store.concepts(d, position)
            defined = self._sys.knowledge.glossary(d, sys.maxsize if position is None else position, [c.id for c in concepts])
            pages = {n.ordinal: n.page_start for n in self._sys.structure(d).nodes}
            paged = len(set(pages.values())) > 1
            for c in concepts:
                if not defined.get(c.id):
                    left_out += 1
                    continue
                source = title + (f", page {pages[c.introduced_ordinal]}" if paged and c.introduced_ordinal in pages else "")
                cards.append(Card(f"{d}\n{normalize_name(c.name)}", c.name, f"{defined[c.id]}\n\n({source})", title))
        name = (self._owned(user_id, doc_id).get("title") or "") if doc_id else ""
        name = re.sub(r"[^\w -]", "_", name).strip()[:80] or "Doc Explainer"
        return ReviewExportOut(filename=f"{name} - Anki.txt", text=to_text(cards), cards=len(cards), left_out=left_out)

    def history(self, user_id: str, doc_id: str, limit: int = 200) -> HistoryOut:
        """How the reader's belief in each concept changed, in order: the data behind a progress chart."""
        self._owned(user_id, doc_id)
        events = self._sys.learner_store.events(user_id, doc_id, limit)
        names = {c.id: c.name for c in self._sys.knowledge_store.concepts(doc_id, None)}
        return HistoryOut(points=[HistoryPointOut(at=e["at"], kind=e["kind"], concept_id=e["concept_id"] or "",
                                                  name=names.get(e["concept_id"], ""), before=e["before"] or 0.0, after=e["after"] or 0.0)
                                  for e in events if e.get("concept_id")])

    def context(self, user_id: str, doc_id: str, section_ordinal: int) -> ContextOut:
        """What is known about this place in the document, and about this reader there."""
        s = self._sys.structure(doc_id)
        section, position = self._sys.tutor.locate(s, section_ordinal, user_id)
        if section.kind.value != "section":
            return ContextOut(session_data={"position": position})
        k = self._sys.view.section_knowledge(doc_id, s, section.id)
        concepts = [*k.introduces, *k.uses_earlier]
        beliefs = self._sys.tracker.beliefs(user_id, doc_id, [c.id for c in concepts])
        graph = self._sys.view.graph_at(doc_id, position)
        return ContextOut(
            user_knowledge={c.name: round(beliefs[c.id].p_known, 3) for c in concepts},
            session_data={"position": position, "level": self._sys.tracker.profile(user_id, doc_id).level,
                          "reading_position": self._sys.tracker.position(user_id, doc_id)},
            document_context={"section": " > ".join(s.section_path(section.id)), "page": section.page_start,
                              "introduces": [c.name for c in k.introduces], "uses_earlier": [c.name for c in k.uses_earlier],
                              "carried_from": {c.name: self._from(user_id, beliefs[c.id].carried_from).model_dump()
                                               for c in concepts if beliefs[c.id].carried_from}},
            concept_graph_info={"concepts_so_far": len(graph.concepts), "relations_so_far": len(graph.relations)})

    def start_diagnostic(self, user_id: str, doc_id: str, body: DiagnosticBody) -> DiagnosticOut:
        self._owned(user_id, doc_id)
        with charged_to(user_id, "quiz", doc_id):
            profile, questions = self._sys.quiz.start_diagnostic(user_id, doc_id, body.level, body.known_topics, body.questions, language=body.language)
        return DiagnosticOut(level=profile.level, prior=round(profile.prior, 3), questions=[self._q(q) for q in questions])

    def finish_diagnostic(self, user_id: str, doc_id: str) -> DiagnosticOut:
        self._owned(user_id, doc_id)
        profile = self._sys.quiz.finish_diagnostic(user_id, doc_id)
        return DiagnosticOut(level=profile.level, prior=round(profile.prior, 3), questions=[])

    def quiz(self, user_id: str, doc_id: str, section_ordinal: Optional[int], count: int, language: str = "") -> QuizOut:
        self._owned(user_id, doc_id)
        s = self._sys.structure(doc_id)
        _, position = self._sys.tutor.locate(s, section_ordinal, user_id)
        with charged_to(user_id, "quiz", doc_id):
            return QuizOut(questions=[self._q(q) for q in self._sys.quiz.practice(user_id, doc_id, position, count, language)])

    def answer(self, user_id: str, doc_id: str, question_id: str, choice: int) -> AnswerOut:
        self._owned(user_id, doc_id)
        try:
            r = self._sys.quiz.answer(user_id, doc_id, question_id, choice)
        except KeyError:
            raise ServiceError("question_not_found", f"Question {question_id!r} not found.")
        except ValueError as e:
            raise ServiceError("invalid_params", str(e))
        return AnswerOut(correct=r.correct, correct_index=r.correct_index, explanation=r.explanation, already_answered=r.already_answered,
                         page=r.page, passage=r.passage)

    def feedback(self, user_id: str, doc_id: str, body: FeedbackBody) -> Ack:
        self._owned(user_id, doc_id)
        self._sys.tutor.feedback(user_id, doc_id, body.concept_ids, body.verdict)
        return Ack()

    def progress(self, user_id: str, doc_id: str, section_ordinal: int) -> Ack:
        """The reader finished a section: they have now been exposed to its concepts and are further along."""
        self._owned(user_id, doc_id)
        self._sys.tutor.finished_section(user_id, doc_id, section_ordinal)
        return Ack()

    @staticmethod
    def _q(q, title: str = "") -> QuizQuestionOut:
        return QuizQuestionOut(id=q.id, concept_id=q.concept_id, concept=q.concept, question=q.question, options=q.options,
                               difficulty=q.difficulty, kind=q.kind, doc_id=q.doc_id, title=title, page=q.page)
