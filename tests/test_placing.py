"""Placing a paper (docs/design/d21-place-papers.md): the guess comes first and stays private, and what the model says is checked."""
import time

import pytest

from doc_explainer.api import ApiSettings
from doc_explainer.api.errors import ServiceError
from doc_explainer.api.schemas import AreasBody, CompareBody, DependencyBody, PaperBody, PlacementBody
from doc_explainer.api.service import DocumentApiService
from doc_explainer.core.common.latex import formula
from doc_explainer.core.common.ports import LLMError
from doc_explainer.core.research import placing
from doc_explainer.core.usage import scope
from doc_explainer.orchestrator import System, SystemConfig
from test_sdk_contract import PROTOCOLS, _close_services, make_app, sdk, sync_client  # noqa: F401 (the fixture closes the services)

from fakes import Brain, HashingEmbedder

PAPER = """# Zeta: Fast Sequence Models

## Abstract

We present Zeta, a sequence model whose cost grows linearly with the length of its input, and which keeps the quality of much slower models on every task we tried. It is simple to train and needs no special hardware at all.

## Introduction

Attention compares every pair of positions, so its cost is quadratic in length.
Structured state spaces are fast but cannot choose what to remember.

## Method

The state is updated by the following recurrence, in which the matrices depend on the input.

## Conclusion

Zeta is linear in length.

## References

[1] A. Vaswani et al. Attention Is All You Need. In NeurIPS, 2017.
[2] A. Gu, K. Goel, C. Re. Efficiently Modeling Long Sequences with Structured State Spaces. ICLR, 2022.

## A Appendix

Proof of the Secret Theorem of Appendix Works.
"""
ANSWER = {
    "areas": ["architectures", "invented", "systems", "training", "evaluation"], "kind": "modified_architecture", "kind_reason": "It changes the update of a known model.",
    "names": ["Zeta"], "idea": {"value": "The model decides from its input what to remember.", "quote": "the matrices depend on the input"},
    "equation": {"latex": "$h_t = A(x_t) h_{t-1} + \beta x_t$", "meaning": "The state is updated step by step.", "quote": "The state is updated by the following recurrence"},
    "earlier": [{"title": "Attention Is All You Need", "relation": "replaces", "change": "linear instead of quadratic in length", "quote": "its cost is quadratic in length"},
                {"title": "Efficiently Modeling Long Sequences with Structured State Spaces", "relation": "improves", "change": "x" * 300, "quote": "nobody ever wrote these words here"},
                {"title": "A Paper That Does Not Exist Anywhere", "relation": "improves", "change": "", "quote": ""},
                {"title": "Secret Theorem of Appendix Works", "relation": "improves", "change": "", "quote": ""},
                {"title": "Attention is all you need.", "relation": "improves", "change": "", "quote": ""}],
}


class Placer(Brain):
    def __init__(self):
        super().__init__(script={})
        self.sent, self.answer, self.fail, self.charges, self.during = [], ANSWER, False, [], None

    def ask_json(self, system, user, image=None):
        if system != placing.SYSTEM:
            return super().ask_json(system, user)
        self.sent.append(user)
        self.charges.append(scope.current_charge())
        if self.during:
            self.during()
        if self.fail:
            raise LLMError("the model is down")
        return self.answer


def register(service, name, text, user="me"):
    job = service.register_document(user, f"{name}.md", text.encode(), build_graph=False)
    for _ in range(1000):
        job = service.get_job(user, job.job_id)
        if job.state in ("succeeded", "failed"):
            return job.document.doc_id
        time.sleep(0.01)
    raise AssertionError("not processed")


@pytest.fixture
def service(tmp_path):
    brain = Placer()
    s = DocumentApiService(System(SystemConfig(data_dir=tmp_path / "system"), llm=brain, embedder=HashingEmbedder()), ApiSettings(data_dir=tmp_path / "api"))
    s.brain = brain
    s.doc = register(s, "zeta", PAPER)
    s.zeta = s.research.add_paper("me", PaperBody(doc_id=s.doc)).id
    s.attention = s.research.add_paper("me", PaperBody(title="Attention is all you need", year=2017)).id
    s.s4 = s.research.add_paper("me", PaperBody(title="Efficiently Modeling Long Sequences with Structured")).id          # cut off, as a parser does
    yield s
    s.close()


def code_of(call):
    with pytest.raises(ServiceError) as e:
        call()
    return e.value.code


def compare(service, **body):
    return service.research.compare_placement("me", service.zeta, CompareBody(**body))


# ----------------------------------------------------------------------------- the guess
def test_nothing_is_asked_before_a_guess_or_a_skip(service):
    assert service.research.placement("me", service.zeta).state == "none"
    assert code_of(lambda: compare(service)) == "guess_first" and service.brain.sent == []
    done = compare(service, skip=True)
    assert done.state == "found" and done.guess.skipped and len(service.brain.sent) == 1
    assert service.brain.charges[0].activity == "placement" and service.brain.charges[0].doc_id == service.doc


def test_the_guess_is_kept_and_never_sent(service):
    guess = {"areas": ["physical"], "kind": "survey", "idea": "PURPLE ELEPHANTS remember", "earlier": [{"earlier_id": service.attention, "relation": "improves", "change": "GREEN GIRAFFES"}]}
    done = compare(service, guess=guess)
    assert done.guess.idea == "PURPLE ELEPHANTS remember" and done.guess.earlier[0].paper_id == service.attention and not done.guess.skipped
    sent = service.brain.sent[0]
    assert "ELEPHANTS" not in sent and "GIRAFFES" not in sent
    assert "Efficiently Modeling Long Sequences with Structured State Spaces" in sent and "Secret Theorem" not in sent       # the list, not the appendix
    again = compare(service, guess={"idea": "I knew it all along"}, again=True)                    # too late for a guess
    assert again.guess.idea == "PURPLE ELEPHANTS remember" and len(service.brain.sent) == 2


def test_a_failed_request_keeps_the_guess_and_can_be_repeated(service):
    service.brain.fail = True
    with pytest.raises(Exception):
        compare(service, guess={"idea": "mine"})
    kept = service.research.placement("me", service.zeta)
    assert (kept.state, kept.guess.idea, kept.found) == ("guessed", "mine", None)
    service.brain.fail = False
    assert compare(service).state == "found" and compare(service).state == "found" and len(service.brain.sent) == 2       # the third asked nothing


# ----------------------------------------------------------------------------- what was found
def test_what_is_found_stands_up_to_the_paper(service):
    found = compare(service, skip=True).found
    assert found.areas == ["architectures", "systems", "training"] and found.kind == "modified_architecture"      # unknown areas dropped, three at most
    assert found.idea.page == 1 and found.idea.section == "Method" and found.own_names == []
    assert found.equation.latex == r"h_t = A(x_t) h_{t-1} + \beta x_t" and found.equation.page == 1
    first, second = found.earlier                                       # invented, from the appendix and named twice: dropped
    assert (first.title, first.paper_id, first.page) == ("Attention Is All You Need", service.attention, 1)
    assert second.paper_id == service.s4 and (second.quote, second.page) == ("", 0) and len(second.change) == 120


def test_a_benchmark_is_an_earlier_work_only_of_another_benchmark(service):
    text = PAPER.replace("[2] A. Gu", "[3] Y. Tay. Long Range Arena: A Benchmark for Efficient Transformers. 2021.\n[2] A. Gu").replace("Zeta", "Eta")
    paper = service.research.add_paper("me", PaperBody(doc_id=register(service, "eta", text))).id
    arena = {"title": "Long Range Arena: A Benchmark for Efficient Transformers", "relation": "applies", "change": "", "quote": ""}
    for kind, count in (("new_architecture", 0), ("benchmark", 1)):
        service.brain.answer = {**ANSWER, "kind": kind, "earlier": [arena]}
        assert len(service.research.compare_placement("me", paper, CompareBody(skip=True, again=True)).found.earlier) == count


def test_names_the_paper_invented_are_noticed(service):
    service.brain.answer = {**ANSWER, "idea": {"value": "Zeta is fast.", "quote": ""}}
    assert compare(service, skip=True).found.own_names == ["Zeta"]


def test_an_answer_without_anything_usable_is_an_error(service):
    service.brain.answer = {"areas": ["nonsense"], "kind": 7, "idea": ["x"], "earlier": "none", "equation": None}
    with pytest.raises(ServiceError):
        compare(service, skip=True)
    assert service.research.placement("me", service.zeta).found is None


def test_without_a_reference_list_no_earlier_works(service):
    doc = register(service, "bare", PAPER.split("## References")[0].replace("Zeta", "Omega"))
    paper = service.research.add_paper("me", PaperBody(doc_id=doc)).id
    found = service.research.compare_placement("me", paper, CompareBody(skip=True)).found
    assert not found.has_references and found.earlier == [] and "earlier:" not in service.brain.sent[-1]


def test_a_reference_list_whose_heading_was_not_seen_as_one(service):
    text = PAPER.split("## A Appendix")[0].replace("## References", "References")
    text = text.replace("## Abstract", "References\n\n## Abstract")                 # also in a table of contents
    source = service._sys.placements._paper
    doc = register(service, "plain", text)
    assert "Attention Is All You Need" in source.references(doc) and "sequence model whose cost" not in source.references(doc)
    assert not any("Vaswani" in p.text for p in source.passages(doc)) and any("Zeta is linear" in p.text for p in source.passages(doc))


def test_formulas_survive_json():
    assert formula("$\beta + \frac{1}{2}$") == r"\beta + \frac{1}{2}" and formula(r"\sum_i x_i") == r"\sum_i x_i"


# ----------------------------------------------------------------------------- what the reader decides
def decide(service, **more):
    return service.research.save_placement("me", service.zeta, PlacementBody(areas=["architectures", "systems"], kind="modified_architecture", idea="It chooses.", **more))


def test_saving_links_papers_and_adds_only_what_was_named(service):
    done = decide(service, relations=[{"earlier_id": service.attention, "relation": "replaces", "change": "linear", "quote": "its cost is quadratic", "page": 1, "source": "ai"},
                                      {"title": "Hidden Markov Models", "relation": "improves"}])
    assert done.state == "placed" and [r.relation for r in done.relations] == ["replaces", "improves"]
    papers = {p.title: p for p in service.research.papers("me").papers}
    assert "Hidden Markov Models" in papers and len(papers) == 4
    zeta = papers["Zeta: Fast Sequence Models"]
    assert (zeta.areas, zeta.contribution, zeta.placed) == (["architectures", "systems"], "modified_architecture", True)
    graph = service.research.graph("me")
    assert {(r.paper_id, r.earlier_id, r.change) for r in graph.relations} == {(service.zeta, service.attention, "linear"), (service.zeta, papers["Hidden Markov Models"].id, "")}
    assert decide(service).relations == []                              # the whole list is replaced


def test_reading_again_changes_neither_guess_nor_decision(service):
    compare(service, guess={"idea": "mine"})
    decide(service)
    service.brain.answer = {**ANSWER, "kind": "survey"}
    now = compare(service, again=True)
    assert (now.state, now.found.kind, now.final.kind, now.final.idea, now.guess.idea) == ("placed", "survey", "modified_architecture", "It chooses.", "mine")


def test_a_relation_blocks_nothing_and_orders_nothing(service):
    before = [(p.id, p.readiness, p.blocked_by, p.unlocks) for p in service.research.graph("me").papers]
    decide(service, relations=[{"earlier_id": service.attention, "relation": "replaces"}])
    service.research.save_placement("me", service.attention, PlacementBody(relations=[{"earlier_id": service.zeta, "relation": "analyses"}]))     # a circle is allowed
    assert [(p.id, p.readiness, p.blocked_by, p.unlocks) for p in service.research.graph("me").papers] == before
    service.research.set_dependency("me", service.zeta, service.attention, DependencyBody())
    assert code_of(lambda: service.research.set_dependency("me", service.attention, service.zeta, DependencyBody())) == "dependency_cycle"


def test_a_failing_save_changes_nothing(service):
    for wrong in ([{"earlier_id": service.zeta, "relation": "improves"}], [{"title": "New one", "relation": "improves"}, {"earlier_id": "nobody", "relation": "improves"}],
                  [{"title": "New one", "relation": "loves"}], [{"relation": "improves"}]):
        code_of(lambda: decide(service, relations=wrong))
    assert service.research.placement("me", service.zeta).state == "none" and len(service.research.papers("me").papers) == 3


def test_wrong_areas_and_kinds_are_refused(service):
    for wrong in ({"areas": ["nowhere"]}, {"kind": "magic"}):
        assert code_of(lambda: service.research.save_placement("me", service.zeta, PlacementBody(**wrong))) == "invalid_params"
        assert code_of(lambda: compare(service, guess=wrong)) == "invalid_params"
    assert service.brain.sent == []


def test_a_paper_without_a_document_is_placed_by_the_reader_alone(service):
    ask = lambda: service.research.compare_placement("me", service.attention, CompareBody(guess={"idea": "All pairs at once"}))  # noqa: E731
    assert code_of(ask) == "paper_not_opened"
    kept = service.research.placement("me", service.attention)
    assert kept.guess.idea == "All pairs at once" and kept.abstract == ""
    assert "cost grows linearly" in service.research.placement("me", service.zeta).abstract


# ----------------------------------------------------------------------------- areas
def test_areas_can_be_changed_and_papers_move_along(service):
    areas = service.research.areas("me").areas
    assert len(areas) == 8 and all(a.question and a.search for a in areas)
    decide(service)
    mine = [a.model_dump() for a in areas if a.id not in ("architectures", "systems")] + [{"name": "Memory", "question": "What is kept?"}]
    saved = service.research.save_areas("me", AreasBody(areas=mine, moved={"architectures": "training"})).areas
    assert saved[-1].name == "Memory" and saved[-1].id and [a.id for a in service.research.areas("me").areas] == [a.id for a in saved]
    assert service.research.placement("me", service.zeta).final.areas == ["training"]                 # moved; "systems" is lost
    assert len(service.research.areas("somebody").areas) == 8
    for wrong in ({"areas": [{"name": "A"}, {"name": "a"}]}, {"areas": [{"id": "made-up", "name": "A"}]}, {"areas": [{"name": " "}]},
                  {"areas": [{"name": "A"}], "moved": {"training": "architectures"}}):
        assert code_of(lambda: service.research.save_areas("me", AreasBody(**wrong))) == "invalid_params"


# ----------------------------------------------------------------------------- deletions and other readers
def test_deleting_the_document_takes_its_words_and_leaves_the_readers(service):
    compare(service, guess={"idea": "mine"})
    decide(service, relations=[{"earlier_id": service.attention, "relation": "replaces", "change": "linear", "quote": "its cost is quadratic", "page": 1}])
    service.delete_document("me", service.doc)
    left = service.research.placement("me", service.zeta)
    assert left.found is None and left.guess.idea == "mine" and left.final.idea == "It chooses." and left.state == "placed"
    assert [(r.change, r.quote, r.page) for r in left.relations] == [("linear", "", 0)]


def test_a_document_deleted_while_it_is_read_leaves_nothing(service):
    service.brain.during = lambda: service.delete_document("me", service.doc)
    assert compare(service, skip=True).found is None


def test_deleting_a_paper_takes_its_relations_in_both_directions(service):
    decide(service, relations=[{"earlier_id": service.attention, "relation": "replaces"}, {"earlier_id": service.s4, "relation": "improves"}])
    service.research.delete_paper("me", service.attention)
    assert [r.earlier_id for r in service.research.graph("me").relations] == [service.s4]
    service.research.delete_paper("me", service.zeta)
    assert service.research.graph("me").relations == []


def test_another_reader_sees_nothing(service):
    decide(service)
    for call in (lambda: service.research.placement("you", service.zeta), lambda: service.research.compare_placement("you", service.zeta, CompareBody(skip=True)),
                 lambda: service.research.save_placement("you", service.zeta, PlacementBody())):
        assert code_of(call) == "paper_not_found"


# ----------------------------------------------------------------------------- through the SDK
@pytest.mark.parametrize("protocol", PROTOCOLS)
def test_through_the_sdk(tmp_path, protocol):
    brain = Placer()
    client = sync_client(make_app(tmp_path, brain), protocol)
    path = tmp_path / "zeta.md"
    path.write_text(PAPER)
    doc = client.register_document(path, poll_interval=0.02, build_graph=False)
    paper, old = client.add_paper(doc_id=doc.doc_id), client.add_paper(title="Attention is all you need")
    with pytest.raises(sdk.InvalidRequestError) as e:
        client.compare_placement(paper.id)
    assert e.value.code == "guess_first"
    done = client.compare_placement(paper.id, {"areas": ["architectures"], "kind": "new_architecture", "idea": "fast"})
    assert done.found.earlier[0].paper_id == old.id and done.guess.kind == "new_architecture"
    saved = client.save_placement(paper.id, areas=["architectures"], kind="modified_architecture", idea="It chooses.",
                                  relations=[{"earlier_id": old.id, "relation": "replaces", "change": "linear", "source": "ai"}])
    assert client.get_placement(paper.id) == saved and saved.state == "placed"
    assert client.paper_graph().relations[0].change == "linear" and client.get_paper(paper.id).paper.areas == ["architectures"]
    areas = [{"id": a.id, "name": a.name, "question": a.question, "search": a.search} for a in client.research_areas()][:2]
    assert [a.id for a in client.save_areas(areas, moved={"physical": areas[0]["id"]})] == [a["id"] for a in areas]
