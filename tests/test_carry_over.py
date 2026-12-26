"""What the reader showed to know in one document counts in the next one (docs/design/d12-carried-knowledge.md, section 8)."""
from types import SimpleNamespace

import pytest

from doc_explainer.core.common.learner import Belief, Evidence, EvidenceKind
from doc_explainer.core.learner import carry
from doc_explainer.core.tutor.policy import MAX_MET
from doc_explainer.orchestrator import System, SystemConfig
from doc_explainer.orchestrator.same_concepts import TRUST_ALIAS, TRUST_DEFINED, TRUST_NAME_ONLY

from fakes import Brain, HashingEmbedder, c

SOFTMAX = "Turns a list of numbers into probabilities that add up to one."
SCRIPT = {
    "First": {"concepts": [c("softmax", "defines", definition=SOFTMAX), c("kernel", "defines", definition="The core of an operating system."),
                           c("self-attention", "defines"), c("RL", "defines"), c("gradient descent", "defines", definition="Walking downhill on the loss.",
                                                                                 aliases=["SGD"])], "relations": []},
    "Second": {"concepts": [c("only here", "defines"), c("Softmax", "defines", definition=SOFTMAX),
                            c("kernel", "defines", definition="A function measuring similarity of two points."),
                            c("self attention", "defines"), c("RL", "defines"),
                            c("SGD", "defines", definition="Walking downhill on the loss, in steps.")], "relations": []},
    "Third": {"concepts": [c("softmax", "defines", definition=SOFTMAX)], "relations": []},
}
NAMES = {"a": "First", "b": "Second", "c": "Third"}


def make(tmp_path, **kw):
    return System(SystemConfig(data_dir=tmp_path / "data", **kw), llm=Brain(SCRIPT), embedder=HashingEmbedder())


def add(system, tmp_path, *docs):
    for d in docs:
        path = tmp_path / f"{d}.md"
        path.write_text(f"# {NAMES[d]}\n\nSome words about softmax, kernel and attention.\n", encoding="utf-8")
        assert system.ingest(path, d).knowledge is not None


@pytest.fixture
def system(tmp_path):
    s = make(tmp_path)
    add(s, tmp_path, "a", "b", "c")
    return s


def cid(system, doc, name):
    return next(x.id for x in system.knowledge_store.concepts(doc) if x.name.lower() == name.lower())


def belief(system, doc, name, user="u"):
    return system.tracker.belief(user, doc, cid(system, doc, name))


def answer(system, doc, name, correct=True, times=1, user="u"):
    for _ in range(times):
        system.tracker.record(user, doc, Evidence(EvidenceKind.QUIZ_ANSWER, [cid(system, doc, name)], correct=correct))


def expected(system, source, trust, prior=None):
    prior = system.tracker.profile("u", "b").prior if prior is None else prior
    return pytest.approx(prior + trust * (source.p_known - prior), abs=1e-3)


# ----------------------------------------------------------------------------- the arithmetic
def test_the_start_lies_between_what_we_assume_and_what_was_shown():
    source = carry.Source("a", Belief(0.9, 3), 0.5)
    assert carry.start(0.3, source) == Belief(pytest.approx(0.6), 0, 0.0, "a")


def test_one_source_is_chosen_and_only_one_with_evidence():
    few, many, none = (carry.Source(d, Belief(0.9, n), 0.8) for d, n in (("few", 1), ("many", 4), ("none", 0)))
    assert carry.choose([few, many, none]).doc_id == "many" and carry.choose([none]) is None and carry.choose([]) is None


# ----------------------------------------------------------------------------- between real documents
@pytest.mark.parametrize("correct", [True, False])
def test_what_was_shown_in_one_document_is_the_start_in_the_next(system, correct):
    prior = belief(system, "b", "softmax").p_known
    answer(system, "a", "softmax", correct)
    b, shown = belief(system, "b", "softmax"), belief(system, "a", "softmax")
    assert b.p_known == expected(system, shown, TRUST_DEFINED) and (b.p_known > prior) == correct
    assert b.evidence == 0 and b.carried_from == "a" and shown.carried_from == ""


def test_evidence_in_the_document_itself_ends_the_carrying_over(system):
    answer(system, "a", "softmax")
    answer(system, "b", "softmax", correct=False)
    own = belief(system, "b", "softmax")
    assert own.carried_from == "" and own.evidence == 1
    answer(system, "a", "softmax", times=5)
    assert belief(system, "b", "softmax").p_known == pytest.approx(own.p_known, abs=1e-3)


def test_one_answer_is_not_counted_twice_over_a_chain_of_documents(system):
    answer(system, "a", "softmax")
    assert belief(system, "b", "softmax").carried_from == "a"
    third = belief(system, "c", "softmax")                         # B only has what it took over, which is not passed on
    assert third.carried_from == "a" and third.p_known == expected(system, belief(system, "a", "softmax"), TRUST_DEFINED)
    answer(system, "b", "softmax", times=2)
    third = belief(system, "c", "softmax")                         # now the one with the most evidence, not both added up
    assert third.carried_from == "b" and third.p_known == expected(system, belief(system, "b", "softmax"), TRUST_DEFINED)


def test_reading_a_section_does_not_keep_the_carried_start_for_good(system):
    answer(system, "a", "softmax", times=3)
    system.tracker.record("u", "b", Evidence(EvidenceKind.READ_SECTION, [cid(system, "b", "softmax")]))
    assert belief(system, "b", "softmax").carried_from == "a"
    prior = system.tracker.profile("u", "b").prior
    system.learner_store.delete("u", "a")
    assert belief(system, "b", "softmax").p_known == pytest.approx(prior, abs=0.15)


# ----------------------------------------------------------------------------- which concepts are the same
def test_names_with_a_different_meaning_and_short_forms_are_not_joined(system):
    for name in ("kernel", "RL"):
        answer(system, "a", name)
        assert belief(system, "b", name).carried_from == ""


def test_hyphens_do_not_matter_and_a_missing_definition_is_trusted_less(system):
    answer(system, "a", "self-attention")
    assert belief(system, "b", "self attention").p_known == expected(system, belief(system, "a", "self-attention"), TRUST_NAME_ONLY)


def test_an_alias_counts_when_the_definitions_agree(system):
    answer(system, "a", "gradient descent")
    assert belief(system, "b", "SGD").p_known == expected(system, belief(system, "a", "gradient descent"), TRUST_ALIAS)
    system.learner_store.delete("u")
    answer(system, "b", "SGD")
    assert belief(system, "a", "gradient descent").carried_from == "b"                        # in the other direction too


def test_not_the_same_is_remembered_also_after_a_restart(system, tmp_path):
    answer(system, "a", "softmax")
    assert system.same.refuse("u", "b", cid(system, "b", "softmax"), "a")
    assert belief(system, "b", "softmax").carried_from == "" and belief(system, "c", "softmax").carried_from == "a"    # that pair only
    again = make(tmp_path)
    assert belief(again, "b", "softmax").carried_from == ""
    answer(again, "a", "softmax", user="v")
    assert belief(again, "b", "softmax", user="v").carried_from == "a"                        # and that reader only


# ----------------------------------------------------------------------------- whose, and until when
def test_nothing_crosses_between_two_readers(system):
    answer(system, "a", "softmax", times=3, user="v")
    b = belief(system, "b", "softmax")
    assert b.carried_from == "" and b.p_known == system.tracker.profile("u", "b").prior


def test_it_follows_the_names_when_the_graph_is_built_again_and_ends_with_the_document(system, tmp_path):
    answer(system, "a", "softmax")
    before, old = belief(system, "b", "softmax"), cid(system, "a", "softmax")
    system.llm.script = {**SCRIPT, "First": {"concepts": [c("something new", "defines"), *SCRIPT["First"]["concepts"]], "relations": []}}
    (tmp_path / "a.md").write_text("# First\n\nOther words this time.\n", encoding="utf-8")
    system.ingest(tmp_path / "a.md", "a")
    assert cid(system, "a", "softmax") != old and belief(system, "b", "softmax").p_known == pytest.approx(before.p_known, abs=1e-3)
    system.remove("a")
    assert belief(system, "b", "softmax") == Belief(system.tracker.profile("u", "b").prior)


def test_switched_off_every_document_stands_alone(tmp_path):
    system = make(tmp_path, learner=SimpleNamespace(carry_over=False))
    add(system, tmp_path, "a", "b")
    answer(system, "a", "softmax", times=3)
    assert belief(system, "b", "softmax") == Belief(system.tracker.profile("u", "b").prior)


# ----------------------------------------------------------------------------- the tutor
def prompt(system):
    system.llm.calls.clear()
    system.tutor.explain("u", "b", "softmax, self attention and SGD", 0)
    return "\n".join(system.llm.calls[-1])


def test_the_tutor_is_told_where_the_reader_met_a_concept_at_most_twice(system):
    assert "in another document" not in prompt(system)
    for name in ("softmax", "self-attention", "gradient descent"):
        answer(system, "a", name, times=3)
    text = prompt(system)
    assert text.count("in another document they read") == MAX_MET == 2 and '"First"' in text


def test_what_was_shown_elsewhere_says_more_than_the_level_the_reader_chose(system):
    answer(system, "a", "softmax", times=6)
    focus = system.tutor._with_beliefs("u", "b", system.knowledge_store.concepts("b"), "beginner")
    known = {f.concept.name: f.p_known for f in focus}
    assert known["Softmax"] > 0.7 and known["only here"] < 0.4
