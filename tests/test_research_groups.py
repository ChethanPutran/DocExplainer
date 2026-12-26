"""Suggested groups of papers: the pure part, the service with a fake embedder, and the abstract of a document."""
import pytest

from doc_explainer.core.common.structure import DocumentStructure, Node, NodeKind
from doc_explainer.core.indexing import JsonContentStore
from doc_explainer.core.research import ResearchService, SqliteResearchStore, grouping
from doc_explainer.orchestrator.adapters import DocumentSummary
from fakes import HashingEmbedder

SSM = ["Structured state space models", "Selective state space models", "State space duality"]
VISION = ["Residual learning for image recognition", "Convolutional networks for image recognition"]


@pytest.fixture
def embedder():
    return HashingEmbedder(2048)


@pytest.fixture
def research(tmp_path, embedder):
    return ResearchService(SqliteResearchStore(tmp_path / "research.db"), embedder=embedder,
                           summary_of={"d1": "Convolutional networks for image recognition and image classification"}.get)


def add(research, *titles, **more):
    return [research.add_paper("u", t, **more)["id"] for t in titles]


def test_papers_are_grouped_and_named_and_nothing_is_saved(research):
    ssm, vision, (odd,) = add(research, *SSM), add(research, *VISION), add(research, "Zebra stripes")
    research.set_dependency("u", ssm[0], ssm[2])
    found = research.suggest_groups("u")
    assert [(g["name"], set(g["paper_ids"]), g["collection_id"]) for g in found["groups"]] == [
        ("State space models", set(ssm), ""), ("Image recognition", set(vision), "")]
    order = found["groups"][0]["paper_ids"]
    assert order.index(ssm[2]) < order.index(ssm[0])                       # what it builds on comes first
    assert found["ungrouped"] == [odd] and found["title_only"] == 6
    assert research.collections("u") == [] and research.suggest_groups("someone else")["groups"] == []


def test_new_papers_are_suggested_for_an_existing_collection_only_when_they_fit(research):
    ssm, vision = add(research, *SSM), add(research, *VISION)
    c = research.add_collection("u", "Mine")["id"]
    research.update_collection("u", c, paper_ids=ssm[:2])
    empty = research.add_collection("u", "Image recognition")["id"]        # no papers yet: its name says what it is for
    found = research.suggest_groups("u")
    assert [(g["collection_id"], set(g["paper_ids"])) for g in found["groups"]] == [(c, {ssm[2]}), (empty, set(vision))]
    assert research.collections("u")[0]["paper_ids"] == ssm[:2]
    research.update_collection("u", c, paper_ids=ssm + vision)
    assert research.suggest_groups("u") == {"groups": [], "ungrouped": [], "title_only": 0}


def test_an_opened_paper_is_compared_by_its_abstract_too(research, embedder):
    a, = add(research, "Going deeper", doc_id="d1", words=10)
    b, = add(research, VISION[1])
    found = research.suggest_groups("u")
    assert [set(g["paper_ids"]) for g in found["groups"]] == [{a, b}] and found["title_only"] == 1
    calls = embedder.calls
    asked = []
    embedder.embed, real = lambda texts: asked.extend(texts) or real(texts), embedder.embed
    research.suggest_groups("u")
    assert asked == [] and embedder.calls <= calls + 1                    # worked out once


def test_a_link_draws_papers_together_but_does_not_force_them():
    vectors = {"a": [1.0, 0.0], "b": [0.2, 0.98], "c": [-0.1, -0.995]}
    assert grouping.groups("ab", grouping.Closeness(vectors)) == [["a"], ["b"]]
    assert grouping.groups("ab", grouping.Closeness(vectors, [("b", "a")])) == [["a", "b"]]
    assert grouping.groups("ac", grouping.Closeness(vectors, [("a", "c")])) == [["a"], ["c"]]


def test_a_group_with_one_paper_needs_a_closer_match():
    vectors = {"x": [1.0, 0.0], "p": [0.38, 0.925], "q": [0.38, 0.925], "r": [0.38, 0.925]}
    close = grouping.Closeness(vectors)
    assert grouping.best_group("x", {"one": ["p"]}, close) is None
    assert grouping.best_group("x", {"one": ["p"], "three": ["p", "q", "r"], "none": []}, close) == "three"


def test_names_are_not_repeated_and_fall_back_to_a_title():
    titles = {"a": "Diffusion one", "b": "Diffusion two", "c": "Alpha: a first look", "d": "Beta"}
    close = grouping.Closeness({"a": [1, 0], "b": [1, 0], "c": [1, 0], "d": [.9, .1]})
    assert grouping.name_of(["a", "b"], titles, close) == "Diffusion"
    assert grouping.name_of(["a", "b"], titles, close, ["diffusion"]) == "Diffusion one"
    assert grouping.name_of(["c", "d"], titles, close) == "Alpha" and grouping.name_of(["c", "d"], titles, close, ["Alpha"]) == "Alpha (2)"


def test_the_summary_of_a_document_is_its_abstract(tmp_path):
    long = "We study how state space models work. " * 8
    store = JsonContentStore(tmp_path)

    def save(doc_id, *texts):
        store.save(DocumentStructure(doc_id, "T", "pdf", 9, [Node(str(n), kind, None, n, 1, page, page, title=title, text=text)
                                                             for n, (kind, page, title, text) in enumerate(texts)], []))
    P, S = NodeKind.PARAGRAPH, NodeKind.SECTION
    authors = (P, 1, "", "Some University " * 20)
    save("heading", authors, (S, 1, "Abstract", ""), (P, 1, "", long))
    save("inline", authors, (P, 1, "", "Abstract. " + long))
    save("none", (P, 1, "", "short"), (P, 1, "", long), (P, 5, "", "Abstract algebra " * 20))
    summary = DocumentSummary(store)
    assert [summary(d) for d in ("heading", "none")] == [long, long] and summary("inline") == long.strip()
    assert summary("later") == ""
    save("later", (P, 1, "", long))
    assert summary("later") == long                                       # an unprocessed document is asked for again
    save("later", (P, 1, "", "Other words. " * 30))
    summary.forget("later")
    assert summary("later").startswith("Other")


def test_without_an_embedder_it_says_so(tmp_path):
    with pytest.raises(RuntimeError, match="embedder"):
        ResearchService(SqliteResearchStore(tmp_path / "r.db")).suggest_groups("u")
