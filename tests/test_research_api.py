"""The research journey through the SDK against the real service, over both protocols."""
import pytest

from test_api import doc_id as register
from test_sdk_contract import PROTOCOLS, _close_services, make_app, sdk, sync_client  # noqa: F401 (the fixture closes the services)
from fastapi.testclient import TestClient

from doc_explainer.api.research import arxiv_id_of, measure
from doc_explainer.core.common.structure import DocumentStructure, Node, NodeKind


@pytest.mark.parametrize("protocol", PROTOCOLS)
def test_papers_dependencies_queue_and_collections(tmp_path, protocol):
    client = sync_client(make_app(tmp_path), protocol)
    a = client.add_paper(title="Transformers", arxiv_id="1706.03762")
    b = client.add_paper(title="Mamba", year=2023, priority="high")
    assert client.set_dependency(b.id, a.id, reason="compared throughout").strength == "required"
    detail = client.get_paper(b.id)
    assert detail.paper.readiness == "blocked" and detail.paper.blocked_by == [a.id] and detail.prerequisites[0].reason == "compared throughout"
    with pytest.raises(sdk.InvalidRequestError) as e:
        client.set_dependency(a.id, b.id)
    assert e.value.code == "dependency_cycle" and "Mamba" in str(e.value)
    assert [p.title for p in client.paper_graph().papers] == ["Transformers", "Mamba"]

    assert [q.paper.id for q in client.enqueue([b.id, a.id])] == [a.id, b.id]
    assert client.reorder_queue([b.id, a.id])[0].read_first == [a.id]
    c = client.add_collection("Sequence models", objective="Know why", target_date="2027-03-01")
    c = client.update_collection(c.id, paper_ids=[a.id, b.id], description="From attention to state spaces")
    assert c.paper_ids == [a.id, b.id] and c.objective == "Know why" and c.progress.blocked == 1

    done = client.update_paper(a.id, status="understood", deadline="")
    assert done.readiness == "completed" and client.get_paper(b.id).paper.readiness == "ready"
    assert [q.paper.id for q in client.reading_queue()] == [b.id] and client.dequeue(b.id) == []
    assert client.list_collections("Asia/Kolkata")[0].progress.total == client.research_progress("Asia/Kolkata").total == 2
    with pytest.raises(sdk.InvalidRequestError, match="no time zone"):
        client.research_progress("Mars/Base")
    assert client.list_collections()[0].recommended_order == [a.id, b.id] and client.list_collections()[0].read_first == {}
    assert client.list_collections()[0].progress.percent == client.research_progress().percent == 50.0
    assert [p.id for p in client.research_papers(collection_id=c.id, status="understood")] == [a.id]

    read = client.add_reading_time(b.id, 90)
    assert (read.spent_minutes, read.status, read.readiness) == (1.5, "in_progress", "in_progress")
    assert client.research_progress().weekly_minutes[-1] == 1.5
    for wrong in (0, 4000):
        with pytest.raises(sdk.InvalidRequestError):
            client.add_reading_time(b.id, wrong)

    client.remove_dependency(b.id, a.id)
    client.delete_collection(c.id)
    client.delete_paper(a.id)
    assert client.list_collections() == [] and [p.id for p in client.research_papers()] == [b.id]
    for call, code in ((lambda: client.get_paper(a.id), "paper_not_found"), (lambda: client.update_collection(c.id, name="x"), "collection_not_found"),
                       (lambda: client.remove_dependency(b.id, a.id), "dependency_not_found")):
        with pytest.raises(sdk.NotFoundError) as e:
            call()
        assert e.value.code == code
    for wrong in ({"status": "finished"}, {"deadline": "soon"}, {"arxiv_id": "nonsense"}, {"url": "javascript:alert(1)"}, {"title": ""}):
        with pytest.raises(sdk.InvalidRequestError):
            client.update_paper(b.id, **wrong)
    with pytest.raises(sdk.InvalidRequestError):
        client.add_paper(year=2020)


def test_a_document_becomes_a_paper_that_outlives_it(tmp_path):
    app = make_app(tmp_path)
    http = TestClient(app)
    d = register(http, name="2312.00752v2.md")
    reader = sync_client(app, "rest")
    paper = reader.add_paper(doc_id=d)
    assert paper.doc_id == d and paper.words > 20 and paper.title and paper.arxiv_id == "2312.00752" and not paper.estimate_is_rough
    assert reader.add_paper(title="Mamba", arxiv_id="2312.00752").id == paper.id
    with pytest.raises(sdk.NotFoundError):
        sync_client(app, "rest", user_id="someone-else").add_paper(doc_id=d)
    assert sync_client(app, "rest", user_id="someone-else").research_papers() == []
    reader.delete_document(d)
    assert reader.get_paper(paper.id).paper.doc_id == ""


def test_length_leaves_out_the_references_and_a_cited_arxiv_id_is_not_the_papers_own():
    rows = [(NodeKind.DOCUMENT, "", ""), (NodeKind.SECTION, "1 Introduction", ""), (NodeKind.PARAGRAPH, "", "We follow arXiv:1111.11111 here."),
            (NodeKind.SENTENCE, "", "We follow arXiv:1111.11111 here."), (NodeKind.SECTION, "7. References", ""), (NodeKind.PARAGRAPH, "", "[1] A. Someone. A paper.")]
    make = lambda rows: DocumentStructure("d", "T", "pdf", 1, [Node(f"n{i}", k, None, i, 0, 1, 1, t, x) for i, (k, t, x) in enumerate(rows)], [])  # noqa: E731
    assert measure(make(rows))[0] == 4
    assert arxiv_id_of("paper.pdf", make(rows)) == "" and arxiv_id_of("2312.00752v2.pdf", make(rows)) == "2312.00752"
    rows.append((NodeKind.PARAGRAPH, "", "arXiv:2405.21060v1 [cs.LG] 31 May 2024"))
    assert arxiv_id_of("paper.pdf", make(rows)) == "2405.21060"


@pytest.mark.parametrize("protocol", PROTOCOLS)
def test_groups_are_suggested_over_both_protocols(tmp_path, protocol):
    client = sync_client(make_app(tmp_path), protocol)
    a, b, c, odd = (client.add_paper(title=t) for t in ("State space models", "Selective state space models", "State space models again", "Zebra"))
    into = client.add_collection("Mine")
    client.update_collection(into.id, paper_ids=[a.id])
    found = client.suggest_groups()
    assert [(g.collection_id, set(g.paper_ids)) for g in found.groups] == [(into.id, {b.id, c.id})]
    assert found.ungrouped == [odd.id] and found.title_only == 3
    assert client.list_collections()[0].paper_ids == [a.id]
