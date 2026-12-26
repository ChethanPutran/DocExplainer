"""A long document processed a few pages at a time: only those pages cost anything, and it can be extended."""
import fitz
import pytest

from doc_explainer_sdk import DocExplainerClient

from fakes import Brain
from test_api import _close_services, make_client, rpc, wait_job  # noqa: F401 - the fixture closes services


def pdf(pages=6) -> bytes:
    doc = fitz.open()
    for n in range(1, pages + 1):
        page = doc.new_page()
        page.insert_text((72, 80), f"{n}. Heading {n}", fontsize=20)
        page.insert_textbox((72, 110, 520, 700), f"Page{n} talks about light and energy in plants. " * 12, fontsize=11)
    return doc.tobytes()


class Counting(Brain):
    calls, fail = 0, False

    def ask_json(self, system, user):
        Counting.calls += 1
        if self.fail:
            raise RuntimeError("the model is down")
        return super().ask_json(system, user)


@pytest.fixture
def env(tmp_path):
    Counting.calls = 0
    brain = Counting()
    client = make_client(tmp_path, brain)
    return client, client.app, brain


def pages_in_index(client, doc_id):
    from test_api import _services
    system = _services[-1]._sys
    col = system.vectors._collection(doc_id, create=False)
    return sorted({m["page"] for m in col.get()["metadatas"]})


def start(client, data, **form):
    r = client.post("/v1/documents", files={"file": ("paper.pdf", data)}, data=form)
    assert r.status_code == 202, r.text
    job = wait_job(client, r.json()["job_id"])
    assert job["state"] == "succeeded", job
    return job["document"]


def extend(client, doc_id, page):
    r = client.post(f"/v1/documents/{doc_id}/index", json={"up_to_page": page})
    assert r.status_code == 202, r.text
    return wait_job(client, r.json()["job_id"])


def test_only_the_first_pages_are_processed_and_extending_pays_only_for_the_new_ones(env):
    client, _, _ = env
    doc = start(client, pdf(), pages="2")
    assert (doc["pages"], doc["indexed_pages"]) == (6, 2)
    assert pages_in_index(client, doc["doc_id"]) == [1, 2]
    first = Counting.calls
    assert first == 2

    more = extend(client, doc["doc_id"], 4)["document"]
    assert more["indexed_pages"] == 4 and more["uploaded_at"] == doc["uploaded_at"]
    assert pages_in_index(client, doc["doc_id"]) == [1, 2, 3, 4]
    assert Counting.calls - first == 2                     # pages 3 and 4, not 1 and 2 again

    assert extend(client, doc["doc_id"], 3)["reused"] is True
    assert extend(client, doc["doc_id"], 99)["document"]["indexed_pages"] == 6
    assert Counting.calls == 6


def test_uploading_again_without_a_limit_processes_the_rest(env):
    client, _, _ = env
    data = pdf()
    doc = start(client, data, pages="2")
    assert start(client, data, pages="1")["indexed_pages"] == 2          # never goes backwards
    whole = start(client, data)
    assert whole["doc_id"] == doc["doc_id"] and whole["indexed_pages"] == 6


def test_a_failed_extension_keeps_the_document_and_can_be_retried(env):
    client, _, brain = env
    doc = start(client, pdf(), pages="2")
    brain.fail = True
    extend(client, doc["doc_id"], 6)
    assert client.get(f"/v1/documents/{doc['doc_id']}").status_code == 200
    brain.fail = False
    assert extend(client, doc["doc_id"], 6)["state"] == "succeeded"


def test_rpc_and_bad_values(env):
    client, _, _ = env
    doc = start(client, pdf(), pages="2")
    job = rpc(client, "document.index", {"doc_id": doc["doc_id"], "up_to_page": 3}).json()["result"]
    assert wait_job(client, job["job_id"])["document"]["indexed_pages"] == 3
    assert client.post(f"/v1/documents/{doc['doc_id']}/index", json={"up_to_page": 0}).status_code in (400, 422)
    assert client.post("/v1/documents/nope/index", json={"up_to_page": 3}).status_code == 404


def test_two_columns_are_read_left_then_right(tmp_path):
    from doc_explainer.core.document import default_registry

    doc = fitz.open()
    page = doc.new_page()
    page.insert_textbox((60, 40, 540, 70), "A title that spans both of the columns of this page", fontsize=16)
    for n, y in enumerate((100, 260)):               # written so that sorting by height would interleave them
        page.insert_textbox((50, y, 280, y + 120), f"Left block {n} has words about leaves.", fontsize=11)
        page.insert_textbox((320, y - 5, 550, y + 115), f"Right block {n} has words about roots.", fontsize=11)
    doc.save(tmp_path / "two.pdf")
    text = " ".join(b.text for b in default_registry().parse(tmp_path / "two.pdf").blocks)
    at = [text.index(x) for x in ("A title", "Left block 0", "Left block 1", "Right block 0", "Right block 1")]
    assert at == sorted(at)


class Listening(Counting):
    prompts = []

    def stream_text(self, system, user):
        Listening.prompts.append(user)
        yield from super().stream_text(system, user)


def test_a_question_uses_only_what_it_is_asked_to_and_never_an_unprocessed_page(tmp_path):
    client = make_client(tmp_path, Listening())
    doc = start(client, pdf(), pages="2")

    def ask(**body):
        r = client.post(f"/v1/documents/{doc['doc_id']}/chat", json={"text": "MY SELECTION about light", **body})
        assert r.status_code == 200, r.text
        return Listening.prompts[-1]

    for kind in ("ask", "explain"):
        earlier = ask(kind=kind)
        assert "Page1 talks" in earlier and "Page3 talks" not in earlier
        alone = ask(kind=kind, context="selection")
        assert "MY SELECTION" in alone and "talks about" not in alone and len(alone) < len(earlier)


def test_a_diagram_is_only_asked_for_when_wanted(tmp_path):
    client = make_client(tmp_path, Listening())
    doc = start(client, pdf(2))
    for wanted in (False, True):
        r = client.post(f"/v1/documents/{doc['doc_id']}/chat", json={"text": "how?", "visualize": wanted})
        assert r.status_code == 200 and ("```visual" in Listening.prompts[-1]) is wanted
