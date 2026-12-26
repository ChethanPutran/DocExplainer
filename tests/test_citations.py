"""From a statement of an answer to the passage of the document it rests on (docs/design/d08-citations.md)."""
import pytest

from doc_explainer.core.common.ports import Chunk, Hit
from doc_explainer.core.document import parse_document
from doc_explainer.core.tutor.citations import MarkerFilter, Sources

from fakes import HashingEmbedder
from test_tutor import fx, tutor  # noqa: F401 - fixtures

BOOK = """# Plants

Plants are green. Chlorophyll absorbs red light and splits water. Roots take up minerals.

Leaves have small openings. Carbon dioxide enters through them.

## Table

| a | b |
|---|---|
| sugar | 12 |
"""


def filtered(text, size):
    f = MarkerFilter()
    out = "".join(f.feed(text[i:i + size]) for i in range(0, len(text), size)) + f.finish()
    return out, f.found


@pytest.mark.parametrize("size", [1, 2, 3, 7, 1000])
def test_markers_are_taken_out_however_the_reply_is_cut(size):
    text = "Light splits water [[P3]]. It needs a leaf [[P1, P12]]. As [P4] says. Two [[P5]][[P6]]\n\nNext [[P7, page 4]]"
    out, found = filtered(text, size)
    assert out == "Light splits water. It needs a leaf. As says. Two\n\nNext"
    assert [n for _, n in found] == [3, 1, 12, 4, 5, 6, 7]
    assert [out[:at].split()[-1] for at, _ in found] == ["water", "leaf", "leaf", "As", "Two", "Two", "Next"]


@pytest.mark.parametrize("size", [1, 4, 1000])
def test_other_brackets_stay(size):
    text = "See [3] and x[0], [[1, 2], [3, 4]], \\[ P = V \\], [Paris] and an open [["
    assert filtered(text, size) == (text, [])


def test_text_is_not_held_back_without_need():
    f = MarkerFilter()
    assert f.feed("The light reactions") == "The light reactions" and f.feed(" [see") == " [see"


@pytest.fixture
def plants(tmp_path):
    (tmp_path / "p.md").write_text(BOOK, encoding="utf-8")
    return parse_document(tmp_path / "p.md", "p")


def test_the_sentence_closest_to_the_statement_is_chosen(plants):
    sources = Sources(plants)
    text = sources.number([n for n in plants.nodes if n.kind.value == "paragraph"], 5000)
    assert text.startswith("[P1, page 1] Plants are green.") and "\n\n[P2, page 1] Leaves" in text
    answer = "Hello there. Red light is absorbed by chlorophyll. The gas carbon dioxide enters the leaf."
    first, second = answer.index(" The gas"), len(answer)
    a, b = sources.cite(answer, [(first, 1), (second, 2)], HashingEmbedder())
    assert (a.at, a.sentence) == (first, "Chlorophyll absorbs red light and splits water.")
    assert a.passage.startswith("Plants are green.") and a.section == "Plants" and a.page is None
    assert b.sentence == "Carbon dioxide enters through them."


def test_a_passage_that_was_not_given_is_no_source(plants):
    sources = Sources(plants)
    sources.number(plants.own_content("s1"), 5000)
    assert sources.cite("An answer.", [(10, 9)], HashingEmbedder()) == []


def test_a_retrieved_piece_of_several_paragraphs_leads_to_the_right_one(plants):
    paragraphs = [n for n in plants.nodes if n.kind.value == "paragraph"]
    piece = Chunk(paragraphs[0].id, "\n\n".join(p.text for p in paragraphs[:2]), paragraphs[0].id, "paragraph", paragraphs[0].ordinal, 1, "s1", "Plants")
    sources = Sources(plants)
    assert sources.number_hits([Hit(piece, 0.9)]).startswith("[P1] (Plants, page 1)\n")
    (c,) = sources.cite("Carbon dioxide enters.", [(21, 1)], HashingEmbedder())
    assert c.passage == paragraphs[1].text


def test_a_table_is_cited_without_a_sentence(plants):
    table = next(n for n in plants.nodes if n.kind.value == "table")
    sources = Sources(plants)
    sources.number([table], 5000)
    (c,) = sources.cite("Sugar is twelve", [(15, 1)], HashingEmbedder())
    assert c.passage == table.text and c.sentence == ""


def test_an_answer_keeps_its_sources_when_no_sentence_can_be_chosen(plants):
    class Broken:
        def embed(self, texts):
            raise RuntimeError("no model")
    sources = Sources(plants)
    sources.number(plants.own_content("s1"), 5000)
    (c,) = sources.cite("Plants are green", [(16, 1)], Broken())
    assert c.passage.startswith("Plants are green.") and c.sentence == ""


# ----------------------------------------------------------------------------- the whole answer
def test_an_answer_comes_with_its_sources_and_without_markers(tutor, fx):  # noqa: F811
    fx.llm_reply = lambda user: {"explanation": "\nLight is absorbed by chlorophyll [[P2]]. Nobody said this [[P99]].", "follow_up_questions": ["Why?"]}
    events = list(tutor.stream("ask", "u", "book", "What absorbs light?", fx.structure.node("s1.1").ordinal))
    system, user = fx.llm_calls[0]
    assert "[[P3]]" in system and "[P2, page 1] Chlorophyll absorbs light" in user
    answer = events[-1][1]
    shown = "".join(p for kind, p in events if kind == "delta").strip()
    assert answer.text == shown == "Light is absorbed by chlorophyll. Nobody said this."
    (c,) = answer.citations
    assert answer.text[:c.at].endswith("chlorophyll") and c.sentence == "Chlorophyll absorbs light and splits water."


def test_only_my_selection_and_summaries_have_no_labels(tutor, fx):  # noqa: F811
    at = fx.structure.node("s1.1").ordinal
    list(tutor.stream("ask", "u", "book", "What?", at, context="selection"))
    list(tutor.stream("summarize", "u", "book", "Some text", at))
    assert all("[P1" not in user and "[[P" not in system for system, user in fx.llm_calls)


def test_sources_reach_the_client_and_the_stored_conversation_but_not_the_text(tmp_path):
    from fakes import Brain
    from test_api import doc_id, make_client
    from test_chat_and_jobs import events as sse, stream

    brain = Brain()
    brain.reply_suffix = ". It is known [[P1]]."
    c = make_client(tmp_path, brain)
    d = doc_id(c)
    ev = sse(stream(c, d, "What is the Calvin cycle?", section_id=3))
    done = ev[-1][1]
    assert "".join(x["text"] for k, x in ev if k == "delta") == done["text"] and "[[" not in done["text"]
    (source,) = done["citations"]
    assert source["at"] == len(done["text"]) - 1 and source["passage"] and source["sentence"] in source["passage"]
    sid = ev[0][1]["id"]
    message = c.get(f"/v1/documents/{d}/sessions/{sid}").json()["messages"][-1]
    assert message["meta"]["citations"] == [source] and message["text"] == done["text"]
    assert "[[" not in c.get(f"/v1/documents/{d}/sessions/{sid}/export").json()["markdown"]
    stream(c, d, "And then?", session_id=sid)
    assert "YOU: LEVEL=" in brain.calls[-1][1] and "known [[" not in brain.calls[-1][1]
