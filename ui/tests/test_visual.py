"""The diagram under a reply: drawn from a description, never shown as raw JSON, never able to break the chat."""
import json

import pytest

from doc_explainer_ui.gui.widgets.sidebar.chat_panel import MessageBubble, split_sentences
from doc_explainer_ui.gui.widgets.sidebar.visual import render, split_visual

FLOW = {"type": "flow", "title": "Attention ($)", "nodes": [{"id": "q", "label": "Query"}, {"id": "k", "label": "Keys"},
        {"id": "s", "label": "Softmax of the scores"}], "edges": [{"from": "q", "to": "s"}, {"from": "k", "to": "s", "label": "dot"},
        {"from": "s", "to": "q"}, {"from": "s", "to": "nowhere"}]}


@pytest.mark.parametrize("spec", [
    FLOW, {"type": "bar", "labels": ["a", "b"], "values": [1, 2.5]},
    {"type": "line", "x": [1, 2, 3], "series": [{"name": "loss", "y": [3, 2, 1]}]},
])
def test_each_kind_is_drawn(spec):
    assert render(json.dumps(spec)).startswith(b"\x89PNG")


@pytest.mark.parametrize("source", ["not json", '{"type": "pie"}', '{"type": "bar", "labels": ["a"], "values": []}',
                                    '{"type": "flow", "nodes": []}'])
def test_nonsense_is_refused_not_raised(source):
    assert render(source) is None


def test_the_bubble_shows_the_diagram_under_the_prose(qapp):
    reply = "Here it is.\n```visual\n" + json.dumps(FLOW) + "\n```"
    bubble = MessageBubble("assistant", reply[:40])
    assert "nodes" not in bubble.body.text() and "Drawing" in bubble.diagram.text()
    bubble.set_text(reply)
    assert bubble.body.text() == "Here it is." and not bubble.diagram.pixmap().isNull() and bubble.text == reply
    bubble.set_text("No picture.")
    assert bubble.diagram.isHidden()


def test_a_diagram_block_is_never_cut_into_sentences_to_be_read_out():
    parts, rest = split_sentences('Look.\n```visual\n{"a": "x. y"}\n```\n')
    assert not [p for p in parts if p.count("```") == 1]
    assert split_visual(parts[-1])[1] == '{"a": "x. y"}'
