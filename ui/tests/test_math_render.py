"""LaTeX in replies is typeset, money and code are left alone, and nothing is ever lost."""
import pytest
from PySide6.QtCore import Qt

from doc_explainer_ui.gui.widgets.sidebar.chat_panel import MessageBubble, split_sentences
from doc_explainer_ui.gui.widgets.sidebar.math_render import rich_text, spoken_math


@pytest.mark.parametrize("text", [
    "The loss is $L = -\\sum_i y_i \\log p_i$ here.",
    "So \\(a^2 + b^2 = c^2\\).",
    "$$\\text{Attention}(Q,K,V) = \\mathrm{softmax}\\left(\\frac{QK^T}{\\sqrt{d_k}}\\right)V$$",
    "\\[ E = mc^2 \\]",
    "\\begin{align} x &= 1 \\\\ y &= \\dfrac{x}{2} \\end{align}",
])
def test_equations_become_pictures(qapp, text):
    out = rich_text(text)
    assert "data:image/png;base64," in out and "<code>" not in out and "$" not in out


@pytest.mark.parametrize("text", ["It costs $5 and then $10.", "Run `echo $HOME$` now.", "No maths **here**."])
def test_money_code_and_plain_text_are_left_to_markdown(qapp, text):
    assert rich_text(text) is None


def test_what_cannot_be_typeset_stays_readable(qapp):
    out = rich_text("$$\\begin{pmatrix} a & b \\end{pmatrix}$$")
    assert "<code>" in out and "pmatrix" in out


def test_the_tutor_bubble_shows_equations_and_keeps_the_source_for_notes(qapp):
    bubble = MessageBubble("assistant", "Energy: $E = mc^2$")
    assert bubble.body.textFormat() == Qt.TextFormat.RichText and "<img" in bubble.body.text()
    assert bubble.text == "Energy: $E = mc^2$"
    bubble.set_text("plain")
    assert bubble.body.textFormat() == Qt.TextFormat.MarkdownText


def test_the_voice_says_maths_in_words_and_does_not_cut_an_equation(qapp):
    assert " ".join(spoken_math("$\\frac{a}{b} = x^2$").split()) == "a over b equals x squared"
    parts, rest = split_sentences("See:\n$$\nx = 1\n$$\nDone. ")
    assert all(p.count("$$") != 1 for p in parts)
