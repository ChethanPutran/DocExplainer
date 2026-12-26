"""Text and background in the chat come from the same theme, so nothing is white on white."""
import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QListWidget, QListWidgetItem, QWidget

from doc_explainer_ui.gui.managers import ThemeManager
from doc_explainer_ui.gui.styles.theme import SepiaTheme
from doc_explainer_ui.gui.widgets.common.undo_bar import UndoBar
from doc_explainer_ui.gui.widgets.sidebar.chat_panel import ChatPanel, MessageBubble


def _luminance(c):
    f = [v / 12.92 if v <= 0.03928 else ((v + 0.055) / 1.055) ** 2.4 for v in (c.redF(), c.greenF(), c.blueF())]
    return 0.2126 * f[0] + 0.7152 * f[1] + 0.0722 * f[2]


def contrast(widget) -> float:
    """Between the background (the commonest colour) and the text (what differs from it most)."""
    image = widget.grab().toImage()
    colours = {}
    for x in range(4, image.width() - 4):
        for y in range(4, image.height() - 4):
            c = image.pixelColor(x, y)
            colours.setdefault(c.rgb(), [0, c])[0] += 1
    back = _luminance(max(colours.values(), key=lambda v: v[0])[1])
    return max((max(back, v) + 0.05) / (min(back, v) + 0.05) for v in (_luminance(c) for _, c in colours.values()))


@pytest.fixture
def themes(qapp):
    before = qapp.palette(), qapp.styleSheet()
    manager = ThemeManager(qapp)
    manager.add_theme("sepia", SepiaTheme())
    yield manager
    qapp.setPalette(before[0])
    qapp.setStyleSheet(before[1])


@pytest.mark.parametrize("theme", ["light", "dark", "high_contrast", "sepia"])
def test_replies_follow_ups_and_notes_can_be_read_in_every_theme(themes, theme):
    themes.set_theme(theme)
    panel = ChatPanel()
    bubble, asked = MessageBubble("assistant", "The answer is here."), MessageBubble("user", "What is it?")
    bubble.finish(["What comes next?"], ["ATP"], [])
    cards = [panel._note_card({"id": "1", "kind": kind, "text": "Remember this."}) for kind in ("note", "summary")]
    for w in (bubble, asked, *cards):
        w.resize(300, w.sizeHint().height())
        w.show()
    for w in (bubble.body, asked.body, bubble.follow_up_buttons()[0]):
        area = w.parentWidget().grab(w.geometry())
        assert contrast(type("Area", (), {"grab": lambda self, a=area: a})()) >= 4.5, (theme, w)
    assert all(contrast(card) >= 4.5 for card in cards)


@pytest.mark.parametrize("theme", ["light", "dark", "high_contrast", "sepia"])
def test_what_was_deleted_can_be_read_in_every_theme(themes, theme):
    themes.set_theme(theme)
    page = QWidget()
    page.resize(400, 200)
    bar = UndoBar(page)
    bar.offer("Note deleted.", lambda: None)
    page.show()
    area = bar.grab(bar.label.geometry())
    assert contrast(type("Area", (), {"grab": lambda self: area})()) >= 4.5
    assert page.rect().contains(bar.geometry())


def test_equations_follow_a_change_of_theme(themes):
    themes.set_theme("light")
    bubble = MessageBubble("assistant", "So $x^2$ grows.")
    bubble.show()
    before = bubble.body.text()
    themes.set_theme("dark")
    assert "<img" in before and bubble.body.text() != before


def test_a_long_follow_up_question_is_broken_into_lines(themes):
    themes.set_theme("light")
    bubble = MessageBubble("assistant", "Yes.")
    question = "Why does the attention score have to be divided by the square root of the dimension of the keys?"
    bubble.finish([question, "Why?"], [], [])
    bubble.resize(300, 400)
    bubble.show()
    long, short = bubble.follow_up_buttons()
    assert bubble.minimumSizeHint().width() <= 300 and long.width() <= 300
    assert long.height() > 1.8 * short.height() and long.text() == question
    asked = []
    bubble.follow_up_clicked.connect(asked.append)
    long.click()
    assert asked == [question]


@pytest.mark.parametrize("theme", ["light", "dark", "high_contrast", "sepia"])
def test_an_empty_tick_box_in_a_list_can_be_seen_in_every_theme(themes, theme):
    themes.set_theme(theme)
    shown = QListWidget()
    item = QListWidgetItem("")                                          # (no text: only the box differs from the background)
    item.setCheckState(Qt.CheckState.Unchecked)
    shown.addItem(item)
    shown.resize(200, 60)
    assert contrast(shown.viewport()) >= 3, theme
