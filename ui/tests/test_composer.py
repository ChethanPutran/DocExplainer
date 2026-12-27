"""The choices for an answer are in one line under the question (docs/design/d25-new-look.md, section 5)."""
import re

import pytest

from doc_explainer_ui.gui.managers.theme_manager import ThemeManager
from doc_explainer_ui.gui.styles.style_sheet import StyleSheet
from doc_explainer_ui.gui.styles.theme import THEMES
from doc_explainer_ui.gui.widgets.sidebar.chat_panel import ChatPanel


@pytest.fixture
def panel(qapp, pump):
    ThemeManager(qapp).set_theme("light")
    panel = ChatPanel()
    panel.resize(380, 700)
    panel.show()
    pump(lambda: panel.input.width() > 100)
    return panel


def top(panel, widget):
    return widget.mapTo(panel, widget.rect().topLeft()).y()


def test_every_choice_is_under_the_question_and_the_conversation_starts_at_the_top(panel):
    line = (panel.level_combo, panel.context_combo, panel.visualize_check, panel.mic_button, panel.more_button)       # (no speaker here)
    assert all(w.isVisible() and top(panel, w) > top(panel, panel.input) for w in line)
    assert len({w.geometry().center().y() // 6 for w in line}) <= 2                     # one line
    assert max(w.mapTo(panel, w.rect().topRight()).x() for w in line) < panel.width()    # and it fits
    assert top(panel, panel.scroll) < 60


def test_what_is_seldom_changed_opens_with_one_click(panel):
    seldom = (panel.language_box, panel.background_button, panel.autosend)
    assert not any(w.isVisible() for w in seldom)
    panel.more_button.click()
    assert all(w.isVisible() for w in seldom)
    panel.more_button.click()
    assert not any(w.isVisible() for w in seldom)


def test_diagrams_are_asked_for_with_the_button(panel):
    assert not panel.visualize_enabled()
    panel.visualize_check.click()
    assert panel.visualize_enabled()


def test_an_answer_can_be_rated_once_there_is_one(qapp):
    from doc_explainer_ui.gui.widgets.sidebar.feedback_bar import FeedbackBar
    bar = FeedbackBar()
    assert bar.isHidden()
    bar.reset(True)
    assert not bar.isHidden() and all(b.isEnabled() for b in bar.buttons.values())
    bar.reset(False)
    assert bar.isHidden()
    bar.show_result("The next answers are simpler.", True, False)
    assert not bar.isHidden() and not bar.again_button.isHidden()
    bar.close()


def test_the_tutor_offers_no_rating_before_the_first_answer(qapp):
    from doc_explainer_ui.gui.widgets import Sidebar
    tutor = Sidebar()
    tutor.set_available()
    assert tutor.feedback_bar.isHidden()
    tutor.on_reply_done({})
    assert not tutor.feedback_bar.isHidden()
    tutor.set_unavailable("Wait")
    tutor.set_available()
    assert not tutor.feedback_bar.isHidden()            # the answer is still there


def test_the_rating_stands_in_the_newest_answer_and_outlives_it(qapp):
    from PySide6.QtCore import QEvent
    from doc_explainer_ui.gui.widgets import Sidebar
    tutor = Sidebar()
    tutor.set_available()
    panel, bar = tutor.chat_panel, tutor.feedback_bar
    for text in ("First", "Second"):
        panel.add_user_message("Why?")
        panel.begin_reply()
        payload = {"text": text, "explanation": {"follow_up_questions": ["And then?"]}}
        panel.finish_reply(payload)
        tutor.on_reply_done(payload)
        answer = panel.messages()[-1]
        assert answer.isAncestorOf(bar) and not bar.isHidden()
    tutor.resize(420, 700)
    tutor.show()
    qapp.processEvents()

    def top(w):
        return w.mapTo(tutor, w.rect().topLeft()).y()
    assert top(answer.body) < top(bar) < top(answer.follow_up_buttons()[0]) < top(panel.input)
    assert [b.text() for b in answer.follow_up_buttons()] == ["And then?"]
    panel.show_history([], [])                          # the answers go, the bar must not go with them
    qapp.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    tutor.on_history([])
    assert bar.isHidden()
    panel.show_history([{"role": "user", "text": "q"}, {"role": "assistant", "text": "a"}], [])
    tutor.on_history([{"role": "user", "text": "q"}, {"role": "assistant", "text": "a"}])
    assert panel.messages()[-1].isAncestorOf(bar) and not bar.isHidden()
    tutor.close()


@pytest.mark.parametrize("theme", [t() for t in THEMES], ids=lambda t: t.name)
def test_the_drawings_of_the_style_sheet_come_with_the_app(theme):
    from pathlib import Path
    files = re.findall(r'url\("([^"]+)"\)', StyleSheet().generate(theme))
    assert len(files) >= 2 and all(Path(f).is_file() for f in files)
