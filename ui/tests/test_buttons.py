"""One filled button for each step (docs/design/d25-new-look.md): it says what most readers want next."""
from types import SimpleNamespace

import pytest
from PySide6.QtWidgets import QPushButton

from doc_explainer_ui.config import UIConfig
from doc_explainer_ui.gui.widgets.sidebar.feedback_bar import FeedbackBar
from doc_explainer_ui.gui.widgets.sidebar.learn_panel import LearnPanel
from doc_explainer_ui.gui.widgets.sidebar.recommendations_panel import RecommendationsPanel
from doc_explainer_ui.gui.windows.jobs_window import JobStatusWindow
from doc_explainer_ui.gui.windows.library_window import LibraryWindow
from doc_explainer_ui.gui.windows.progress_window import ProgressWindow
from doc_explainer_ui.gui.windows.review_window import ReviewWindow
from doc_explainer_ui.gui.windows.settings_window import SettingsWindow


def filled(widget) -> list:
    return [b.text() for b in widget.findChildren(QPushButton) if not b.property("flat") and not b.isFlat()]


def settings():
    return SettingsWindow(UIConfig(), SimpleNamespace(get_theme_names=lambda: ["light"], set_theme=lambda n: None))


@pytest.mark.parametrize("make, expected", [
    (LibraryWindow, ["Open"]), (JobStatusWindow, []), (ProgressWindow, ["Practise what is due"]), (settings, ["Save"]),
    (ReviewWindow, ["Start", "Answer"]),                                # two pages, one for each
    (FeedbackBar, []), (RecommendationsPanel, []),
    (LearnPanel, ["Practice quiz", "Start", "Submit", "Next"]),         # three pages; Next takes the place of Submit
])
def test_only_the_next_step_is_filled(qapp, make, expected):
    assert sorted(filled(make())) == sorted(expected)
