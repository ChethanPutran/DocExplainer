"""The places of the main window (docs/design/d25-new-look.md, section 4): Library, Research, Review, News, Jobs and Settings open in place of the documents."""

from unittest.mock import MagicMock

import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QToolButton

from doc_explainer_ui.gui.managers.window_manager import WindowManager
from doc_explainer_ui.gui.windows.jobs_window import JobStatusWindow
from doc_explainer_ui.gui.windows.library_window import LibraryWindow
from doc_explainer_ui.gui.windows.news_window import NewsWindow
from doc_explainer_ui.gui.windows.research_window import ResearchWindow
from doc_explainer_ui.gui.windows.review_window import ReviewWindow
from test_reopen_tabs import files, start                   # noqa: F401 (fixtures)

PLACES = {"library": LibraryWindow, "research": ResearchWindow, "review": ReviewWindow, "news": NewsWindow, "jobs": JobStatusWindow}


@pytest.fixture
def window(start, files):                                   # noqa: F811
    window = start(str(files / "book.pdf")).main_window
    window.open_document(str(files / "notes.txt"))
    return window


@pytest.fixture
def places(window):
    return {name: kind(window) for name, kind in PLACES.items()}


def test_each_place_takes_the_room_of_the_document_and_its_panels(window, places, pump):
    size = window.size()
    for name, page in places.items():
        window.show_place(name, page)
        pump(lambda: page.isVisible())
        assert page.window() is window and not window.tabs.isVisible(), name
        assert window.dock.isHidden() and window.contents_dock.isHidden(), name
        checked = [n for n, a in window.toolbar.rail._names.items() if a.isChecked()]
        assert checked == [name]
        assert window.size() == size, name                  # it opens in the window, it does not change it


def test_read_leads_back_to_the_document_with_the_panels_that_were_open(window, places):
    window.toolbar.contents_action.trigger()                # closed by the reader
    window.show_place("library", places["library"])
    window.show_place("news", places["news"])
    window.toolbar.rail.read_action.trigger()
    assert window.tabs.isVisible() and window.tabs.currentIndex() == 1
    assert window.dock.isVisible() and window.contents_dock.isHidden()
    assert window.toolbar.toggle_sidebar_action.isChecked() and not window.toolbar.contents_action.isChecked()


@pytest.mark.parametrize("leave", ["close", "escape"])
def test_closing_a_place_leads_back_and_it_can_be_opened_again(window, places, leave):
    page = places["library"]
    for _ in range(2):
        window.show_place("library", page)
        assert page.isVisible()
        page.close() if leave == "close" else QTest.keyClick(page, Qt.Key.Key_Escape)
        assert window.places.current() == "read" and window.tabs.isVisible() and window.toolbar.rail.read_action.isChecked()


def test_opening_a_document_from_a_place_shows_it(window, places, files):       # noqa: F811
    window.tabs.widget(0).doc_id = "d1"
    for show in (lambda: window.focus_document("d1"), lambda: window.open_document(str(files / "book.pdf"))):
        window.show_place("library", places["library"])
        show()
        assert window.places.current() == "read" and window.tabs.currentIndex() == 0


def test_documents_that_come_back_by_themselves_do_not_take_the_reader_away(window, places, tmp_path):
    (tmp_path / "other.txt").write_text("x")
    window.show_place("library", places["library"])
    window.open_document(str(tmp_path / "other.txt"), quiet=True)
    assert window.places.current() == "library"


def test_the_window_manager_puts_them_there(window):
    wm = window.window_manager
    wm.library_window, wm.refresh_library = None, lambda: None
    WindowManager.show_library(wm)
    assert window.places.current() == "library" and wm.library_window.isVisible()


def test_jobs_open_in_the_window_and_not_beside_it(window):
    wm = window.window_manager
    wm.jobs_window, wm.refresh_jobs = None, lambda: None
    WindowManager.show_jobs(wm)
    assert window.places.current() == "jobs" and wm.jobs_window.isVisible() and wm.jobs_window.window() is window
    assert window.toolbar.rail.jobs_action.isChecked()


def _settings(window):
    wm = window.window_manager
    wm.settings_window, wm.client = None, None
    wm.theme_manager = MagicMock(get_theme_names=lambda: [])
    for name in ("_apply_time_zone", "_show_language", "know_ocr"):
        setattr(wm, name, lambda *a: None)
    WindowManager.show_settings(wm)
    return wm, wm.settings_window


def test_settings_open_in_the_window_and_not_as_a_popup(window):
    wm, page = _settings(window)
    assert window.places.current() == "settings" and page.isVisible() and page.window() is window and not page.isModal()
    assert window.toolbar.rail.settings_action.isChecked() and not window.dock.isVisible()


def test_settings_left_for_another_place_come_back_as_they_were_left(window):
    wm, page = _settings(window)
    page.font_size.setValue(page.font_size.value() + 3)
    window.toolbar.rail.read_action.trigger()
    WindowManager.show_settings(wm)
    assert wm.settings_window is page and page.isVisible() and window.places.current() == "settings"


@pytest.mark.parametrize("leave", ["close", "escape", "save"])
def test_closing_the_settings_leads_back_and_the_next_ones_are_made_anew(window, leave, monkeypatch):
    wm, page = _settings(window)
    monkeypatch.setattr(wm.config, "save", lambda: None)
    {"close": page.close, "escape": lambda: QTest.keyClick(page, Qt.Key.Key_Escape), "save": page._save}[leave]()
    assert window.places.current() == "read" and wm.settings_window is None
    WindowManager.show_settings(wm)
    assert wm.settings_window is not page and wm.settings_window.isVisible() and window.places.current() == "settings"


def test_every_action_has_a_button_and_the_ones_of_the_toolbar_of_before_are_all_there(window):
    bar = window.toolbar
    before = ("contents open open_link snip library search research news zoom_in zoom_out mode index quiz review progress export jobs settings "
              "theme toggle_sidebar").split()
    for name in before:
        assert isinstance(bar.widgetForAction(getattr(bar, f"{name}_action")), QToolButton), name
    assert bar.recent_menu.menuAction() in bar.open_menu.actions()
