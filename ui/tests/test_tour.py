"""The tour of the app (D24): shown once, again from Help; explains each button and shows what it opens."""
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from PySide6.QtCore import QPoint, QRect, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QToolButton

from doc_explainer_sdk import ServerUnavailableError
from doc_explainer_ui import config as cfgmod
from doc_explainer_ui.config import UIConfig
from doc_explainer_ui.gui.app.app import DocExplainerApp
from doc_explainer_ui.gui.factories.widget_factory import WidgetFactory
from doc_explainer_ui.gui.managers import news as news_module
from doc_explainer_ui.gui.managers.shortcut_manager import ShortcutManager
from doc_explainer_ui.gui.managers.theme_manager import ThemeManager
from doc_explainer_ui.gui.managers.window_manager import WindowManager

WINDOWS = ["Reading mode", "Review", "Library", "Search", "Research", "News", "Job status", "Settings"]


class NoService:
    """The service does not run: every call fails, and is noted."""
    def __init__(self):
        self.calls = []

    def __getattr__(self, name):
        def call(*_a, **_k):
            self.calls.append(name)
            raise ServerUnavailableError("not running")
        return call


@pytest.fixture
def start(qapp, pump, tmp_path, monkeypatch):
    """``start()`` = the app starting; only the files of the reader are shared with the start before."""
    monkeypatch.setattr(cfgmod, "CONFIG_FILE", tmp_path / "config" / "ui_config.yaml")
    monkeypatch.setattr(Path, "home", staticmethod(lambda: tmp_path))
    managers = []

    def make(size=(1300, 850), client=None):
        config = UIConfig.load()
        config.voice.enabled = config.voice.output_enabled = False
        themes = ThemeManager(MagicMock())                      # the names, without styling every widget of the test run
        themes.set_theme("light")
        wm = WindowManager(config, themes, ShortcutManager(), client or NoService(), WidgetFactory())
        managers.append(wm)
        wm.launch()
        wm.main_window.resize(*size)
        app = object.__new__(DocExplainerApp)
        app.window_manager = wm
        app._after_launch(None)
        return wm.main_window

    yield make
    pump(lambda: False, timeout=0.1)                            # answers on their way to a window that is about to go
    for wm in managers:
        wm.main_window.close()
        wm._bg.shutdown()


def to_the_end(tour):
    while tour.index < len(tour.steps) - 1:
        tour.next_button.click()


def go_to(tour, title, pressed=False):
    """The card of a button, or (``pressed``) the one after it was pressed."""
    tour.go([i for i, s in enumerate(tour.steps) if s.title == title][-1 if pressed else 0])
    return tour.steps[tour.index]


# ------------------------------------------------------------------ when it appears
def test_the_first_start_goes_from_the_welcome_through_the_steps_to_the_end(start):
    w = start()
    tour, card = w.tour, w.tour.card
    assert card.isVisible() and tour.title.text().startswith("Welcome") and tour.next_button.text() == "Start the tour"
    assert not tour.ring.isVisible() and not tour.previous_button.isVisible() and tour.skip_button.isVisible()
    tour.next_button.click()
    assert tour.ring.isVisible() and tour.count.text() == f"Step 1 of {len(tour.steps) - 2}"
    tour.next_button.click()
    tour.previous_button.click()
    assert tour.index == 1
    to_the_end(tour)
    assert tour.next_button.text() == "Finish" and not tour.skip_button.isVisible() and not tour.ring.isVisible()
    tour.next_button.click()
    assert w.tour is None and not card.isVisible()


@pytest.mark.parametrize("leave", [lambda t: (to_the_end(t), t.next_button.click()), lambda t: t.skip_button.click(),
                                   lambda t: QTest.keyClick(t.next_button, Qt.Key.Key_Escape)], ids=["finished", "skipped", "escape"])
def test_once_seen_it_does_not_come_by_itself_but_from_the_help_menu(start, leave):
    leave(start().tour)
    w = start()
    assert w.tour is None
    menu = next(a.menu() for a in w.menuBar().actions() if a.text() == "&Help")
    next(a for a in menu.actions() if a.text() == "Take the tour").trigger()
    assert w.tour.card.isVisible() and w.tour.index == 0


@pytest.mark.parametrize("title", ["Open", "Library"])
def test_closing_the_app_in_the_middle_is_not_having_seen_it(start, title):
    w = start()
    go_to(w.tour, title, pressed=True)
    w.close()
    assert w.tour._watched == [] and w.tour.opened is None      # nothing is asked of widgets that are being deleted
    assert start().tour is not None


def test_settings_that_cannot_be_saved_are_reported(start, monkeypatch):
    w = start()
    monkeypatch.setattr(UIConfig, "save", MagicMock(side_effect=OSError("disk full")))
    w.tour.skip_button.click()
    assert w.tour is None and "disk full" in w.statusBar().currentMessage()


# ------------------------------------------------------------------ what it points at
def test_every_button_of_the_toolbar_has_a_step(start):
    w = start()
    explained = {t for s in w.tour.steps for t in s.targets}
    buttons = [b for bar in (w.toolbar, w.toolbar.rail) for b in bar.findChildren(QToolButton) if b.text()]
    assert len(buttons) > 15 and [b.text() for b in buttons if b not in explained] == []


@pytest.mark.parametrize("size", [(1300, 850), (1920, 1000)])
def test_every_step_shows_what_it_is_about_and_does_not_cover_it(start, pump, size):
    w = start(size)
    tour = w.tour
    for step in tour.steps[1:-1]:
        tour.next_button.click()
        pump(lambda: False, timeout=0.05)
        host = tour.card.parentWidget()
        assert tour.card.isVisible() and host.rect().contains(tour.card.geometry()), step.title
        for b in (tour.skip_button, tour.previous_button, tour.next_button):       # nothing lies over the card, and no edge cuts it off
            assert host.window().childAt(b.mapTo(host.window(), b.rect().center())) is b, step.title
        assert bool(step.targets) == (tour.opened is None), step.title
        inside = tour.opened is not None and not tour.opened.isWindow()            # a place in the main window is framed, like a panel
        assert tour.ring.isVisible() == (bool(step.targets) or inside), step.title
        if inside:
            assert tour.ring.geometry().contains(tour.opened.mapTo(w, tour.opened.rect().center())), step.title
        for t in step.targets:
            assert t.isVisible(), step.title
            assert tour.ring.geometry().contains(QRect(t.mapTo(w, QPoint(0, 0)), t.size()).intersected(w.rect())), step.title
        if step.targets and step.targets != [w.tabs]:
            assert not tour.card.geometry().intersects(tour.ring.geometry()), step.title


def test_the_layer_and_the_frame_follow_the_window(start, pump):
    w = start()
    tour = w.tour
    go_to(tour, "AI Tutor", pressed=True)
    pump(lambda: False, timeout=0.05)
    before = tour.ring.geometry()
    w.resize(1500, 900)
    assert pump(lambda: tour.base.size() == w.size() and tour.ring.geometry().left() > before.left())


def test_a_part_that_is_not_on_screen_gets_a_card_in_the_middle(start):
    w = start()
    for t in go_to(w.tour, "Recent").targets:
        t.hide()
    assert not w.tour.ring.isVisible()
    assert abs(w.tour.card.geometry().center().x() - w.rect().center().x()) <= 1


def test_shortcuts_and_tab_stay_with_the_tour(start, pump):
    w = start()
    w.activateWindow()
    assert pump(w.isActiveWindow)
    w.tour.next_button.setFocus()
    QTest.keyClick(w.tour.next_button, Qt.Key.Key_B, Qt.KeyboardModifier.ControlModifier)
    assert not w.dock.isHidden()
    QTest.keyClick(w.tour.next_button, Qt.Key.Key_Tab)
    assert w.tour.skip_button.hasFocus()
    QTest.keyClick(w.tour.skip_button, Qt.Key.Key_Tab)
    assert w.tour.next_button.hasFocus()
    w.tour.skip_button.click()
    QTest.keyClick(w, Qt.Key.Key_B, Qt.KeyboardModifier.ControlModifier)       # and work again afterwards
    assert w.dock.isHidden()


# ------------------------------------------------------------------ what it presses
@pytest.mark.parametrize("title", WINDOWS)
def test_a_button_is_pressed_and_its_window_explained_then_closed(start, title):
    tour = start().tour
    go_to(tour, title)
    assert tour.next_button.text() == "Show me" and tour.opened is None
    tour.next_button.click()
    opened = tour.opened
    assert opened.isVisible() and opened.window().isAncestorOf(tour.card) and tour.title.text() == title
    tour.next_button.click()
    assert not opened.isVisible() and tour.opened is None and tour.base.isAncestorOf(tour.card) and tour.card.isVisible()


def test_the_card_leaves_the_reading_modes_in_sight(start):
    tour = start().tour
    go_to(tour, "Reading mode", pressed=True)
    assert all(b.geometry().bottom() < tour.card.y() for b in tour.opened.buttons.values())


def test_a_click_on_the_framed_button_presses_it(start):
    w = start()
    tour = w.tour
    go_to(tour, "Library")
    QTest.mouseClick(tour.base, Qt.MouseButton.LeftButton, pos=tour.ring.geometry().center())
    assert tour.opened is w.window_manager.library_window
    go_to(tour, "Open")
    at = tour.index
    QTest.mouseClick(tour.base, Qt.MouseButton.LeftButton, pos=tour.ring.geometry().center())      # only explained
    assert tour.index == at


def test_a_window_the_reader_closes_leads_to_the_next_step(start, pump):
    tour = start().tour
    go_to(tour, "Library", pressed=True)
    at = tour.index
    tour.opened.close()
    assert pump(lambda: tour.index == at + 1) and tour.opened is None and tour.card.isVisible()
    pump(lambda: False, timeout=0.05)
    assert tour.index == at + 1


def test_skipping_inside_an_opened_window_closes_it(start):
    w = start()
    go_to(w.tour, "Research", pressed=True)
    opened = w.tour.opened
    w.tour.skip_button.click()
    assert not opened.isVisible() and w.tour is None


def test_panels_tabs_and_theme_are_put_back(start, pump):
    w = start()
    tour, themes, tabs = w.tour, w.theme_manager, w.sidebar.tab_widget
    w.toolbar.contents_action.setChecked(False)
    w.toolbar.toggle_sidebar_action.setChecked(False)
    tabs.setCurrentIndex(1)
    go_to(tour, "Contents", pressed=True)
    assert pump(lambda: tour.ring.width() > 100 and w.contents_dock.isVisible())
    go_to(tour, "Quiz me", pressed=True)
    assert w.contents_dock.isHidden() and not w.dock.isHidden() and tabs.currentWidget() is w.sidebar.learn_panel
    go_to(tour, "Theme", pressed=True)
    assert w.dock.isHidden() and tabs.currentIndex() == 1 and themes.current_theme == "dark"
    tour.next_button.click()
    assert themes.current_theme == "light" and w.config.theme.name == "light"


def test_the_tour_makes_no_news(start, pump, monkeypatch):
    """An issue is due, but making it asks public services and a model."""
    fetched = []
    monkeypatch.setattr(news_module, "fetch", lambda *a: fetched.append(a))
    client = NoService()
    asked = []
    due = {"start": "2026-12-14", "end": "2026-12-20"}
    answer = MagicMock(unread=0, due=MagicMock(model_dump=lambda: due), model_dump=lambda: {"issues": [], "due": due})
    client.news = lambda *a: asked.append(a) or answer
    w = start(client=client)
    go_to(w.tour, "News", pressed=True)
    assert pump(lambda: asked and w.window_manager.news.window.news["due"])
    pump(lambda: False, timeout=0.1)
    assert fetched == [] and "make_news" not in client.calls
