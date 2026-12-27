"""The start-up picture is drawn in code and follows the real start-up steps."""
import logging

import pytest
from PySide6.QtCore import QPoint, Qt
from PySide6.QtGui import QGuiApplication

from doc_explainer_ui.config import UIConfig
from doc_explainer_ui.gui.app import app as app_module
from doc_explainer_ui.gui.app.app import DocExplainerApp
from doc_explainer_ui.gui.widgets.common.splash import CLOTH, HARBOUR, NIGHT, PARCHMENT, STEPS, Splash


@pytest.fixture
def starting(qapp):
    app = object.__new__(DocExplainerApp)
    app.app, app.ui_config, app.show_splash, app.logger = qapp, UIConfig(), True, logging.getLogger("t")
    return app


def test_each_start_up_step_grows_one_branch(starting, monkeypatch):
    seen = []
    for name in ("ui_components", "themes", "shortcuts", "client", "window_manager", "factories"):
        monkeypatch.setattr(app_module.DocExplainerApp, f"_init_{name}", lambda self, n=name: seen.append((splash.done, splash.message)))
    splash = starting._show_splash_screen()
    splash.GROW_S = 1e-9
    starting._init_components(splash)
    assert [done for done, _ in seen] == list(range(STEPS)) and splash.done == STEPS
    assert seen[3][1] == "Connecting to the service"
    splash.close()


def test_the_picture_changes_with_progress_and_has_round_corners(qapp):
    splash = Splash("light")
    before = splash.grab().toImage()
    splash.done = STEPS
    after = splash.grab().toImage()
    at = QPoint(*(int(v * after.devicePixelRatio()) for v in (606, 112)))
    assert before.pixelColor(at) != after.pixelColor(at) and after.pixelColor(at).name() == CLOTH.node
    assert splash.pixmap().toImage().pixelColor(0, 0).alpha() == 0
    splash.close()


@pytest.mark.parametrize("theme, look", [("light", CLOTH), ("harbour", HARBOUR), ("sepia", PARCHMENT), ("dark", NIGHT), ("high_contrast", NIGHT), ("my own", CLOTH)])
def test_the_look_follows_the_theme(qapp, theme, look):
    assert Splash(theme).look is look


def test_it_can_be_turned_off(starting):
    starting.show_splash = False                        # --no-splash
    assert starting._show_splash_screen() is None
    starting.show_splash, starting.ui_config.system.show_splash = True, False
    assert starting._show_splash_screen() is None


def test_the_app_icon_ships_with_the_app_and_draws_at_every_size(qapp):
    icon = app_module.app_icon()
    for size in (16, 32, 256):
        picture = icon.pixmap(size, size).toImage()
        assert picture.pixelColor(0, 0).alpha() == 0 and picture.pixelColor(picture.width() // 2, picture.height() - picture.height() // 16 - 1).alpha() == 255


@pytest.mark.parametrize("platform", ["xcb", "wayland"])
def test_the_picture_is_in_the_middle_of_the_screen(qapp, pump, monkeypatch, platform):
    """Wayland ignores where a window asks to be, so there the window covers the desktop."""
    monkeypatch.setattr(QGuiApplication, "platformName", staticmethod(lambda: platform))
    splash = Splash()
    splash.show_centred()
    screen = QGuiApplication.primaryScreen().availableGeometry()
    middle = lambda: splash.geometry().topLeft() + splash.picture_rect().center()  # noqa: E731
    assert pump(lambda: (middle() - screen.center()).manhattanLength() <= 2)
    assert splash.isMaximized() == (platform == "wayland") == bool(splash.windowFlags() & Qt.WindowType.WindowTransparentForInput)
    splash.close()
