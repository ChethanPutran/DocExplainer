"""The themes of the app: text can be read in each, the choice is kept, and the font size counts (docs/design/d25-new-look.md)."""
import re
from pathlib import Path

import pytest
from PySide6.QtGui import QFontInfo
from PySide6.QtWidgets import QLabel

import doc_explainer_ui
from doc_explainer_ui.config import UIConfig
from doc_explainer_ui.gui.managers.theme_manager import ThemeManager
from doc_explainer_ui.gui.styles.icons import icon, numbered, swatch
from doc_explainer_ui.gui.styles.theme import LABELS, THEMES
from doc_explainer_ui.gui.windows.settings_window import SettingsWindow


class Screen:
    """Stands in for the application: a theme reaches one widget here, not also every window that earlier tests left."""

    def __init__(self, qapp, widget=None):
        self.setPalette = qapp.setPalette
        self.setStyleSheet = widget.setStyleSheet if widget else lambda css: None


def luminance(colour: str) -> float:
    parts = [int(colour[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    r, g, b = (v / 12.92 if v <= 0.03928 else ((v + 0.055) / 1.055) ** 2.4 for v in parts)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def contrast(a: str, b: str) -> float:
    high, low = sorted((luminance(a), luminance(b)), reverse=True)
    return (high + 0.05) / (low + 0.05)


@pytest.mark.parametrize("theme", [t() for t in THEMES], ids=lambda t: t.name)
def test_text_can_be_read_on_every_ground_of_every_theme(theme):
    grounds = (theme.background_primary, theme.background_secondary, theme.background_tertiary)
    for ground in grounds:
        for text in (theme.text_primary, theme.text_secondary, theme.accent_primary, theme.error, theme.warning, theme.success):
            assert contrast(text, ground) >= 4.5, (text, ground)
        assert contrast(theme.ribbon, ground) >= 3                      # a shape, not a text
    assert contrast(theme.text_on_accent, theme.accent_primary) >= 4.5
    for text in (theme.text_primary, theme.accent_primary):
        assert contrast(text, theme.accent_soft) >= 4.5
    assert contrast(theme.ribbon, theme.ribbon_soft) >= 4.5 and contrast(theme.warning, theme.warning_soft) >= 4.5


def test_the_ribbon_is_told_apart_from_the_accent():
    assert len(THEMES) >= 5 and all(t.ribbon != t.accent_primary for t in THEMES)


def test_the_theme_button_returns_to_the_day_theme_used_before(qapp):
    themes = ThemeManager(Screen(qapp))
    themes.set_theme("harbour")
    themes.toggle_theme()
    assert themes.current_theme == "dark"
    themes.toggle_theme()
    assert themes.current_theme == "harbour"


def test_the_font_size_of_the_settings_is_the_size_of_the_text(qapp):
    label = QLabel("Some words")
    themes = ThemeManager(Screen(qapp, label), 10)
    themes.set_theme("light")
    label.show()
    before = label.sizeHint().height()
    themes.set_font_size(16)
    assert label.sizeHint().height() > before
    themes.set_theme("dark")
    assert themes.get_current_theme().font_size == 16                   # another theme keeps it


def test_the_typeface_comes_with_the_app(qapp):
    label = QLabel("Some words")
    ThemeManager(Screen(qapp, label)).set_theme("light")
    label.ensurePolished()
    assert QFontInfo(label.font()).family() == "Atkinson Hyperlegible Next"


def test_cancel_takes_back_what_was_only_tried(qapp):
    config = UIConfig()
    themes = ThemeManager(Screen(qapp), config.theme.font_size)
    themes.set_theme("light")
    window = SettingsWindow(config, themes)
    assert [window.theme.itemText(i) for i in range(window.theme.count())] == list(LABELS.values())
    window.theme.setCurrentText("Harbour")
    assert themes.current_theme == "harbour"
    window.reject()
    assert themes.current_theme == "light" and config.theme.name == "light"


def test_icons_made_under_one_theme_are_seen_under_the_next(qapp):
    themes = ThemeManager(Screen(qapp))
    themes.set_theme("light")
    icons = icon("search"), numbered("bell", 3)

    def lightest(i):
        picture = i.pixmap(48, 48).toImage()
        return max(picture.pixelColor(x, y).lightness() for x in range(picture.width()) for y in range(30, picture.height())
                   if picture.pixelColor(x, y).alpha() > 250)
    assert all(lightest(i) < 100 for i in icons)
    themes.set_theme("dark")
    assert all(lightest(i) > 200 for i in icons)


def test_each_theme_shows_its_colours_where_it_is_chosen(qapp):
    window = SettingsWindow(UIConfig(), ThemeManager(Screen(qapp)))
    pictures = [window.theme.itemIcon(i).pixmap(56, 40).toImage() for i in range(window.theme.count())]
    assert len({p.pixelColor(30, 12).name() for p in pictures}) == len(THEMES)
    assert swatch("a theme of before").isNull()


def test_labels_take_their_colours_from_the_theme():
    """A fixed colour is right on one theme and unreadable on another."""
    gui = Path(doc_explainer_ui.__file__).parent / "gui"
    fixed = [(f.name, line.strip()) for part in ("widgets", "windows") for f in (gui / part).rglob("*.py")
             for line in f.read_text().splitlines() if "setStyleSheet(" in line and re.search(r"#[0-9a-fA-F]{3,6}\b", line)]
    assert fixed == []
