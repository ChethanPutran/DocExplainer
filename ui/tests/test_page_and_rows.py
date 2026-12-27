"""What the places and larger windows share: the page and the rows of its lists (docs/design/d25-new-look.md, section 6)."""
import pytest
from PySide6.QtCore import QRect
from PySide6.QtGui import QColor, QImage, QPainter
from PySide6.QtWidgets import QStyleOptionViewItem, QTableWidget, QToolButton

from doc_explainer_ui.gui.styles.theme import THEMES, LightTheme, use
from doc_explainer_ui.gui.widgets.common.rows import GRIP, BarCell, TagCell, TitleCell, cell, make_rows
from doc_explainer_ui.gui.windows.library_window import LibraryWindow


@pytest.fixture
def table(qapp):
    t = QTableWidget(1, 0)
    make_rows(t, ("One",))
    yield t
    use(LightTheme())


def colours(table, kind, item):
    """The colours a cell is painted with."""
    table.setItem(0, 0, item)
    delegate, option = kind(table), QStyleOptionViewItem()
    option.rect, option.widget, option.font = QRect(0, 0, 240, 60), table, table.font()
    picture = QImage(240, 60, QImage.Format.Format_RGB32)
    picture.fill(0xffffff)
    painter = QPainter(picture)
    delegate.paint(painter, option, table.model().index(0, 0))
    painter.end()
    return {picture.pixelColor(x, y).name() for x in range(240) for y in range(60)}


@pytest.mark.parametrize("theme", [t() for t in THEMES], ids=lambda t: t.name)
def test_boxes_and_bars_have_the_colours_of_the_theme_in_use(table, theme):
    use(theme)
    assert QColor(theme.warning_soft).name() in colours(table, TagCell, cell("Failed", tone="warn"))
    assert QColor(theme.accent_soft).name() in colours(table, TagCell, cell("Reading", tone="good"))
    assert {QColor(theme.text_secondary).name(), QColor(theme.border_color).name()} <= colours(table, BarCell, cell("40%", share=0.4))


def test_a_bar_is_drawn_only_where_there_is_something_to_say(table):
    assert QColor(LightTheme.border_color).name() not in colours(table, BarCell, cell("", share=None))


def test_a_row_with_a_second_line_is_higher(table):
    option = QStyleOptionViewItem()
    option.font = table.font()

    def height(item):
        table.setItem(0, 0, item)
        return TitleCell(table).sizeHint(option, table.model().index(0, 0)).height()
    assert height(cell("Title", below="Someone, 2017", lead=GRIP)) > height(cell("Title"))


def test_the_second_line_is_said_aloud_too(table):
    from PySide6.QtCore import Qt
    assert cell("Title", below="Someone, 2017").data(Qt.ItemDataRole.AccessibleTextRole) == "Title, Someone, 2017"


def test_a_page_can_be_refreshed_and_closed_and_its_small_buttons_have_names(qapp):
    window, asked = LibraryWindow(), []
    window.refresh_requested.connect(lambda: asked.append(1))
    window.show()
    tools = {b.accessibleName(): b for b in window.findChildren(QToolButton) if b.accessibleName()}
    tools["Refresh"].click()
    tools["Close"].click()
    assert asked == [1] and not window.isVisible()


def test_the_icon_of_a_filled_button_is_seen_on_it(qapp):
    from doc_explainer_ui.gui.widgets.common.page import button
    use(LightTheme())
    picture = button("Compare", "grid", main=True).icon().pixmap(48, 48).toImage()
    seen = {picture.pixelColor(x, y).name() for x in range(48) for y in range(48) if picture.pixelColor(x, y).alpha() > 250}
    assert LightTheme.text_on_accent in seen and LightTheme.text_primary not in seen
