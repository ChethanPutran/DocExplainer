"""The ribbon (docs/design/d25-new-look.md, section 2): how far the reader has read, beside the page, in the Library and in the queue."""
from types import SimpleNamespace

import pytest
from PySide6.QtCore import QPoint, Qt
from PySide6.QtGui import QColor
from PySide6.QtTest import QTest

from doc_explainer_ui.gui.managers.theme_manager import ThemeManager
from doc_explainer_ui.gui.utils.recent_files import RecentFiles
from doc_explainer_ui.gui.widgets.common.ribbon import RibbonRail, read_on, told
from doc_explainer_ui.gui.windows import main_window as mw
from doc_explainer_ui.gui.windows.library_window import LibraryWindow
from test_reopen_tabs import files, start             # noqa: F401 (fixtures)


@pytest.mark.parametrize("mark, page, new", [
    (0, 1, 1), (0, 5, 5),       # the first look at a document
    (4, 5, 5), (4, 6, 6),       # reading on; two pages can be in sight
    (4, 4, 4), (4, 1, 4),       # looking something up further back
    (4, 11, 4),                 # looking at the references
])
def test_it_follows_who_reads_on_and_nobody_else(mark, page, new):
    assert read_on(mark, page) == new


def test_it_is_kept_on_this_computer_and_goes_with_the_document(tmp_path):
    kept = RecentFiles(tmp_path / "recent.json")
    kept.link("d1", str(tmp_path / "a.pdf"))
    kept.set_read_to(str(tmp_path / "a.pdf"), 4, 12)
    again = RecentFiles(tmp_path / "recent.json")
    assert again.read_to(str(tmp_path / "a.pdf")) == (4, 12)
    assert again.read_to(None) == again.read_to(str(tmp_path / "b.pdf")) == (0, 0)
    again.forget_document("d1")
    assert RecentFiles(tmp_path / "recent.json").read_to(str(tmp_path / "a.pdf")) == (0, 0)


@pytest.fixture
def reading(start, files, pump, monkeypatch):               # noqa: F811
    wm = start(str(files / "book.pdf"))
    window = wm.main_window
    window._tabs_timer.stop()
    app = SimpleNamespace(applicationState=lambda: app.state, state=Qt.ApplicationState.ApplicationActive)
    monkeypatch.setattr(mw, "QApplication", app)
    viewer = window.tabs.currentWidget()
    pump(lambda: viewer.scroll_area.verticalScrollBar().maximum() > 0)

    def stay(page, looks=2):
        viewer.go_to_page(page)
        for _ in range(looks):
            window._move_ribbon()
        return viewer.rail.mark
    return SimpleNamespace(wm=wm, window=window, viewer=viewer, stay=stay, app=app, path=str(files / "book.pdf"))


def test_it_moves_when_the_reader_stays_on_a_page(reading):
    assert reading.stay(1) == 1
    assert reading.stay(2, looks=1) == 1                    # only passing
    assert reading.stay(2) == 2
    assert reading.stay(8) == 2 and reading.stay(1) == 2
    assert reading.wm.recents.read_to(reading.path) == (2, 8)


def test_it_stays_when_the_reader_is_in_another_program(reading):
    reading.stay(1)
    reading.app.state = Qt.ApplicationState.ApplicationInactive
    assert reading.stay(2) == 1


def test_the_reader_can_put_it_anywhere(reading):
    reading.stay(1)
    reading.viewer.go_to_page(6)
    menu = reading.viewer._build_menu(QPoint(200, 200))
    [here] = [a for a in menu.actions() if a.text().startswith("I have read to page")]
    here.trigger()
    page = reading.viewer.rail.mark
    assert here.text() == f"I have read to page {page}" and page > 1
    assert reading.wm.recents.read_to(reading.path) == (page, 8)


def test_a_click_beside_the_page_goes_there(qapp):
    rail, went = RibbonRail(), []
    rail.resize(14, 400)
    rail.page_chosen.connect(went.append)
    rail.show_place(8, 3, 4)
    for y in (1, 201, 399):
        QTest.mouseClick(rail, Qt.MouseButton.LeftButton, pos=QPoint(7, y))
    assert went == [1, 5, 8]
    assert "Read to page 3 of 8" in rail.toolTip()


def test_the_part_that_was_read_has_the_colour_of_the_ribbon(qapp):
    themes = ThemeManager(SimpleNamespace(setPalette=qapp.setPalette, setStyleSheet=lambda css: None))
    for name in themes.get_theme_names():
        themes.set_theme(name)
        rail = RibbonRail()
        rail.resize(14, 400)
        rail.show_place(8, 4, 1)
        picture, ribbon = rail.grab().toImage(), QColor(themes.get_current_theme().ribbon)
        assert picture.pixelColor(7, 150) == ribbon and picture.pixelColor(7, 300) != ribbon, name


def test_the_library_says_how_far_each_document_was_read(qapp):
    window = LibraryWindow()
    window.set_documents([{"doc_id": "a", "title": "A", "uploaded_at": "2026-12-02", "read_to": (4, 12)},
                          {"doc_id": "b", "title": "B", "uploaded_at": "2026-12-01", "read_to": (0, 0)}])
    assert [window.table.item(r, 1).text() for r in range(2)] == ["Read to page 4 of 12", ""]
    assert told(0, 12) == ""
