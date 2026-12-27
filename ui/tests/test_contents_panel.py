"""The panels beside the document: pages and table of contents on the left, the AI tutor on the right."""
from types import SimpleNamespace
from unittest.mock import MagicMock

import pymupdf
import pytest

from doc_explainer_ui.config import UIConfig
from doc_explainer_ui.gui.factories.viewer_factory import ViewerFactory
from doc_explainer_ui.gui.widgets.common.contents_panel import LIST, PAGES, ContentsPanel
from doc_explainer_ui.gui.managers import ShortcutManager
from doc_explainer_ui.gui.models.signals import UISignals
from doc_explainer_ui.gui.windows.main_window import MainWindow


def opened(path, qapp):
    viewer = ViewerFactory.create_viewer(str(path))
    viewer.resize(700, 500)
    viewer.show()
    assert viewer.load(str(path))
    panel = ContentsPanel()
    panel.resize(250, 500)
    panel.show()
    panel.set_viewer(viewer)
    for _ in range(5):                      # the pages get their size
        qapp.processEvents()
    return viewer, panel


@pytest.fixture
def paper(tmp_path):
    doc = pymupdf.open()
    for i in range(6):
        doc.new_page().insert_text((72, 72), f"Page number {i + 1}")
    doc[1].insert_text((72, 500), "2.1 Setup")
    doc.set_toc([[1, "1 Introduction", 1], [1, "2 Method", 2], [2, "2.1 Setup", 2, 490], [1, "3 Results", 5]])
    doc.save(str(tmp_path / "a.pdf"))
    return tmp_path / "a.pdf"


def lines(panel):
    def below(item):
        return [(item.text(0), item.text(1), [x for i in range(item.childCount()) for x in below(item.child(i))])]
    return [x for i in range(panel.tree.topLevelItemCount()) for x in below(panel.tree.topLevelItem(i))]


def current(panel):
    return panel.tree.currentItem().text(0)


def test_the_contents_of_a_pdf_are_a_tree_with_page_numbers(qapp, paper):
    _, panel = opened(paper, qapp)
    assert lines(panel) == [("1 Introduction", "1", []), ("2 Method", "2", [("2.1 Setup", "2", [])]), ("3 Results", "5", [])]
    assert panel.list_button.isChecked() and panel.stack.currentWidget() is panel.tree


def test_a_click_goes_to_the_heading_itself_and_scrolling_marks_where_the_reader_is(qapp, paper):
    viewer, panel = opened(paper, qapp)
    setup = panel.tree.topLevelItem(1).child(0)
    assert setup.data(0, 256).place[1] == pytest.approx(490, abs=1)      # from the top of the page
    panel.tree.itemClicked.emit(setup, 0)
    assert viewer.current_page == 2 and viewer.place()[1] > 480 and current(panel) == "2.1 Setup"
    viewer.go_to_page(4)
    assert current(panel) == "2.1 Setup"
    viewer.go_to_page(5)
    assert current(panel) == "3 Results"


def test_heights_are_read_right_from_links_by_name_too(qapp, tmp_path, paper):
    """LaTeX papers name their headings; PyMuPDF's get_toc() then measures from the bottom of the page."""
    doc = pymupdf.open(str(paper))
    xref = next(x for x in range(1, doc.xref_length()) if "2.1 Setup" in (doc.xref_get_key(x, "Title")[1] or ""))
    doc.xref_set_key(doc.pdf_catalog(), "Dests", f"<</setup [{doc[1].xref} 0 R /XYZ 72 {doc[1].rect.height - 490} null]>>")
    doc.xref_set_key(xref, "A", "null")
    doc.xref_set_key(xref, "Dest", "/setup")
    doc.save(str(tmp_path / "named.pdf"))
    _, panel = opened(tmp_path / "named.pdf", qapp)
    assert panel.tree.topLevelItem(1).child(0).data(0, 256).place == pytest.approx((2, 490), abs=1)


def test_a_closed_part_stays_closed_while_reading_inside_it(qapp, paper):
    viewer, panel = opened(paper, qapp)
    panel.tree.topLevelItem(1).setExpanded(False)
    viewer.go_to_page(3)
    assert current(panel) == "2 Method" and not panel.tree.topLevelItem(1).isExpanded()


def test_only_the_pages_in_sight_are_drawn_and_a_click_opens_one(qapp, paper, pump):
    viewer, panel = opened(paper, qapp)
    asked = []
    real = viewer.page_picture
    viewer.page_picture = lambda page, *a: asked.append(page) or real(page, *a)
    panel.resize(160, 260)
    panel.pages_button.click()
    pump(lambda: len(asked) >= 1 and not panel._draw_timer.isActive())
    assert panel.pages.count() == 6 and asked[0] == 1 and len(asked) < 6
    panel.pages.itemClicked.emit(panel.pages.item(3))
    assert viewer.current_page == 4 and panel.pages.currentRow() == 3


def test_locked_pages_cannot_be_opened_until_they_unlock(qapp, paper):
    viewer, panel = opened(paper, qapp)
    viewer.set_unlocked(1)
    assert [panel.tree.topLevelItem(i).isDisabled() for i in range(3)] == [False, True, True]
    panel.tree.itemClicked.emit(panel.tree.topLevelItem(2), 0)
    assert viewer.current_page == 1 and viewer.page_picture(2, panel.THUMB) is None
    viewer.set_unlocked(None)
    assert not panel.tree.topLevelItem(2).isDisabled()


def test_a_pdf_without_contents_says_so_and_takes_the_headings_the_server_found(qapp, tmp_path):
    doc = pymupdf.open()
    for i in range(3):
        doc.new_page().insert_text((72, 300), f"{i + 1} Heading {i + 1}")
    doc.save(str(tmp_path / "b.pdf"))
    viewer, panel = opened(tmp_path / "b.pdf", qapp)
    assert "no table of contents" in panel.note.text() and panel.stack.currentWidget() is panel.note
    viewer.set_sections([SimpleNamespace(title=f"{i + 1} Heading {i + 1}", depth=1, page_start=i + 1) for i in range(3)])
    assert [title for title, *_ in lines(panel)] == ["1 Heading 1", "2 Heading 2", "3 Heading 3"]
    panel.tree.itemClicked.emit(panel.tree.topLevelItem(1), 0)
    assert viewer.current_page == 2


@pytest.mark.parametrize("name, text", [
    ("a.html", "<h1>One</h1>" + "<p>x</p>" * 80 + "<h2>Two</h2>" + "<p>y</p>" * 80 + "<h1>Three</h1>" + "<p>z</p>" * 80),
    ("a.md", "# One\n" + "x\n" * 80 + "```\n# a comment\n```\n## Two\n" + "y\n" * 80 + "# Three\n" + "z\n" * 80)], ids=["html", "markdown"])
def test_documents_without_pages_show_their_headings(qapp, tmp_path, name, text):
    (tmp_path / name).write_text(text)
    viewer, panel = opened(tmp_path / name, qapp)
    panel.show_view(PAGES)
    assert not panel.pages_button.isEnabled() and panel.stack.currentWidget() is panel.tree
    assert lines(panel) == [("One", "", [("Two", "", [])]), ("Three", "", [])]
    panel.tree.itemClicked.emit(panel.tree.topLevelItem(1), 0)
    assert current(panel) == "Three" and viewer.section_at_position([(1, "One"), (3, "Three")]) == 3
    viewer._text_widget().verticalScrollBar().setValue(0)
    assert current(panel) == "One"


def test_closing_the_document_empties_the_panel(qapp, paper):
    viewer, panel = opened(paper, qapp)
    viewer.clear()
    panel.set_viewer(None)
    assert panel._wanted == LIST and panel.pages.count() == 0 and "Open a document" in panel.note.text()


@pytest.fixture
def window(qapp):
    config = UIConfig()
    config.voice.output_enabled, config.indexing.mode = False, "all"

    def make():
        w = MainWindow(MagicMock(read_to=lambda path: 0), MagicMock(), ShortcutManager(), MagicMock(), UISignals(), config)
        w.show()
        made.append(w)
        return w

    made = []
    make.config = config
    yield make
    for w in made:
        w.close()


def test_the_window_shows_the_contents_of_the_document_in_front(window, paper):
    w = window()
    w.open_document(str(paper))
    assert w.contents.tree.topLevelItemCount() == 3 and w.contents_dock.isVisible()
    w.toolbar.contents_action.trigger()
    assert w.contents_dock.isHidden()
    w._close_tab(0)
    assert w.contents.viewer is None and w.contents.tree.topLevelItemCount() == 0


def test_a_document_without_contents_is_given_the_servers_headings_once_ready(window, tmp_path):
    doc = pymupdf.open()
    doc.new_page()
    doc.save(str(tmp_path / "b.pdf"))
    w = window()
    w.window_manager.load_sections = lambda d, done: done([SimpleNamespace(title="Found", depth=1, page_start=1)])
    w.open_document(str(tmp_path / "b.pdf"))
    assert w.contents.tree.topLevelItemCount() == 0
    w.window_manager.register_document_async.call_args.kwargs["on_done"]("d1")
    assert w.contents.tree.topLevelItem(0).text(0) == "Found"


def test_the_tutor_closes_with_its_own_button_and_opens_again(window):
    w = window()
    button = w.toolbar.toggle_sidebar_action
    assert w.dock.isVisible() and button.isChecked() and button.shortcut().toString() == "Ctrl+B"
    w.dock.titleBarWidget().close_button.click()
    assert w.dock.isHidden() and not button.isChecked()
    button.trigger()
    assert w.dock.isVisible() and button.isChecked()
    w.dock.titleBarWidget().close_button.click()
    w.signals.explain_requested.emit("d1", "text", 1, 0)          # its answer must be seen
    assert w.dock.isVisible() and button.isChecked()


def test_the_tutor_starts_closed_when_the_settings_say_so(window):
    window.config.sidebar.visible = False
    w = window()
    assert w.dock.isHidden() and not w.toolbar.toggle_sidebar_action.isChecked()
