"""Long documents are processed as they are read, and the PDF viewer knows which page is on screen."""
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import fitz
import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QMainWindow, QPushButton, QTabWidget, QVBoxLayout, QWidget

from doc_explainer_ui.config import UIConfig
from doc_explainer_ui.gui.managers.theme_manager import ThemeManager
from doc_explainer_ui.gui.managers.window_manager import WindowManager
from doc_explainer_ui.gui.utils.background import Background
from doc_explainer_ui.gui.widgets.common.model_table import ModelTable
from doc_explainer_ui.gui.widgets.common.toolbar import MainToolbar
from doc_explainer_ui.gui.widgets.viewers import PDFViewer
from doc_explainer_ui.gui.windows.settings_window import ModelPage, SettingsWindow


def manager(mode="as_read", done=10, total=50):
    wm = object.__new__(WindowManager)
    wm.config = UIConfig()
    wm.config.indexing.mode = mode
    wm._pages, wm._indexing, wm._index_stopped, wm._last_page = {"d": (done, total)}, set(), set(), {}
    wm.asked = []
    wm.index_up_to = lambda doc, page, asked=True: wm.asked.append(page)
    return wm


def read(wm, *pages):
    for page in pages:
        wm.reading("d", page)
    return wm.asked


def test_more_pages_are_processed_when_the_reader_stays_near_the_end_of_what_is_done():
    assert read(manager(), 3, 3, 3) == []
    assert read(manager(), 9, 9) == [20]
    assert read(manager(), 34, 34) == [34]                # jumped far ahead: up to where they are


def test_flipping_past_a_page_or_choosing_all_or_a_finished_document_processes_nothing_more():
    assert read(manager(), 40, 2) == []
    assert read(manager(mode="all"), 9, 9) == []
    assert read(manager(done=50), 49, 49) == []


def test_scrolling_a_pdf_moves_the_current_page(qapp, pump, tmp_path):
    doc = fitz.open()
    for _ in range(4):
        doc.new_page()
    doc.save(tmp_path / "a.pdf")
    viewer = PDFViewer()
    viewer.load(str(tmp_path / "a.pdf"))
    viewer.resize(700, 500)
    viewer.show()
    bar = viewer.scroll_area.verticalScrollBar()
    assert pump(lambda: bar.maximum() > 0)
    bar.setValue(bar.maximum())
    assert viewer.get_current_page() == 4
    bar.setValue(0)
    assert viewer.get_current_page() == 1
    viewer.close()


def four_pages(tmp_path):
    doc = fitz.open()
    for n in range(1, 5):
        doc.new_page().insert_text((72, 100), f"Alpha beta gamma on page{n}", fontsize=14)
    doc.save(tmp_path / "b.pdf")
    viewer = PDFViewer()
    viewer.load(str(tmp_path / "b.pdf"))
    return viewer


def test_locked_pages_are_hidden_from_view_and_search_until_the_reader_finishes(qapp, tmp_path):
    viewer = four_pages(tmp_path)
    viewer.set_unlocked(1)
    assert not viewer.find("page3") and not viewer.go_to_page(2)
    assert viewer._label(1).pixmap().isNull() and "Locked" in viewer._label(1).text()

    asked = []
    viewer.page_finished.connect(asked.append)
    viewer.set_doc_id("d")
    viewer.findChildren(QPushButton, "finishPage")[-1].click()      # earlier ones are being deleted
    assert asked == [1]

    viewer.set_unlocked(3)
    assert viewer.find("page3") and not viewer.find("page4")
    viewer.set_unlocked(4)
    assert viewer.unlocked is None and viewer.find("page4")
    viewer.close()


def test_text_can_be_selected_on_a_page(qapp, tmp_path):
    viewer = four_pages(tmp_path)
    viewer.select(0, 2, 1)
    assert viewer.get_selected_text() == "beta gamma"
    text, page, what = viewer._context_target(viewer.rect().center())
    assert (text, page, what) == ("beta gamma", 1, "selection")
    viewer.close()


def test_finishing_a_page_processes_the_next_one_only(qapp):
    wm = manager(mode="interactive", done=1, total=4)
    wm.finish_page("d", 1)
    wm.finish_page("d", 3)                  # a stale button does nothing
    assert wm.asked == [2]


def test_asking_for_the_page_again_goes_on_with_a_paused_job(qapp, pump):
    """ISS-0078: the button was dead, and only Job status could go on."""
    wm = manager(mode="interactive", done=1, total=4)
    del wm.index_up_to                                       # the real one
    wm._index_paused, wm._structures, asked, shown, states = set(), {}, [], [], ["paused"]
    wm._bg, wm._status, wm.refresh_learning = Background(), lambda *a: None, lambda d: None
    viewer = SimpleNamespace(set_unlocked=lambda pages, busy=False: shown.append((pages, busy)), index_mode="interactive")
    wm.main_window = SimpleNamespace(viewer_for=lambda d: viewer, focus_document=lambda d: False)

    def index_pages(d, page):
        asked.append(page)
        if len(asked) == 2:
            states.append("succeeded")                       # the service resumed it
        return page

    def wait_for(job, emit, cancel):
        while states[-1] == "paused":
            emit(SimpleNamespace(state="paused"))
            time.sleep(0.01)
        return SimpleNamespace(doc_id="d", pages=4, indexed_pages=2)

    wm.client, wm._wait_for = SimpleNamespace(index_pages=index_pages), wait_for
    wm.finish_page("d", 1)
    assert shown == [(1, True)]
    assert pump(lambda: shown[-1] == (1, False))             # paused: the button can be pressed again
    wm.finish_page("d", 1)
    assert pump(lambda: wm.pages_of("d") == (2, 4)) and asked == [2, 2]
    assert shown == [(1, True), (1, False), (2, False)] and not wm._indexing and not wm._index_paused


def test_selecting_down_a_column_does_not_pick_up_the_other_one(qapp, tmp_path):
    doc = fitz.open()
    page = doc.new_page()
    for n, y in enumerate((100, 118)):
        page.insert_text((50, y), f"left{n} words", fontsize=11)
        page.insert_text((320, y), f"right{n} words", fontsize=11)
    doc.save(tmp_path / "c.pdf")
    viewer = PDFViewer()
    viewer.load(str(tmp_path / "c.pdf"))
    viewer.select(0, 0, 3)
    assert viewer.get_selected_text() == "left0 words left1 words"
    viewer.close()


def test_a_page_is_drawn_with_the_screens_real_pixels(qapp, tmp_path, monkeypatch):
    monkeypatch.setattr(PDFViewer, "devicePixelRatioF", lambda self: 2.0)
    viewer = four_pages(tmp_path)
    pixmap = viewer._page_pixmap(0)                      # (the label hands it back rescaled to the test screen)
    assert pixmap.devicePixelRatio() == 2.0
    assert pixmap.width() == pytest.approx(595 * viewer.zoom * 2, abs=3)
    assert pixmap.deviceIndependentSize().width() == pytest.approx(595 * viewer.zoom, abs=2)
    viewer.close()


def listed(name, input_price=None, output_price=None, vision=None, context=0, levels=None):
    return SimpleNamespace(id=name, input_price=input_price, output_price=output_price, vision=vision, context=context, reasoning_levels=levels)


def test_models_are_listed_with_prices_and_can_be_searched_sorted_and_picked(qapp, pump):
    provider = SimpleNamespace(name="r", default_model="b/text", key_env="K", key_set=True)
    models = [listed("a/big", 10.0, 30.0, True, 200_000), listed("b/text", 0.021, 0.063, False), listed("c/free", 0.0, 0.0, True), listed("d/unknown")]
    page = ModelPage(SimpleNamespace(llm_models=lambda p: models,
                                     get_llm=lambda: SimpleNamespace(provider="r", model="b/text", providers=[provider], env_override=[])))
    table = page.table
    assert pump(lambda: table.table.rowCount() == 4)
    assert "$0.021 in, $0.063 out" in page.status.text()
    assert table.shown() == ["c/free", "b/text", "a/big", "d/unknown"]             # the cheapest in total first, unknown last
    assert [table.table.item(2, c).text() for c in range(6)] == ["a/big", "$10.00", "$30.00", "$40.00", "yes", "200K"]
    table.table.sortItems(1)                                     # by number, not by text; unknown prices last
    assert table.shown() == ["c/free", "b/text", "a/big", "d/unknown"]
    table.table.selectRow(1)
    assert not table.use_vision.isEnabled()                      # it cannot read pictures
    table.use_text.click()
    assert page.model.currentText() == "b/text"
    table.only_vision.setChecked(True)
    assert table.shown() == ["c/free", "a/big"] and not table.use_text.isEnabled()
    table.search.setText("BIG")
    assert table.shown() == ["a/big"]
    table.table.selectRow(2)
    table.use_vision.click()
    assert page.vision.currentText() == "a/big" and page.vision.findText("b/text") < 0


def test_models_sort_by_what_the_reader_chooses(qapp):
    table = ModelTable()
    table.set_models([listed("a", 3.0, 1.0), listed("b", 1.0, 2.0), listed("c", 2.0, 0.5), listed("d")])
    orders = {}
    for i in range(table.sort.count()):
        table.sort.setCurrentIndex(i)
        orders[table.sort.itemText(i)] = "".join(table.shown())
    assert orders == {"Total cost": "cbad", "Input cost": "bcad", "Output cost": "cabd", "Name": "abcd"}
    table.table.horizontalHeader().setSortIndicator(1, Qt.SortOrder.AscendingOrder)          # a click on a column's title
    assert table.sort.currentText() == "Input cost"


def test_the_reasoning_level_offers_what_the_model_takes_and_is_applied(qapp, pump):
    provider = SimpleNamespace(name="r", default_model="a/low", key_env="K", key_set=True)
    info = SimpleNamespace(provider="r", model="a/low", reasoning_level="low", providers=[provider], env_override=[])
    asked = []
    page = ModelPage(SimpleNamespace(llm_models=lambda p: [listed("a/low", levels=["none", "low"]), listed("b/plain", levels=[]), listed("c/any")],
                                     get_llm=lambda: info, set_llm=lambda p, m, **k: asked.append((m, k)) or info))
    offered = lambda: [page.reasoning.itemData(i) for i in range(page.reasoning.count())]  # noqa: E731
    assert pump(lambda: offered() == [None, "none", "low"]) and page.reasoning.currentData() == "low"
    page.model.setEditText("b/plain")
    assert offered() == [None] and not page.reasoning.isEnabled()
    page.model.setEditText("c/any")                      # the provider does not say: all of them
    assert len(offered()) == 8
    page.reasoning.setCurrentIndex(page.reasoning.findData("high"))
    page.apply_button.click()
    assert pump(lambda: asked) and asked == [("c/any", {"reasoning_level": "high"})]


def test_the_buttons_of_the_model_page_are_never_squeezed(qapp, pump, monkeypatch):
    client = SimpleNamespace(get_llm=lambda: SimpleNamespace(provider="r", model="m", env_override=[], providers=[
        SimpleNamespace(name="r", default_model="m", key_env="K", key_set=True)]), llm_models=lambda p: [listed("m")])
    window = SettingsWindow(UIConfig(), MagicMock(get_theme_names=lambda: []), client=client)
    tabs = window.findChild(QTabWidget)
    tabs.setCurrentIndex(tabs.count() - 1)
    window.show()
    window.resize(620, 420)
    page = window.findChild(ModelPage)
    assert pump(lambda: page.table.table.rowCount() == 1)
    assert all(b.height() >= b.sizeHint().height() for b in (page.load_button, page.apply_button))
    window.close()


def test_the_model_page_shows_the_choice_and_applies_it(qapp, pump):
    provider = SimpleNamespace(name="openrouter", default_model="a/b", key_env="K", key_set=True)
    info = lambda model: SimpleNamespace(provider="openrouter", model=model, providers=[provider], env_override=[])
    asked = []
    client = SimpleNamespace(llm_models=lambda p: [listed("a/b"), listed("c/d"), listed("e/f")], get_llm=lambda: info("a/b"), set_llm=lambda p, m: asked.append((p, m)) or info(m))
    page = ModelPage(client)
    assert pump(lambda: page.apply_button.isEnabled())
    assert pump(lambda: page.model.count() == 3)          # listed without pressing anything
    assert page.model.currentText() == "a/b"
    page.model.setEditText("c/d")
    page.apply_button.click()
    assert pump(lambda: asked and page.apply_button.isEnabled())
    assert asked == [("openrouter", "c/d")]


def test_a_stopped_server_is_said_plainly_and_can_be_retried(qapp, pump):
    provider = SimpleNamespace(name="airouter", default_model="a/b", key_env="K", key_set=True)
    up = []

    def get_llm():
        if not up:
            raise ConnectionError("Cannot reach the service")
        return SimpleNamespace(provider="airouter", model="a/b", providers=[provider], env_override=[])

    page = ModelPage(SimpleNamespace(get_llm=get_llm, llm_models=lambda p: [listed("a/b")]))
    assert pump(lambda: "did not answer" in page.status.text()) and page.load_button.isEnabled()
    up.append(1)
    page.load_button.click()
    assert pump(lambda: page.provider.currentText() == "airouter")


def test_selecting_does_not_render_the_pdf_again(qapp, tmp_path, monkeypatch):
    viewer = four_pages(tmp_path)
    monkeypatch.setattr(viewer, "_page_pixmap", lambda i: pytest.fail("rendered again"))
    clean = viewer._label(0).pixmap().toImage()
    viewer.select(0, 0, 2)
    assert viewer._label(0).pixmap().toImage() != clean
    viewer.clear_selection()
    assert viewer._label(0).pixmap().toImage() == clean
    viewer.close()


@pytest.mark.parametrize("theme", ["", "light"])
@pytest.mark.parametrize("width", [1300, 900, 700])
def test_settings_and_theme_stay_visible_in_a_narrower_window(qapp, pump, width, theme):
    if theme:                                                # as in the app: its buttons are wider
        ThemeManager(qapp).set_theme(theme)
    window = QMainWindow()
    toolbar = MainToolbar()
    centre = QWidget()                                       # as in the app: the places at the left edge, the bar above the document
    column = QVBoxLayout(centre)
    column.setContentsMargins(0, 0, 0, 0)
    column.addWidget(toolbar)
    column.addStretch()
    window.setCentralWidget(centre)
    window.addToolBar(Qt.ToolBarArea.LeftToolBarArea, toolbar.rail)
    window.resize(1400, 700)
    window.show()
    window.resize(width, 700)

    def visible(action):
        button = toolbar.widgetForAction(action)
        return button.isVisible() and button.parent().rect().contains(button.geometry())

    assert pump(lambda: window.width() == width and all(visible(a) for a in (toolbar.settings_action, toolbar.theme_action, toolbar.jobs_action,
                                                                             toolbar.export_action, toolbar.toggle_sidebar_action)))
    tutor = toolbar.widgetForAction(toolbar.toggle_sidebar_action)
    assert toolbar.width() - tutor.geometry().right() < 20      # at the right end, above its panel
    window.resize(2000, 700)                                 # names come back when there is room again
    assert pump(lambda: toolbar.toolButtonStyle() == Qt.ToolButtonStyle.ToolButtonTextUnderIcon)
    window.close()
