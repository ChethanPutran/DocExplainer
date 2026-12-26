"""Opening, reopening and deleting EPUB books in the app."""
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from PySide6.QtWidgets import QLabel, QMessageBox

from doc_explainer_ui.config import UIConfig
from doc_explainer_ui.gui.managers.window_manager import WindowManager
from doc_explainer_ui.gui.models.signals import UISignals
from doc_explainer_ui.gui.utils import epub_book
from doc_explainer_ui.gui.utils.background import Background
from doc_explainer_ui.gui.utils.recent_files import RecentFiles
from doc_explainer_ui.gui.utils.url_download import download
from doc_explainer_ui.gui.widgets.viewers.highlights import HighlightStore
from doc_explainer_ui.gui.windows import main_window as mw
from doc_explainer_ui.gui.windows.mode_dialog import ModeDialog
from test_epub_book import HINDI, make_epub
from test_window_manager_windows import setup

YES, NO = QMessageBox.StandardButton.Yes, QMessageBox.StandardButton.No


@pytest.fixture(autouse=True)
def folder(tmp_path, monkeypatch):
    monkeypatch.setattr(epub_book, "BOOKS", tmp_path / "books")


@pytest.fixture
def app(qapp, tmp_path, monkeypatch):
    said, answers = [], []
    for kind in ("warning", "critical", "information"):
        monkeypatch.setattr(mw.QMessageBox, kind, staticmethod(lambda *a: said.append(a[2])))
    monkeypatch.setattr(mw.QMessageBox, "question", staticmethod(lambda *a: said.append(a[2]) or answers.pop(0)))
    config = UIConfig()
    config.voice.enabled = config.voice.output_enabled = False
    config.indexing.mode, config.knowledge.build_graph = "all", "always"
    wm = object.__new__(WindowManager)
    wm.logger, wm.config, wm._bg = SimpleNamespace(info=lambda *a: None), config, Background()
    wm.recents, wm._paper_files, wm.sent = RecentFiles(tmp_path / "recent.json"), {}, []
    wm.register_document_async = lambda p, **k: wm.sent.append(p)
    wm.show_document = lambda d: None
    wm.load_sections = lambda *a: None
    wm.main_window = w = mw.MainWindow(wm, SimpleNamespace(toggle_theme=lambda: None), SimpleNamespace(register_action=lambda *a, **k: None),
                                       None, UISignals(), config)
    w.resize(1000, 700)
    w.show()
    yield SimpleNamespace(w=w, wm=wm, said=said, answers=answers, tabs=w.tabs, config=config)
    w.close()


def test_a_book_opens_as_a_pdf_under_its_title(app, tmp_path, pump):
    epub = make_epub(tmp_path / "file 17.epub")
    app.w.open_document(epub)
    assert pump(lambda: app.tabs.count() == 1)
    viewer = app.tabs.widget(0)
    assert app.tabs.tabText(0) == "A Book of Tests" and app.wm.sent == [viewer.current_path] and viewer.current_path.endswith(".pdf")
    assert any(x.text() == f"Page 2 of {len(viewer.doc)} in this copy" for x in viewer.findChildren(QLabel)) and [o.title for o in viewer.outline()][:1] == ["Chapter 1"]
    app.w._fill_recent_menu()
    assert app.w.toolbar.recent_menu.actions()[0].text() == "A Book of Tests" and app.said == []
    Path(epub).rename(tmp_path / "moved.epub")
    app.w.open_document(str(tmp_path / "moved.epub"))                                            # the same book: its tab, no second copy
    assert pump(lambda: "already open" in app.w.statusBar().currentMessage()) and app.tabs.count() == 1


def test_a_broken_book_is_a_sentence_and_no_tab(app, tmp_path, pump):
    (tmp_path / "x.epub").write_text("no")
    app.w.open_document(str(tmp_path / "x.epub"))
    assert pump(lambda: app.said) and "not an EPUB" in app.said[0] and app.tabs.count() == 0 and app.wm.sent == []


def test_a_book_with_damaged_text_is_for_reading_only(app, tmp_path, pump):
    epub = make_epub(tmp_path / "x.epub", text=HINDI)
    app.answers += [NO, YES]
    app.w.open_document(epub)
    assert pump(lambda: len(app.said) == 1) and "Devanagari" in app.said[0] and app.tabs.count() == 0
    app.w.open_document(epub)
    assert pump(lambda: app.tabs.count() == 1)
    viewer = app.tabs.widget(0)
    assert app.wm.sent == [] and "Devanagari" in viewer.ai_note and viewer.tab_state == "warning"
    shown = " ".join(x.text() for x in app.w.sidebar.findChildren(QLabel))
    assert "Devanagari" in shown and "appear here when it is ready" not in shown
    app.w.open_document(viewer.current_path)                                                      # from Recent: neither asked nor sent
    assert app.wm.sent == [] and len(app.said) == 2


def test_formulas_are_mentioned_once(app, tmp_path, pump):
    epub = make_epub(tmp_path / "x.epub", chapters=2, extra='<p><math xmlns="http://www.w3.org/1998/Math/MathML"><mi>a</mi></math></p>')
    app.w.open_document(epub)
    assert pump(lambda: app.tabs.count() == 1) and len(app.said) == 1 and "2 formulas" in app.said[0]
    app.w._close_tab(0)
    app.w.open_document(epub)
    assert pump(lambda: app.tabs.count() == 1) and len(app.said) == 1


def test_a_book_opened_for_a_paper_belongs_to_the_paper(app, tmp_path, pump):
    epub, paper = make_epub(tmp_path / "x.epub"), {"title": "T"}
    app.wm._paper_files[epub] = paper
    app.w.open_document(epub)
    assert pump(lambda: app.tabs.count() == 1) and app.wm._paper_files == {app.tabs.widget(0).current_path: paper}


def test_for_a_book_as_i_read_is_chosen_beforehand(app, tmp_path, monkeypatch, pump):
    assert ModeDialog("a", True, 10, None, True).mode() == "as_read" and ModeDialog("a", True, 10).mode() == "interactive"
    asked = []
    app.config.indexing.mode = "ask"
    monkeypatch.setattr(mw, "ask_mode", lambda *a: asked.append((a[0], a[4])) or ("all", False))
    app.w.open_document(make_epub(tmp_path / "x.epub"))
    assert pump(lambda: app.wm.sent) and asked == [("A Book of Tests", True)]


def test_a_link_to_a_book_is_downloaded_as_one(tmp_path):
    serve = httpx.MockTransport(lambda r: httpx.Response(200, content=b"PK", headers={"content-type": "application/epub+zip"}))
    assert download("https://example.org/get/17", tmp_path, 5, transport=serve).endswith("17.epub")


# ----------------------------------------------------------------------------- deleting
@pytest.mark.parametrize("answer", [YES, NO])
def test_deleting_a_book_asks_about_its_copy_and_names_the_highlights(qapp, tmp_path, monkeypatch, pump, answer):
    epub = make_epub(tmp_path / "x.epub")
    copy = epub_book.prepare(epub).path
    HighlightStore(copy).save([{"page": 0}, {"page": 1}])
    asked = []
    monkeypatch.setattr(QMessageBox, "question", staticmethod(lambda *a: asked.append(a[2]) or answer))
    wm, _ = setup(tmp_path)
    wm.recents.link("d1", copy)
    wm.show_library()
    assert pump(lambda: wm.library_window.table.rowCount() == 1)
    wm.delete_from_library("d1")
    assert pump(lambda: asked) and "2 highlights" in asked[0] and "A Book of Tests" in asked[0]
    gone = answer == YES
    assert Path(copy).exists() is not gone and bool(list(HighlightStore.folder.glob("*.json"))) is not gone and Path(epub).exists()


def test_deleting_another_document_asks_nothing_about_its_file(qapp, tmp_path, monkeypatch, pump):
    own = tmp_path / "own.pdf"
    own.write_bytes(b"%PDF")
    monkeypatch.setattr(QMessageBox, "question", staticmethod(lambda *a: pytest.fail("asked")))
    wm, _ = setup(tmp_path)
    wm.recents.link("d1", str(own))
    wm.show_library()
    assert pump(lambda: wm.library_window.table.rowCount() == 1)
    wm.delete_from_library("d1")
    assert pump(lambda: wm.library_window.table.rowCount() == 0) and own.exists()
