"""The documents that were open when the app was left are open again next time, where the reader was in them."""
from types import SimpleNamespace

import pymupdf
import pytest

from doc_explainer_ui.config import UIConfig
from doc_explainer_ui.gui.managers.window_manager import WindowManager
from doc_explainer_ui.gui.models.signals import UISignals
from doc_explainer_ui.gui.utils.recent_files import RecentFiles
from doc_explainer_ui.gui.windows import main_window as mw


@pytest.fixture
def files(tmp_path):
    doc = pymupdf.open()
    for n in range(1, 9):
        page = doc.new_page()
        page.insert_text((72, 72), f"Page {n}")
    doc.save(str(tmp_path / "book.pdf"))
    (tmp_path / "notes.txt").write_text("\n".join(f"line {i}" for i in range(400)))
    return tmp_path


@pytest.fixture
def start(qapp, tmp_path, monkeypatch):
    """``start()`` = the app starting: a new window that shares only the file on disk with the one before."""
    dialogs, windows = [], []
    for kind in ("warning", "critical"):
        monkeypatch.setattr(mw.QMessageBox, kind, staticmethod(lambda *a: dialogs.append(a[1:])))
    config = UIConfig()
    config.voice.enabled = config.voice.output_enabled = False
    config.indexing.mode = "all"

    def make(path=None, unlocked=None):
        wm = object.__new__(WindowManager)
        wm.logger, wm.config = SimpleNamespace(info=lambda *a: None), config
        wm.recents = RecentFiles(tmp_path / "state" / "recent.json")
        wm.registered = {}
        wm.register_document_async = lambda p, **k: wm.registered.update({p: k})
        wm.show_document = lambda d: None
        wm.load_sections = lambda *a: None
        wm.main_window = w = mw.MainWindow(wm, SimpleNamespace(toggle_theme=lambda: None),
                                           SimpleNamespace(register_action=lambda *a, **k: None), None, UISignals(), config)
        w.resize(1000, 700)
        w.show()
        windows.append(w)
        wm.open_at_start(path)
        return wm

    make.config, make.dialogs = config, dialogs
    yield make
    for w in windows:
        w.close()


def names(wm):
    tabs = wm.main_window.tabs
    return [tabs.tabText(i) for i in range(tabs.count())]


def test_the_open_documents_come_back_where_the_reader_was(start, files, pump):
    first = start()
    w = first.main_window
    w.open_document(str(files / "book.pdf"))
    w.open_document(str(files / "notes.txt"))
    notes = w.tabs.widget(1)
    pump(lambda: False, timeout=0.2)
    notes.go_to_place((1500,))
    w.tabs.setCurrentIndex(0)
    pump(lambda: False, timeout=0.2)
    book = w.tabs.widget(0)
    book.go_to_place((5, 100.0))
    assert book.place()[0] == 5
    was = book.place(), notes.place()
    w.close()

    w = start().main_window
    assert names(w.window_manager) == ["book.pdf", "notes.txt"] and w.tabs.currentIndex() == 0
    book, notes = w.tabs.widget(0), w.tabs.widget(1)
    assert pump(lambda: book.resume_at is None)
    assert book.place()[0] == 5 and book.place()[1] == pytest.approx(was[0][1], abs=3) and book.current_page == 5
    assert notes.resume_at == was[1]                                   # not looked at yet: its place is kept, not lost
    w.close()

    w = start().main_window
    w.tabs.setCurrentIndex(1)
    notes = w.tabs.widget(1)
    assert pump(lambda: notes.resume_at is None)
    assert abs(notes.place()[0] - was[1][0]) < 30                       # within a few lines, also after three starts


def test_a_document_that_was_closed_stays_closed_and_a_crash_loses_nothing(start, files):
    first = start()
    first.main_window.open_document(str(files / "book.pdf"))
    first.main_window.open_document(str(files / "notes.txt"))
    first.main_window._close_tab(0)
    assert names(start()) == ["notes.txt"]                              # the first window was never closed properly


def test_a_file_that_is_gone_or_broken_is_skipped_without_a_dialog(start, files):
    first = start()
    for f in ("book.pdf", "notes.txt"):
        first.main_window.open_document(str(files / f))
    first.main_window.close()
    (files / "notes.txt").unlink()
    (files / "book.pdf").write_bytes(b"not a pdf")
    second = start()
    assert names(second) == [] and start.dialogs == []


def test_a_service_that_is_down_is_shown_on_the_tab_not_in_a_dialog_for_each_document(start, files):
    first = start()
    first.main_window.open_document(str(files / "notes.txt"))
    first.main_window.close()
    second = start()
    second.registered[str(files / "notes.txt")]["on_error"]("Cannot reach the service")
    assert second.main_window.tabs.widget(0).tab_state == "warning" and start.dialogs == []


def test_a_locked_page_is_returned_to_once_it_is_open_again(start, files, pump):
    start.config.indexing.mode = "interactive"
    first = start()
    first.main_window.open_document(str(files / "book.pdf"))
    first.recents.set_open([(str(files / "book.pdf"), (3, 200.0))], str(files / "book.pdf"))
    second = start()
    viewer = second.main_window.tabs.widget(0)
    pump(lambda: False, timeout=0.2)
    assert viewer.resume_at == (3, 200.0)                              # only page 1 is open until the service answers
    second.pages_of = lambda d: (4, 8)
    second.registered[str(files / "book.pdf")]["on_done"]("d1")
    assert pump(lambda: viewer.resume_at is None) and viewer.current_page == 3


@pytest.mark.parametrize("outcome", ["on_error", "on_cancelled"])
def test_a_locked_page_is_returned_to_when_processing_fails_and_reading_on_is_remembered(start, files, pump, outcome):
    """The service down (or the job cancelled) unlocks every page; the reader must still land where they were, and what they read
    afterwards must be what is saved, not the old place for ever (ISS-0055)."""
    start.config.indexing.mode = "interactive"
    first = start()
    first.main_window.open_document(str(files / "book.pdf"))
    first.recents.set_open([(str(files / "book.pdf"), (3, 200.0))], str(files / "book.pdf"))
    second = start()
    viewer = second.main_window.tabs.widget(0)
    pump(lambda: False, timeout=0.2)
    assert viewer.resume_at == (3, 200.0)
    callback = second.registered[str(files / "book.pdf")][outcome]
    callback("Cannot reach the service") if outcome == "on_error" else callback()
    assert pump(lambda: viewer.resume_at is None) and viewer.current_page == 3
    viewer.go_to_page(6)
    second.main_window.remember_tabs()
    assert second.recents.open_tabs()[0][0][1][0] == 6


def test_the_setting_turns_it_off_and_a_file_on_the_command_line_is_opened(start, files):
    first = start(str(files / "book.pdf"))
    assert names(first) == ["book.pdf"]
    first.main_window.open_document(str(files / "notes.txt"))
    first.main_window.close()
    again = start(str(files / "book.pdf"))                             # already among them: brought to the front, not opened twice
    assert names(again) == ["book.pdf", "notes.txt"] and again.main_window.tabs.currentIndex() == 0
    again.main_window.close()
    start.config.startup.open_last_docs = False
    assert names(start()) == []


def test_a_document_that_is_open_is_not_opened_twice(start, files, pump):
    wm = start()
    w, told = wm.main_window, []
    w.signals.document_opened.connect(lambda d, p: told.append((d, p)))
    book, notes = str(files / "book.pdf"), str(files / "notes.txt")
    wm.download_document_async = lambda link, on_done, on_error, on_progress=None: on_done(book)
    w.open_link("https://x.org/book.pdf")
    w.open_document(notes)
    w.open_link("https://x.org/book.pdf")
    assert names(wm) == ["book.pdf", "notes.txt"] and w.tabs.currentIndex() == 0
    assert "already open" in w.statusBar().currentMessage() and not told                 # it is still being processed
    w.tabs.widget(0).set_doc_id("d1")
    w.open_document(book)
    assert told == [("d1", book)] and w.tabs.count() == 2
    w._close_tab(0)
    w.open_document(book)
    assert names(wm) == ["notes.txt", "book.pdf"]                                        # closed: it opens again


def test_opening_a_document_again_retries_one_that_was_not_processed(start, files):
    wm = start()
    w, calls, notes = wm.main_window, [], str(files / "notes.txt")
    wm.register_document_async = lambda p, **k: calls.append(k)
    w.open_document(notes)
    w.open_document(notes)
    assert len(calls) == 1                                                               # still being processed
    for n, end in enumerate((lambda k: k["on_cancelled"](), lambda k: k["on_error"]("The service is down")), 2):
        end(calls[-1])
        w.open_document(notes)
        assert len(calls) == n and w.tabs.count() == 1 and w.tabs.widget(0).tab_state == "wait"
    calls[-1]["on_done"]("d1")
    assert w.tabs.widget(0).doc_id == "d1"


def test_the_theme_chosen_in_the_toolbar_is_there_at_the_next_start(start, qapp, tmp_path, monkeypatch):
    from doc_explainer_ui import config as settings
    from doc_explainer_ui.gui.managers.theme_manager import ThemeManager
    monkeypatch.setattr(settings, "CONFIG_FILE", tmp_path / "ui_config.yaml")
    w = start().main_window
    w.theme_manager = ThemeManager(qapp)
    w.theme_manager.set_theme("light")
    w.toolbar.theme_action.trigger()
    try:
        assert UIConfig.load(str(tmp_path / "ui_config.yaml")).theme.name == "dark"
    finally:
        w.theme_manager.set_theme("light")
        w.config.theme.name = "light"
