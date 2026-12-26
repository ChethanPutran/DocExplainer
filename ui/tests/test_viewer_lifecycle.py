"""Only a few viewers are in memory; the other tabs remember where the reader was and are built again when looked at."""
from types import SimpleNamespace

import pymupdf
import pytest
import shiboken6
from PySide6.QtCore import QCoreApplication, QEvent
from PySide6.QtGui import QAction, QKeySequence

from doc_explainer_ui.gui.widgets import HTMLViewer, PDFViewer
from doc_explainer_ui.gui.widgets.viewers.sleeping_tab import SleepingTab
from test_reopen_tabs import files, names, start  # noqa: F401 (fixtures)


def make(folder, name, pages=30):
    path = folder / name
    if name.endswith(".pdf"):
        doc = pymupdf.open()
        for n in range(1, pages + 1):
            doc.new_page().insert_text((72, 72), f"{name} page {n}")
        doc.save(str(path))
    else:
        path.write_text("\n".join(f"line {i}" for i in range(600)))
    return str(path)


@pytest.fixture
def app(start, pump):
    wm = start()
    wm.main_window.config.documents.live_viewers = 2
    wm.main_window.pump = lambda seconds=0.15: pump(lambda: False, timeout=seconds)
    yield wm
    wm.main_window.config.documents.live_viewers = 3


def asleep(w):
    return [isinstance(w.tabs.widget(i), SleepingTab) for i in range(w.tabs.count())]


def test_the_least_recently_used_viewer_is_put_away(app, tmp_path):
    w = app.main_window
    for n in "abc":
        w.open_document(make(tmp_path, f"{n}.txt"))
    w.lifecycle.trim()
    assert asleep(w) == [True, False, False]
    w.tabs.setCurrentIndex(1)                               # b is now more recent than c
    w.tabs.setCurrentIndex(0)
    w.lifecycle.trim()
    assert asleep(w) == [False, False, True] and w.tabs.currentIndex() == 0
    assert names(app) == ["a.txt", "b.txt", "c.txt"]


def test_a_put_away_viewer_is_really_gone(app, tmp_path):
    w = app.main_window
    w.open_document(make(tmp_path, "a.pdf"))
    viewer, gone = w.tabs.widget(0), []
    viewer.destroyed.connect(lambda: gone.append(1))
    page = viewer._label(0)
    for n in "bc":
        w.open_document(make(tmp_path, f"{n}.txt"))
    w.lifecycle.trim()
    assert viewer.doc is None and not viewer._clean and not viewer._draw_timer.isActive()        # at once: the file and the pictures
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    assert gone and not shiboken6.isValid(viewer) and not shiboken6.isValid(page)


def test_a_pdf_comes_back_as_it_was(app, tmp_path):
    w = app.main_window
    w.open_document(make(tmp_path, "a.pdf"))
    viewer = w.tabs.widget(0)
    viewer.set_doc_id("d1")
    w.pump()
    viewer.zoom_to(1.5)
    zoom = viewer.zoom
    w.pump()
    viewer.go_to_place((12, 200.0))
    viewer.select(11, 0, 2)
    viewer.highlight_selection("green")
    before = viewer.place()
    for n in "bc":
        w.open_document(make(tmp_path, f"{n}.txt"))
    w.lifecycle.trim()
    assert asleep(w)[0] and w.viewer_for("d1") is w.tabs.widget(0) and w.tabs.widget(0).place() == before
    w.tabs.setCurrentIndex(0)
    back = w.tabs.widget(0)
    assert isinstance(back, PDFViewer) and back is not viewer and w.contents.viewer is back
    w.pump()
    assert back.current_zoom == 1.5 and back.zoom == zoom and back.doc_id == "d1" and back.get_current_page() == 12
    assert back.place()[0] == before[0] and back.place()[1] == pytest.approx(before[1], abs=3)
    assert [h["color"] for h in back.highlights()] == ["green"] and 11 in back._clean


def test_text_and_web_copies_come_back_where_the_reader_was(app, tmp_path):
    w = app.main_window
    w.open_document(make(tmp_path, "a.txt"))
    page = tmp_path / "p.html"
    page.write_text("<html><body>" + "".join(f"<p>paragraph {i}</p>" for i in range(400)) + "</body></html>")
    w.open_document(str(page))
    places = []
    for i in (0, 1):
        w.tabs.setCurrentIndex(i)
        w.pump()
        w.tabs.widget(i).go_to_place((2500,))
        w.pump()
        places.append(w.tabs.widget(i).place()[0])
    w.config.documents.live_viewers = 1
    w.lifecycle.trim()
    w.tabs.setCurrentIndex(0)
    w.lifecycle.trim()
    assert asleep(w) == [False, True]
    w.pump()
    assert w.tabs.widget(0).place()[0] == pytest.approx(places[0], abs=30)
    w.tabs.setCurrentIndex(1)
    w.pump()
    assert isinstance(w.tabs.widget(1), HTMLViewer) and w.tabs.widget(1).place()[0] == pytest.approx(places[1], abs=30)


def test_what_the_service_reports_reaches_a_sleeping_tab_and_its_viewer_later(app, tmp_path):
    w, jobs = app.main_window, {}
    app.register_document_async = lambda p, **k: jobs.update({p: k})
    a = make(tmp_path, "a.pdf")
    w.config.indexing.mode = "interactive"
    w.open_document(a)
    for n in "bc":
        w.open_document(make(tmp_path, f"{n}.txt"))
    w.lifecycle.trim()
    app.pages_of = lambda d: (3, 30)
    jobs[a]["on_done"]("d1")
    assert asleep(w)[0] and w.tabs.widget(0).doc_id == "d1" and w.tabs.tabIcon(0).isNull()
    w.tabs.setCurrentIndex(0)
    back = w.tabs.widget(0)
    assert back.doc_id == "d1" and back.unlocked == 3 and back.index_mode == "interactive" and not back.go_to_page(4)
    asked = []
    app.finish_page = lambda d, n: asked.append((d, n))
    back.page_finished.emit(3)
    assert asked == [("d1", 3)]                             # the new viewer is connected like the first one


def test_a_tab_closed_while_its_document_is_processed_is_not_kept(app, tmp_path):
    w, jobs = app.main_window, {}
    app.register_document_async = lambda p, **k: jobs.update({p: k})
    a = make(tmp_path, "a.txt")
    w.open_document(a)
    handle = w.tabs.widget(0).tab
    w._close_tab(0)
    assert handle.widget is None and not w.lifecycle._order
    jobs[a]["on_done"]("d1")
    jobs[a]["on_error"]("late")
    assert w.tabs.count() == 0


def test_the_tab_in_front_and_a_busy_one_stay(app, tmp_path, monkeypatch):
    w = app.main_window
    for n in "abc":
        w.open_document(make(tmp_path, f"{n}.txt"))
    w.config.documents.live_viewers = 1
    busy = w.tabs.widget(0)
    busy.busy = True
    w.lifecycle.trim()
    assert asleep(w) == [False, True, False] and w.lifecycle._settle.isActive()              # tried again soon
    busy.busy = False
    w.lifecycle.trim()
    assert asleep(w) == [True, True, False]


def test_a_document_that_cannot_be_opened_again_says_so_and_can_be_tried_again(app, tmp_path, pump):
    w = app.main_window
    a = make(tmp_path, "a.txt")
    for path in (a, make(tmp_path, "b.txt"), make(tmp_path, "c.txt")):
        w.open_document(path)
    w.lifecycle.trim()
    (tmp_path / "a.txt").rename(tmp_path / "away.txt")
    w.tabs.setCurrentIndex(0)
    tab = w.tabs.widget(0)
    assert asleep(w)[0] and tab.again.isVisible() and "not there" in tab.problem.text() and names(app)[0] == "a.txt"
    (tmp_path / "away.txt").rename(tmp_path / "a.txt")
    tab.resume_at = (900,)
    tab.again.click()
    back = w.tabs.widget(0)
    assert not asleep(w)[0] and w.contents.viewer is back
    assert pump(lambda: back.resume_at is None) and back.place()[0] > 100         # and the reader is where they were


def test_headings_that_arrive_late_go_to_the_viewer_that_is_there_now(app, tmp_path):
    w, waiting = app.main_window, []
    app.load_sections = lambda d, done: waiting.append(done)
    w.open_document(make(tmp_path, "a.pdf"))
    w.tabs.widget(0).set_doc_id("d1")
    w._show_contents()
    for n in "bc":
        w.open_document(make(tmp_path, f"{n}.txt"))
    w.lifecycle.trim()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    found = [SimpleNamespace(title="Found", depth=1, page_start=1)]
    waiting[0](found)                                               # asleep: nobody needs them
    w.tabs.setCurrentIndex(0)
    waiting[0](found)
    assert [i.title for i in w.tabs.widget(0).outline()] == ["Found"]


def test_only_the_tab_in_front_is_built_at_the_next_start(app, start, tmp_path):
    w = app.main_window
    for n in "abc":
        w.open_document(make(tmp_path, f"{n}.pdf"))
    w.tabs.setCurrentIndex(1)
    w.close()
    again = start().main_window
    assert asleep(again) == [True, False, True] and again.tabs.currentIndex() == 1
    again.close()                                           # closing wakes nothing
    assert again.tabs.count() == 0


def test_a_long_pdf_draws_only_what_is_in_sight(app, tmp_path):
    w = app.main_window
    w.open_document(make(tmp_path, "long.pdf", pages=200))
    viewer = w.tabs.widget(0)
    w.pump()
    assert 0 in viewer._clean and len(viewer._clean) <= 4
    height = viewer.pages_container.height()
    for page in (50, 120, 200):
        viewer.go_to_page(page)
        w.pump()
        assert page - 1 in viewer._clean and not viewer._label(page - 1).pixmap().isNull()
    assert viewer.pages_container.height() == height        # pages have their size before they are drawn
    viewer.page_memory_mb = 0
    viewer.go_to_page(1)
    w.pump()
    assert max(viewer._clean) < 5 and viewer._label(119).pixmap().isNull()
    assert viewer.find("page 150") and viewer.current_page == 150                            # text does not need the pictures
    w.pump()
    viewer.suspend()
    assert list(viewer._clean) == [149]


def test_ctrl_o_opens_and_ctrl_w_closes_the_tab_in_front(app, start, tmp_path):
    kept = {}
    register = lambda name, keys, text, call, parent=None: kept.setdefault(name, _action(keys, call, parent))      # noqa: E731
    app.main_window.shortcut_manager.register_action = register
    w, asked = app.main_window, []
    w._open_document = lambda: asked.append(1)
    w._setup_shortcuts()
    assert kept["open_document"] in w.actions()
    kept["open_document"].trigger()
    assert asked == [1]
    for n in "abc":
        w.open_document(make(tmp_path, f"{n}.txt"))
    w.tabs.setCurrentIndex(1)
    assert kept["close_tab"] in w.actions()
    kept["close_tab"].trigger()
    assert names(app) == ["a.txt", "c.txt"]


def _action(keys, call, parent):
    action = QAction(parent)
    action.setShortcut(QKeySequence(keys))
    action.triggered.connect(call)
    return action
