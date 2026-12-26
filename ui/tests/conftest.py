import os

os.environ.setdefault("QTWEBENGINE_CHROMIUM_FLAGS", "--disable-gpu")   # nor a graphics card
os.environ.setdefault("QT_QUICK_BACKEND", "software")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")  # no display needed

import gc
import time

import pytest
from PySide6.QtCore import QCoreApplication, Qt
from PySide6.QtWidgets import QApplication


@pytest.fixture(scope="session")
def qapp():
    QApplication.setAttribute(Qt.ApplicationAttribute.AA_ShareOpenGLContexts)     # as the app does, for the web viewer
    return QApplication.instance() or QApplication([])


@pytest.fixture
def pump(qapp):
    """Process Qt events until ``cond()`` is true (callbacks are delivered through the event loop)."""
    def _pump(cond, timeout=8.0):
        end = time.time() + timeout
        while time.time() < end:
            QCoreApplication.processEvents()
            if cond():
                return True
            time.sleep(0.01)
        return False
    return _pump


@pytest.fixture(autouse=True)
def _highlights_in_a_temporary_folder(tmp_path, monkeypatch):
    from doc_explainer_ui.gui.widgets.viewers.highlights import HighlightStore
    monkeypatch.setattr(HighlightStore, "folder", tmp_path / "highlights")


@pytest.fixture(autouse=True)
def _the_look_of_the_app_is_as_before():
    """A theme or a window that one test leaves must not change what the next one measures."""
    app = QApplication.instance()
    before = (app.palette(), app.styleSheet()) if app else None
    yield
    app = QApplication.instance()
    for window in app.topLevelWidgets() if app else ():
        if window.isVisible():
            window.hide()                                   # else it keeps the focus that a later test needs
    if app and app.styleSheet() != (before[1] if before else ""):
        app.setStyleSheet(before[1] if before else "")
        if before:
            app.setPalette(before[0])


@pytest.fixture(autouse=True)
def _collect_garbage_on_the_main_thread():
    """Qt objects caught in reference cycles must be destroyed on the GUI thread. If the garbage
    collector instead runs inside a worker thread (any allocation can trigger it), Qt aborts."""
    yield
    gc.collect()
