"""How many documents are really in memory: the one in front, a few used lately, and for all others only where the reader was.

See docs/design/d06-viewer-lifecycle.md. ``MainWindow`` asks a tab for its document as before, whatever the tab shows.
"""
from __future__ import annotations

import ctypes
import gc
import logging
import sys
from typing import Callable, List, Optional

from PySide6.QtCore import QObject, Qt, QTimer
from PySide6.QtWidgets import QApplication, QTabWidget

from ..widgets.base.base_viewer import BaseDocumentViewer, ViewerState
from ..widgets.viewers.sleeping_tab import SleepingTab

logger = logging.getLogger(__name__)
SETTLE_MS = 400                             # after a tab change, before others are put away: flipping through tabs stays quick


class TabHandle:
    """What a callback keeps instead of a viewer: ``widget`` is what the tab shows now, or None once it was closed."""

    def __init__(self, widget: BaseDocumentViewer):
        self.widget: Optional[BaseDocumentViewer] = widget


def release_memory() -> None:
    """Give freed memory back to the system. The C library keeps it otherwise, and page pictures are large."""
    gc.collect()                            # (also here so that it happens on the GUI thread, where Qt objects must be destroyed)
    if "pymupdf" in sys.modules:
        sys.modules["pymupdf"].TOOLS.store_shrink(100)
    if sys.platform.startswith("linux"):
        try:
            ctypes.CDLL(None).malloc_trim(0)
        except (OSError, AttributeError):   # another C library
            pass


class ViewerLifecycle(QObject):
    def __init__(self, tabs: QTabWidget, build: Callable[[ViewerState], BaseDocumentViewer], limit: Callable[[], int], signals=None, parent=None):
        """``build`` makes a viewer that shows a state, or raises. ``limit`` = how many viewers may exist, the one in front included."""
        super().__init__(parent)
        self.tabs, self._build, self._limit, self._signals = tabs, build, limit, signals
        self._order: List[TabHandle] = []                   # least recently used first
        self._settle = self._timer(SETTLE_MS, self.trim)
        self._release = self._timer(SETTLE_MS, release_memory)

    def _timer(self, ms: int, action) -> QTimer:
        timer = QTimer(self)
        timer.setSingleShot(True)
        timer.setInterval(ms)
        timer.timeout.connect(action)
        return timer

    # ------------------------------------------------------------------ what the window calls
    def add(self, viewer: BaseDocumentViewer) -> TabHandle:
        """A new tab. Call before it is put into the tab widget."""
        viewer.tab = TabHandle(viewer)
        self._order.insert(0, viewer.tab)
        return viewer.tab

    def sleeping(self, state: ViewerState) -> SleepingTab:
        tab = SleepingTab(state, self._signals)
        tab.wake_requested.connect(lambda: self.tabs.currentChanged.emit(self.tabs.currentIndex()))     # as if it had just been chosen
        return tab

    def activate(self, index: int) -> None:
        """The tab came to the front: its viewer is there afterwards (unless the document cannot be opened), all others rest."""
        widget = self.tabs.widget(index)
        if getattr(widget, "tab", None) is None:
            return
        handle = widget.tab
        if isinstance(widget, SleepingTab):
            self._wake(index, widget)
        else:
            widget.resume()
        for other in self._order:
            if other is not handle and other.widget is not None:
                other.widget.suspend()
        if handle in self._order:
            self._order.remove(handle)
        self._order.append(handle)
        self._settle.start()

    def trim(self) -> None:
        """Put the least recently used viewers away until no more than the limit are left."""
        front = self.tabs.currentWidget()
        awake = [h for h in self._order if h.widget is not None and not isinstance(h.widget, SleepingTab)]
        over = len(awake) - max(1, self._limit())
        for handle in awake:
            if over <= 0:
                return
            if handle.widget is front:
                continue
            if handle.widget.busy:
                self._settle.start()                        # soon
                continue
            self._evict(handle.widget)
            over -= 1

    def close(self, widget) -> None:
        """The tab is gone for good (already taken out of the tab widget)."""
        handle = getattr(widget, "tab", None)
        if handle is not None:
            handle.widget = None
            if handle in self._order:
                self._order.remove(handle)
        self._dispose(widget)

    # ------------------------------------------------------------------ changing what a tab shows
    def _evict(self, viewer: BaseDocumentViewer) -> None:
        index = self.tabs.indexOf(viewer)
        if index < 0:
            return
        logger.debug("Putting %s away", viewer.current_path)
        self._swap(index, self.sleeping(viewer.state()))
        self._dispose(viewer)

    def _wake(self, index: int, asleep: SleepingTab) -> None:
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            viewer = self._build(asleep.state())
        except Exception as e:  # noqa: BLE001 - whatever is wrong with the file, the tab says so and can be tried again
            logger.warning("Could not open %s again: %s", asleep.current_path, e)
            asleep.show_problem(f"This document could not be opened again: {e}")
            return
        finally:
            QApplication.restoreOverrideCursor()
        self._swap(index, viewer)
        self._dispose(asleep)

    def _swap(self, index: int, new: BaseDocumentViewer) -> None:
        """Another widget in the same tab. The tab in front stays in front, and nobody is told: for the reader nothing changed."""
        old, front = self.tabs.widget(index), self.tabs.currentIndex()
        text, sign, tip = self.tabs.tabText(index), self.tabs.tabIcon(index), self.tabs.tabToolTip(index)
        new.tab, old.tab.widget = old.tab, new
        blocked = self.tabs.blockSignals(True)
        self.tabs.setUpdatesEnabled(False)
        try:
            self.tabs.removeTab(index)
            self.tabs.insertTab(index, new, sign, text)
            self.tabs.setTabToolTip(index, tip)
            self.tabs.setCurrentIndex(front)
        finally:
            self.tabs.setUpdatesEnabled(True)
            self.tabs.blockSignals(blocked)

    def _dispose(self, widget) -> None:
        """One way out for every viewer: it lets go of files, timers and pictures now, and of its widgets at the next event."""
        try:
            widget.close()
            if hasattr(widget, "clear"):
                widget.clear()
        except Exception:  # noqa: BLE001 - a viewer that cannot clean up must still go
            logger.exception("A viewer could not free everything")
        widget.deleteLater()
        self._release.start()
