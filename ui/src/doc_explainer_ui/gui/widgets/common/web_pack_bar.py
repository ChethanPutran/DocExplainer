"""A line above a web page shown as its saved copy, in the program without the web view (D26, X6): download it with one press, then restart.
Nothing is downloaded without the press; a cancelled or failed download leaves nothing behind."""
from __future__ import annotations

import os
import sys
import threading
from typing import Callable, Optional

from PySide6.QtCore import QObject, QProcess, Signal
from PySide6.QtWidgets import QApplication, QFrame, QHBoxLayout, QLabel, QPushButton, QWidget
from shiboken6 import isValid

from ...utils import web_pack
from .buttons import plain


class _Hub(QObject):
    progress = Signal(int, int)
    finished = Signal(str)                    # "" = ready, else what went wrong


def restart() -> None:
    """Start the program again (the AppImage itself, not its mounted copy) and close this one; tabs come back (``startup.open_last_docs``)."""
    program = os.environ.get("APPIMAGE") or sys.executable
    arguments = sys.argv[1:] if os.environ.get("APPIMAGE") or getattr(sys, "frozen", False) else sys.argv
    app = QApplication.instance()
    app.closeAllWindows()
    if any(w.isVisible() for w in app.topLevelWidgets()):
        return                                 # the reader kept a window open (a question on closing)
    QProcess.startDetached(program, arguments)
    app.quit()


class WebPackBar(QFrame):
    def __init__(self, pack: dict, parent: Optional[QWidget] = None, addons: Optional[str] = None,
                 download: Callable = web_pack.download, restart_now: Callable[[], None] = restart):
        super().__init__(parent)
        self.setObjectName("webPackBar")
        self._pack, self._download, self._restart = pack, download, restart_now
        if addons is None:
            from ....config import UIConfig
            addons = UIConfig.load().addons.location
        self._addons, self._cancel = addons, threading.Event()
        size = round(int(pack.get("size", 0)) / 1e6)
        self._what = web_pack.PACK_NAMES.get(pack.get("name", ""), "the web view")
        self._restarts = "name" not in pack                # the web view starts with Qt; a pack of packages is taken up by the service at once
        self.label = QLabel(f"This is the saved copy of the page. To see the live page, download the web view ({size} MB, once)." if self._restarts
                            else f"{web_pack.PACK_OFFERS.get(pack['name'], 'This needs a one-time download')} ({size} MB).")
        self.label.setWordWrap(True)
        self.button, self.stop = QPushButton(f"Download {self._what} ({size} MB)"), QPushButton("Cancel")
        plain(self.stop)
        self.stop.hide()
        row = QHBoxLayout(self)
        row.addWidget(self.label, 1)
        row.addWidget(self.button)
        row.addWidget(self.stop)
        self._hub = _Hub()
        self._hub.progress.connect(self._on_progress)
        self._hub.finished.connect(self._on_finished)
        self.button.clicked.connect(self._press)
        self.stop.clicked.connect(self._cancel.set)

    def _press(self) -> None:
        if self.button.text() == "Restart now":
            self._restart()
            return
        self._cancel.clear()
        self.button.setEnabled(False)
        self.stop.show()
        self.label.setText(f"Downloading {self._what}...")
        hub = self._hub

        def work():
            try:
                self._download(self._pack, self._addons, progress=lambda done, total: hub.progress.emit(done, total),
                               cancelled=self._cancel.is_set)
                hub.finished.emit("")
            except Exception as e:  # noqa: BLE001 - said in the bar; nothing is kept
                hub.finished.emit(str(e) or "The web view could not be downloaded.")

        threading.Thread(target=work, name="web-pack", daemon=True).start()

    def _on_progress(self, done: int, total: int) -> None:
        if isValid(self):
            share = f" ({100 * done // total} %)" if total else ""
            self.label.setText(f"Downloading {self._what}: {done // 1_000_000} of {total // 1_000_000} MB{share}")

    def _on_finished(self, error: str) -> None:
        if not isValid(self):
            return
        self.stop.hide()
        self.button.setEnabled(True)
        if error:
            self.label.setText(error)
            self.button.setText("Try again")
            return
        if not self._restarts:
            self.label.setText(web_pack.PACK_READY.get(self._pack["name"])
                               or f"{self._what[0].upper() + self._what[1:]} is ready: it works on this computer from now on.")
            web_pack.take_up()                                     # this process (Whisper); the service takes its own up when it needs it
            self.button.hide()
            return
        self.label.setText("The web view is ready. It starts with the program: restart to see live pages (your tabs come back).")
        self.button.setText("Restart now")
