"""Rest the pointer on a term and see what it means in this document (docs/design/d18-hover-definitions.md).

``TermHover`` belongs to one viewer. It looks only in the terms the viewer was given, so the pointer never causes a request."""
from __future__ import annotations

import html
from typing import Optional

import shiboken6
from PySide6.QtCore import QEvent, QObject, QPoint, QRect, Qt, QTimer
from PySide6.QtGui import QCursor, QGuiApplication
from PySide6.QtWidgets import QApplication, QFrame, QLabel, QVBoxLayout

REST_MS, WATCH_MS = 500, 150
KNOWN = 0.7
GAP = 6                                             # pixels between the word and the window: the way from one to the other


def standing(term: dict) -> str:
    if term.get("carried_from") and term["p_known"] >= KNOWN:
        return f"known from {term['carried_from']['title']}"
    return "known" if term["p_known"] >= KNOWN else "learning" if term.get("evidence") else "new"


def _where(place: Optional[dict]) -> str:
    if not place:
        return ""
    return f"on page {place['page']}" if place.get("page") else f"in \u201c{place['section']}\u201d" if place.get("section") else ""


def describe(term: dict) -> str:
    e = html.escape
    lines = [f"<b>{e(term['name'])}</b> &middot; {e(standing(term))}"]
    defined, introduced = _where(term.get("defined")), _where(term.get("introduced"))
    if term.get("definition"):
        lines.append(e(term["definition"]))
    else:
        lines.append(e(f"Introduced {introduced}; the text gives no definition so far." if introduced else "The text gives no definition so far."))
    links = [f"<a href='defined'>Defined {e(defined)}</a>" if defined and term.get("definition") else "",
             f"<a href='introduced'>Introduced {e(introduced)}</a>" if introduced and introduced != defined else "", "<a href='explain'>Explain</a>"]
    return "<br>".join([*lines, " &middot; ".join(x for x in links if x)])


class TermWindow(QFrame):
    def __init__(self, viewer, term: dict, chosen):
        super().__init__(viewer, Qt.WindowType.ToolTip)                     # never takes the keyboard
        self.setObjectName("termWindow")
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.term = term
        self.label = QLabel(describe(term))
        self.label.setTextFormat(Qt.TextFormat.RichText)
        self.label.setWordWrap(True)
        self.label.setFixedWidth(340)
        self.label.linkActivated.connect(chosen)
        QVBoxLayout(self).addWidget(self.label)

    def show_at(self, word: QRect) -> None:
        self.adjustSize()
        screen = QGuiApplication.screenAt(word.center()) or QGuiApplication.primaryScreen()
        room = screen.availableGeometry()
        y = word.bottom() + GAP
        if y + self.height() > room.bottom():
            y = word.top() - GAP - self.height()
        self.move(max(room.left(), min(word.left(), room.right() - self.width())), max(room.top(), y))
        self.show()


class _Keys(QObject):
    """Any key closes the window."""

    def eventFilter(self, obj, event) -> bool:
        if event.type() == QEvent.Type.KeyPress and event.key() != Qt.Key.Key_Alt:
            self.parent().stop()
        return False


class TermHover(QObject):
    def __init__(self, viewer):
        super().__init__(viewer)
        self.viewer, self.window, self._word = viewer, None, QRect()
        self._pos = QPoint()
        self._keys, self._focus = _Keys(self), None
        self._told = False                                                  # that this document has no knowledge graph
        self._rest, self._watch = QTimer(self), QTimer(self)
        self._rest.setSingleShot(True)
        self._rest.setInterval(REST_MS)
        self._rest.timeout.connect(self._look)
        self._watch.setInterval(WATCH_MS)
        self._watch.timeout.connect(self._check)
        viewer.moved.connect(self.stop)

    def watch(self, surface) -> None:
        """``surface``: a widget the document is drawn on."""
        surface.setMouseTracking(True)
        surface.installEventFilter(self)                                    # (a second time changes nothing)

    def eventFilter(self, obj, event) -> bool:
        kind = event.type()
        if kind == QEvent.Type.MouseMove:
            if event.buttons():
                self.stop()
            elif self.window is None and self.viewer.terms is not None:
                self._pos = event.globalPosition().toPoint()
                self._rest.start()
        elif kind in (QEvent.Type.MouseButtonPress, QEvent.Type.Wheel) or (kind == QEvent.Type.Leave and self.window is None):
            self.stop()
        return False

    def stop(self) -> None:
        self._rest.stop()
        self._watch.stop()
        if self.window is not None:
            if self._focus is not None and shiboken6.isValid(self._focus):
                self._focus.removeEventFilter(self._keys)
            window, self.window, self._focus = self.window, None, None
            window.close()

    # ------------------------------------------------------------------ looking
    def _look(self) -> None:
        pos = QPoint(self._pos)

        def got(words, index=0, rect=None):
            if self.window is not None or pos != self._pos or words is None:            # the pointer went on
                return
            if not self.viewer.terms:
                if self.viewer.no_graph and not self._told:
                    self._told = True
                    self.viewer.hint.emit("Definitions need the knowledge graph. Build it in the Library.")
                return
            match = self.viewer.terms.at(words, index)
            if match:
                self.open(match.term, rect)
        self.viewer.words_at(pos, got)

    def open(self, term: dict, word: QRect) -> None:
        self.stop()
        self.window, self._word = TermWindow(self.viewer, term, self._chosen), QRect(word)
        self.window.show_at(word)
        self._focus = QApplication.focusWidget()                            # a key goes there
        if self._focus is not None:
            self._focus.installEventFilter(self._keys)
        self._watch.start()

    def pointer(self) -> QPoint:
        return QCursor.pos()

    def _check(self) -> None:
        """Close the window once the pointer is neither on it nor on the term."""
        window, at = self.window, self.pointer()
        if window is None or not self.viewer.isVisible():
            self.stop()
            return
        if window.geometry().adjusted(-GAP, -GAP - 2, GAP, GAP + 2).contains(at) or self._word.adjusted(-2, -2, 2, 2).contains(at):
            return

        def got(words, index=0, rect=None):
            if self.window is not window:
                return
            match = self.viewer.terms.at(words, index) if words and self.viewer.terms else None
            if match and match.term is window.term:                         # another word of the same term
                self._word = QRect(rect)
            else:
                self.stop()
        self.viewer.words_at(at, got)

    def _chosen(self, what: str) -> None:
        term, viewer = self.window.term, self.viewer
        self.stop()
        if what == "explain":
            viewer.signals.ask_requested.emit(viewer.doc_id, f"Explain {term['name']}", viewer.current_page, viewer.current_position)
        else:
            viewer.passage_requested.emit({"page": term[what].get("page"), "section": term[what].get("section", ""),
                                           "passage": term[what].get("passage", ""), "sentence": ""})


class ShowTermsKey(QObject):
    """While Alt is held, the terms on the page are marked. (Asked for by a timer: a filter for all events of the application crashes when a
    web page is opened.)"""

    def __init__(self, window, viewer):
        super().__init__(window)
        self._window, self._viewer, self._shown, self._before = window, viewer, None, False
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._check)
        self._timer.start(WATCH_MS)

    def held(self) -> bool:
        return QGuiApplication.queryKeyboardModifiers() == Qt.KeyboardModifier.AltModifier

    def _check(self) -> None:
        held = self._window.isActiveWindow() and self.held()
        if held and self._before and self._shown is None:                   # not at once: Alt+Left is something else
            viewer = self._viewer()
            if getattr(viewer, "terms", None):
                self._shown = viewer.tab
                viewer.show_terms(True)
        elif not held and self._shown is not None:
            viewer, self._shown = self._shown.widget, None                  # (the tab can have put its viewer away meanwhile)
            if viewer is not None:
                viewer.show_terms(False)
        self._before = held
