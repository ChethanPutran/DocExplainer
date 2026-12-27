from abc import abstractmethod
from dataclasses import dataclass
from typing import Callable, List, NamedTuple, Optional, Tuple

from PySide6.QtCore import QBuffer, QByteArray, QEvent, QIODevice, QObject, QPoint, QRect, QSize, Qt, Signal
from PySide6.QtGui import QColor, QCursor, QIcon, QPixmap
from PySide6.QtWidgets import QInputDialog, QMenu
from ..common.snip import SnipOverlay
from .base_widget import BaseWidget
from ...styles.icons import icon


class OutlineItem(NamedTuple):
    """One line of a table of contents."""
    title: str
    depth: int
    place: Optional[tuple]          # where it starts, comparable with ``viewer.place()``; None = it leads nowhere
    page: Optional[int] = None
    exact: bool = True              # False: only the page is known


@dataclass
class ViewerState:
    """All that is kept of a viewer that is not in memory. (Highlights are in their own file already.)"""
    path: str
    place: tuple = ()
    doc_id: str = ""
    page: int = 1
    position: int = 0
    zoom: float = 1.0
    unlocked: Optional[int] = None
    unlocking: bool = False
    url: str = ""                   # a web page: the address on screen
    index_mode: str = ""
    tab_state: str = ""
    ai_note: str = ""
    run: object = None              # which processing by the service this tab waits for


class BaseDocumentViewer(BaseWidget):
    """Base class for document viewers"""
    doc_id: str
    # Signal emitted when text is selected
    text_selected = Signal(str, str, str, int, int)  # action, doc_id, text, page, position
    # Signal emitted when document is loaded
    document_loaded = Signal(str)  # doc_id
    moved = Signal()                # the reader scrolled
    highlights_changed = Signal()   # or their notes
    passage_requested = Signal(dict)  # {page, section, passage}: go there
    hint = Signal(str)              # for the status bar
    region_requested = Signal(dict)  # an equation, figure or table to explain
    read_to_here = Signal(int)      # the reader puts the ribbon on this page
    pages_changed = Signal()        # pages were locked or unlocked, or the contents became known
    
    def __init__(self, parent=None, signals=None):
        super().__init__(parent, signals)
        self.doc_id = ""  # set once the service has finished processing the document
        self.current_path: str = ""
        self.current_page: int = 1
        self.current_position: int = 0
    
    @abstractmethod
    def load(self, path: str) -> bool:
        """Load document from path"""
        pass
    
    @abstractmethod
    def clear(self) -> bool:
        """Clear document and free resources"""
        pass
    
    def get_selected_text(self) -> str:
        """Get currently selected text - to be overridden"""
        return ""
    
    def get_current_page(self) -> int:
        """Get current page number"""
        return self.current_page
    
    def get_current_position(self) -> int:
        """Get current text position"""
        return self.current_position
    
    # ------------------------------------------------------------------ pages and contents (the panel on the left)
    def page_count(self) -> int:
        """0 = this kind of document has no pages."""
        return 0

    def is_open_page(self, page: int) -> bool:
        """False for a page that is still locked."""
        return True

    def page_picture(self, page: int, size, ratio: float = 1.0) -> Optional[QPixmap]:
        """A 1-based page drawn small enough to fit ``size``."""
        return None

    def outline(self) -> List[OutlineItem]:
        """The table of contents, in reading order."""
        return []

    def place(self) -> tuple:
        """Where the reader is, comparable with ``OutlineItem.place``."""
        return ()

    def go_to_outline(self, item: OutlineItem) -> bool:
        return False

    resume_at: Optional[tuple] = None        # a ``place()`` from last time, to go to once the document is on screen

    def go_to_place(self, place: tuple) -> bool:
        """Scroll so that ``place()`` is this again. False when that is not possible (yet), as for a locked page."""
        return False

    # ------------------------------------------------------------------ definitions of terms (docs/design/d18-hover-definitions.md)
    terms = None                             # ``Terms`` met so far; None = not known (yet)
    no_graph: bool = False
    _hover = None

    def set_terms(self, terms, no_graph: bool = False) -> None:
        self.terms, self.no_graph = terms, no_graph

    @property
    def hover(self):
        if self._hover is None:
            from ..viewers.term_hover import TermHover
            self._hover = TermHover(self)
        return self._hover

    def words_at(self, pos: QPoint, then: Callable) -> None:
        """``then(words, index, rectangle)`` with the word that is exactly under a point of the screen and its neighbours, or ``then(None)``."""
        then(None)

    def show_terms(self, on: bool) -> None:
        """Mark the terms on the page, while a key is held."""

    def last_section_in_sight(self, sections) -> Optional[int]:
        """For viewers without pages, from ``(id, title)`` pairs. None = use the page."""
        return None

    # ------------------------------------------------------------------ lifecycle (docs/design/d06-viewer-lifecycle.md)
    tab = None                               # the ``TabHandle`` of its tab
    tab_state: str = ""
    index_mode: str = ""
    run: object = None
    busy: bool = False                       # not to be put away now

    def state(self) -> ViewerState:
        return ViewerState(self.current_path, tuple(self.resume_at or self.place()), self.doc_id, self.current_page, self.get_current_position(),
                           self.current_zoom, getattr(self, "unlocked", None), getattr(self, "_unlocking", False), self.address_on_screen(),
                           self.index_mode, self.tab_state, self.ai_note, self.run)

    def address_on_screen(self) -> str:
        return ""

    def _take(self, state: ViewerState) -> None:
        self.current_path, self.resume_at = state.path, state.place or None
        self.doc_id, self.current_page, self.current_position, self.current_zoom = state.doc_id, state.page, state.position, state.zoom
        self.index_mode, self.tab_state, self.ai_note, self.run = state.index_mode, state.tab_state, state.ai_note, state.run
        self.unlocked, self._unlocking, self._address = state.unlocked, state.unlocking, state.url

    def restore(self, state: ViewerState) -> bool:
        """Open the document as it was. The place itself is gone to once the viewer is on screen (``resume_at``)."""
        self._before_restore(state)
        if not self.load(state.path):
            return False
        drawn = self.current_zoom
        self._take(state)
        if abs(state.zoom - drawn) > 1e-6:
            self.set_zoom(state.zoom)
        return True

    def _before_restore(self, state: ViewerState) -> None:
        """For what has to be known before the document is drawn."""

    def suspend(self) -> None:
        """Another tab is in front: stop working, drop what is quickly made again."""

    def resume(self) -> None:
        """In front again."""

    # ------------------------------------------------------------------ find
    def find(self, text: str, forward: bool = True, case_sensitive: bool = False) -> bool:
        """Select/show the next (or previous) match; wraps around. False when there is none."""
        return False

    def clear_find(self) -> None:
        """Remove any match highlighting."""

    # ------------------------------------------------------------------ zoom
    ZOOM_MIN, ZOOM_MAX, ZOOM_STEP = 0.25, 5.0, 1.1

    current_zoom: float = 1.0

    def set_zoom(self, zoom: float) -> None:
        """Apply an absolute zoom level - overridden by each viewer."""

    def zoom_to(self, zoom: float) -> float:
        zoom = max(self.ZOOM_MIN, min(self.ZOOM_MAX, zoom))
        if abs(zoom - self.current_zoom) > 1e-6:
            self.current_zoom = zoom
            self.set_zoom(zoom)
        return self.current_zoom

    def zoom_in(self) -> float:
        return self.zoom_to(self.current_zoom * self.ZOOM_STEP)

    def zoom_out(self) -> float:
        return self.zoom_to(self.current_zoom / self.ZOOM_STEP)

    def zoom_reset(self) -> float:
        return self.zoom_to(1.0)

    def _attach_zoom(self, widget) -> None:
        """Ctrl + mouse wheel over ``widget`` zooms (a plain wheel still scrolls)."""
        surface = widget.viewport() if hasattr(widget, "viewport") else widget
        self._zoom_filter = _WheelZoom(self)
        surface.installEventFilter(self._zoom_filter)

    # ------------------------------------------------------------------ right-click menu
    MAX_CONTEXT_CHARS = 4000        # a whole page can be long; the tutor only needs the passage

    ai_note: str = ""               # why the AI tutor is not available yet (set by the window)

    def _attach_context_menu(self, widget) -> None:
        """Right-clicking ``widget`` shows this viewer's menu."""
        widget.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        surface = widget.viewport() if hasattr(widget, "viewport") else widget
        widget.customContextMenuRequested.connect(lambda pos, s=surface: self._show_menu(s.mapToGlobal(pos), pos))

    def _show_menu(self, global_pos: QPoint, pos: QPoint) -> None:
        self._build_menu(pos).exec(global_pos)

    def _context_target(self, pos: QPoint) -> Tuple[str, int, str]:
        """(text to act on, its page, what to call it) for a right click at ``pos``. Viewers that have no
        selectable text (a PDF page) override this."""
        return self.get_selected_text().strip(), self.current_page, "selection"

    def _edit_actions(self, menu: QMenu) -> None:
        """Copy / Select all for viewers that show selectable text. Default: none."""

    def _build_menu(self, pos: QPoint) -> QMenu:
        """The options that apply right now. AI options exist only once the server has the document."""
        menu = QMenu(self)
        if region := self.region_at(pos):
            menu.addAction(icon("ask_library"), f"Explain this {region['kind']}", lambda: self.region_requested.emit(region))
            menu.addSeparator()
        self._edit_actions(menu)
        text, page, what = self._context_target(pos)
        if menu.actions():
            menu.addSeparator()
        ready = bool(self.doc_id)
        emit = lambda signal, t: signal.emit(self.doc_id, t[: self.MAX_CONTEXT_CHARS], page, self.current_position)  # noqa: E731
        explain = menu.addAction(f"Explain this {what}")
        summarize = menu.addAction(f"Summarize this {what}")
        ask = menu.addAction(f"Ask a question about this {what}...")
        explain.setEnabled(ready and bool(text))          # AI actions: only once the server has the document
        summarize.setEnabled(ready and bool(text))
        ask.setEnabled(ready)
        if self.terms and text and what == "selection" and (term := self.terms.named(text)):
            at = QCursor.pos()
            menu.addAction("What is this?", lambda: self.hover.open(term, QRect(at, QSize(1, 1))))
        if ready and not text:
            explain.setToolTip("Select some text first")
            summarize.setToolTip("Select some text first")
        menu.addSeparator()
        save = menu.addAction(f"Save this {what} to conversation notes")
        save.setEnabled(ready and bool(text))
        save.triggered.connect(lambda: self.signals.note_requested.emit(
            self.doc_id, f"\u201c{' '.join(text.split())[: self.MAX_CONTEXT_CHARS]}\u201d  (page {page})"))
        if hasattr(self, "add_bookmark"):
            menu.addAction(icon("bookmark"), "Bookmark this place", lambda: self.add_bookmark(pos))
        if hasattr(self, "show_ribbon"):
            menu.addAction(f"I have read to page {page}", lambda: self.read_to_here.emit(page))
        if self._snip_surface() is not None:
            snip = menu.addAction("Snip an area to ask about...")
            snip.setEnabled(bool(self.doc_id))
            snip.triggered.connect(self.start_snip)
        if hasattr(self, "highlight_selection"):
            self._highlight_actions(menu, pos)
        if not ready:                                     # everything else stays usable; say why these are grey
            menu.addSeparator()
            note = self.ai_note.split("\n")[0] if self.ai_note else "Document is being processed..."
            menu.addAction(icon("wait"), note + "  (AI tutor available when ready)").setEnabled(False)
        explain.triggered.connect(lambda: emit(self.signals.explain_requested, text))
        summarize.triggered.connect(lambda: emit(self.signals.summarize_requested, text))
        ask.triggered.connect(lambda: self._ask(text, page))
        return menu

    # ------------------------------------------------------------------ equations and figures (docs/design/d14-equations-and-figures.md)
    def region_at(self, pos: QPoint) -> Optional[dict]:
        """The equation, figure or table at a point of the view; None where none is known."""
        return None

    # ------------------------------------------------------------------ cutting out a picture to ask about
    SNIP_MAX_SIDE = 1600                        # pixels; more costs tokens and adds nothing

    def _snip_surface(self):
        """The widget the document is drawn on (None: nothing to cut from)."""
        return None

    def start_snip(self) -> None:
        surface = self._snip_surface()
        if surface is None:
            return
        overlay = SnipOverlay(surface)
        overlay.snipped.connect(self._snipped)

    def capture(self, rect: QRect):
        """(PNG, page) of what is in ``rect`` of the surface."""
        picture = self._snip_surface().grab(rect)
        if max(picture.width(), picture.height()) > self.SNIP_MAX_SIDE:
            picture = picture.scaled(self.SNIP_MAX_SIDE, self.SNIP_MAX_SIDE, Qt.AspectRatioMode.KeepAspectRatio,
                                     Qt.TransformationMode.SmoothTransformation)
        data = QByteArray()
        buffer = QBuffer(data)
        buffer.open(QIODevice.OpenModeFlag.WriteOnly)
        picture.save(buffer, "PNG")
        return bytes(data), getattr(self, "current_page", 1)

    def _snipped(self, rect: QRect) -> None:
        if self.signals is not None and self.doc_id:
            png, page = self.capture(rect)
            self.signals.image_snipped.emit(str(self.doc_id), png, page)

    def _highlight_actions(self, menu: QMenu, pos: QPoint) -> None:
        """Highlighting works without the server: it is between the reader and the file."""
        from ..viewers.highlights import COLOURS
        from ..viewers.notes_text import question

        selected = bool(self.get_selected_text().strip())
        at = self.highlight_at(pos)
        noted = at >= 0 and bool(self.highlights()[at].get("note"))
        kept = at >= 0 and bool(self.highlights()[at].get("bookmark"))
        if self.can_note:
            note = menu.addAction(icon("note"), "Open this note" if noted and not selected else "Add note here", lambda: self.add_note(pos))
            note.setShortcut("Ctrl+Shift+N")
            note.setShortcutContext(Qt.ShortcutContext.WidgetShortcut)      # shown only: the window has the shortcut
            note.setEnabled(selected or at >= 0 or self._new_place(pos) is not None)
        yellow = menu.addAction("Highlight selection")
        yellow.setEnabled(selected)
        yellow.triggered.connect(lambda: self.highlight_selection("yellow"))
        colours = menu.addMenu("Highlight in colour")
        colours.setEnabled(selected)
        for name in COLOURS:
            swatch = QPixmap(14, 14)
            swatch.fill(QColor(COLOURS[name]))
            colours.addAction(QIcon(swatch), name.capitalize(), lambda n=name: self.highlight_selection(n))
        if at >= 0:
            if self.can_note:
                ask = menu.addAction("Ask about this note" if noted else "Ask about this place" if kept else "Ask about this highlight")
                ask.setEnabled(bool(self.doc_id) and self.signals is not None)
                ask.triggered.connect(lambda: self.signals.question_prepared.emit(str(self.doc_id), question(self.highlights()[at])))
            menu.addAction("Delete this note" if noted else "Remove this bookmark" if kept else "Remove this highlight", lambda: self.remove_highlight(at))
        notes = len(self.notes())
        clear = menu.addAction("Clear highlights...")
        clear.setEnabled(bool(self.colours()))
        clear.triggered.connect(self.ask_clear)
        if notes:
            menu.addAction("Delete all notes...").triggered.connect(self.ask_delete_notes)
        save = menu.addAction("Save highlighted PDF...")
        save.setEnabled(bool(self.highlights()))
        save.triggered.connect(self.ask_export)

    def _ask(self, context: str, page: int) -> None:
        question, ok = QInputDialog.getText(self, "Ask the tutor", "Your question:")
        question = question.strip()
        if not ok or not question:
            return
        if context:
            question = f"{question}\n\nAbout this passage: \u201c{context[: self.MAX_CONTEXT_CHARS]}\u201d"
        self.signals.ask_requested.emit(self.doc_id, question, page, self.current_position)

    def go_to_section(self, page: int, title: str) -> bool:
        """Scroll to a section's heading (``title``) on ``page``. The default only knows the page."""
        return self.go_to_page(page)

    def show_passage(self, page: int, passage: str, sentence: str, found: Callable[[bool], None]) -> None:
        """Scroll to a passage an answer rests on and mark it for a while, the sentence more strongly. ``found`` is told
        whether it is there (a web page answers later)."""
        found(False)

    def section_at_position(self, sections) -> "Optional[int]":
        """For viewers without pages: the id of the section the reader is in, from ``(id, title)`` pairs. None = use the page."""
        return None

    def go_to_page(self, page: int) -> bool:
        """Scroll to a 1-based page. Viewers without pages return False."""
        return False

    def set_doc_id(self, doc_id: str):
        """Set document ID"""
        self.doc_id = doc_id
    
    def emit_text_action(self, action: str, text: str):
        """Emit text selection signal"""
        self.text_selected.emit(
            action,
            self.doc_id,
            text,
            self.current_page,
            self.current_position
        )


class _WheelZoom(QObject):
    """Turns Ctrl + wheel into zoom steps and swallows the event so the view does not also scroll."""

    def __init__(self, viewer):
        super().__init__(viewer)
        self._viewer = viewer

    def eventFilter(self, obj, event):
        if event.type() == QEvent.Type.Wheel and event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            dy = event.angleDelta().y()
            if dy > 0:
                self._viewer.zoom_in()
            elif dy < 0:
                self._viewer.zoom_out()
            return True
        return False
