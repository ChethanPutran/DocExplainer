from typing import Optional, Dict, Any, List
import base64
import logging
import math
import os
import threading
from datetime import datetime 
from pathlib import Path
import shiboken6
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication, QWidget

from doc_explainer_sdk import DocExplainerClient, DocExplainerError, JobCancelledError, JobTimeoutError

from .comparisons import PaperComparisons
from .news import NewsDesk
from .placements import PaperPlacement
from .quick_pass import QuickPass
from .library_chat import LibraryChat
from .review_drafts import ReviewDrafts
from ..windows.main_window import MainWindow
from ..windows.about_window import AboutWindow
from ..windows.jobs_window import JobStatusWindow
from ..windows.library_window import LibraryWindow
from ..windows.progress_window import ProgressWindow
from ..windows.review_window import ReviewWindow
from ..windows.research_window import COMPLETED, ResearchWindow
from ..windows.search_window import SearchWindow
from ..utils import clock, epub_book
from ..utils.highlight_search import HighlightSearch
from ..utils.terms import Terms, seen_to
from ..utils.paper_link import file_link, paper_details
from ..utils.paper_suggestions import PREREQUISITES, suggest
from ..utils.reading_clock import ReadingClock
from ..utils.recent_files import RecentFiles
from ..utils.local_server import can_start
from ..utils.url_download import download
from ..windows.settings_window import SettingsWindow
from ..widgets.common.language_box import DOCUMENT
from doc_explainer_ui.config import UIConfig
from ..managers.theme_manager import ThemeManager
from ..managers.shortcut_manager import ShortcutManager
from ..factories.widget_factory import WidgetFactory
from ..widgets.sidebar.learn_panel import known_before
from ..widgets.viewers.highlights import HighlightStore
from ..utils.signal_utils import SignalInspector
from ..models.signals import UISignals
from ..utils.background import Background, Cancelled


NO_GRAPH = "no graph"                   # instead of the terms of a document


class WindowManager:
    """Manages windows and application lifecycle"""

    TERMS_RETRY = 60.0                         # seconds until the terms of a document are asked for again after a failure
    jobs_window: Optional[JobStatusWindow] = None
    _jobs_refreshing = False
    research_window: Optional[ResearchWindow] = None
    review_window: Optional[ReviewWindow] = None
    search_window: Optional[SearchWindow] = None
    library_chat: Optional[LibraryChat] = None              # made when it is first asked for
    comparisons: Optional[PaperComparisons] = None          # the same
    placements: Optional[PaperPlacement] = None             # the same
    news: Optional[NewsDesk] = None                         # the same
    quick: Optional[QuickPass] = None                       # the same
    review_drafts: Optional[ReviewDrafts] = None            # the same
    _highlight_search: Optional[HighlightSearch] = None
    _going_to: tuple = ()                      # (document, conversation, message or note) a search leads to, until it is on screen
    _paper_of: Optional[Dict[str, str]] = None      # doc_id -> its paper; None = not asked for yet
    _papers_before: Optional[set] = None            # the ids shown last, to notice papers that were just added
    
    def __init__(self, 
                 config: UIConfig,
                 theme_manager: ThemeManager,
                 shortcut_manager: ShortcutManager,
                 client: DocExplainerClient,
                 widget_factory: WidgetFactory,
                 signal_inspector: Optional[SignalInspector] = None):
        
        self.config = config
        self.theme_manager = theme_manager
        self.shortcut_manager = shortcut_manager
        self.client = client
        self.widget_factory = widget_factory
        self.signal_inspector = signal_inspector
        self.signals = UISignals()
        self._bg = Background()
        self._registered: set = set()  # ids the service has finished processing
        self._pages: Dict[str, tuple] = {}     # doc_id -> (pages processed, pages in the file)
        self._indexing: set = set()            # documents whose next pages are being processed now
        self._index_paused: set = set()        # of those being processed: the ones whose job is paused
        self._index_stopped: set = set()       # failed or cancelled: not retried until the reader asks
        self._last_page: Dict[str, int] = {}
        self._structures: Dict[str, Any] = {}  # doc_id -> Structure (section id -> page)
        self._terms: Dict[str, Any] = {}       # doc_id -> its ``Terms``; None = to be fetched; NO_GRAPH; not there = not known
        self._terms_upto: Dict[str, float] = {}     # doc_id -> as far as the reader has seen (math.inf = all of it)
        self._fetching_terms: set = set()
        self._sessions: Dict[str, str] = {}    # doc_id -> the conversation session in use
        self._chatting = False
        self._chat_stop: Optional[threading.Event] = None
        self._reading_clock = ReadingClock()
        self._paper_files: Dict[str, dict] = {}     # link or file being opened -> the paper it is
        self.logger = logging.getLogger(self.__class__.__name__)
        self.app = QApplication.instance()
        self.main_window: Optional[MainWindow] = None
        self.settings_window: Optional[SettingsWindow] = None
        self.about_window: Optional[AboutWindow] = None
        
        clock.set_zone(config.time.zone)
        self.recents = RecentFiles(Path.home() / '.doc_explainer' / 'recent.json', config.documents.max_recent_files)
        self.library_window: Optional[LibraryWindow] = None
        self.progress_window: Optional[ProgressWindow] = None
        self.open_documents: Dict[str, Any] = {}
        
        self.ocr_info = None                   # who reads scanned pages (the service's ``OcrInfo``); None = not known yet
        self.know_ocr()

        self._create_main_window()
        self._connect_signals()

    def know_ocr(self) -> None:
        """Ask the service who reads scanned pages (at start, and after Settings closes, where it can be switched)."""
        def known(info) -> None:
            self.ocr_info = info
        self._bg.run(lambda emit, cancel: self.client.ocr(), on_done=known,
                     on_error=lambda e: self.logger.info("Who reads scanned pages is not known: %s", e))
    
    def _create_main_window(self):
        """Create main window"""
        self.main_window = MainWindow(
            window_manager=self,
            config=self.config,
            theme_manager=self.theme_manager,
            shortcut_manager=self.shortcut_manager,
            widget_factory=self.widget_factory,
            signals=self.signals
        )
    
    def _connect_signals(self):
        """Connect signals"""
        # Connect theme changes
        self.theme_manager.theme_changed.connect(self._on_theme_changed)
        
        # Connect document signals
        self.signals.document_opened.connect(self._on_document_opened)
        self.signals.document_closed.connect(self._on_document_closed)

        # Dconnect action signals
        self.signals.explain_requested.connect(self.on_explain)
        self.signals.summarize_requested.connect(self.on_summarize)
        self.signals.ask_requested.connect(self.on_ask)
        self.signals.note_requested.connect(lambda d, text: self.add_note(d, text))
        
        # Connect voice signals if enabled
        if self.config.voice.enabled:
            self.signals.voice_input_received.connect(self._on_voice_input)
    
    def _on_theme_changed(self,  mode: str):
        """Handle theme change"""
        self.logger.info(f"Theme changed to: {mode}")
    
    def _on_document_opened(self, doc_id: str, path: str):
        """Handle document opened"""
        self.logger.info(f"Document opened: {path} with ID: {doc_id}")
        self.open_documents[doc_id] = {
            'path': path,
            'title': Path(path).name,
            'opened_at': datetime.now().isoformat()
        }
        
        self.recents.add(path)
        self.recents.link(doc_id, path)           # lets the Library reopen this document later
        self._link_paper(doc_id, path)
    
    def _on_document_closed(self, doc_id: str):
        """Handle document closed"""
        self.logger.info(f"Document closed with ID: {doc_id}")
        if doc_id in self.open_documents:
            del self.open_documents[doc_id]
    
    def _on_voice_input(self, text: str):
        """Handle voice input"""
        self.logger.info(f"Voice input received: {text}")
        # Process voice input through the service client
        # This would trigger the appropriate action
    
    def download_document_async(self, link: str, on_done, on_error, on_progress=None) -> None:
        """Fetch a linked document to a local file (not a service call: the link is fetched by this app)."""
        folder = Path(self.config.cache.location).expanduser() / "downloads"
        limit = self.config.documents.max_download_mb

        def done(path):
            if link in self._paper_files:
                self._paper_files[os.path.abspath(str(path))] = self._paper_files.pop(link)
            on_done(path)

        self._bg.run(lambda emit, cancel: download(link, folder, limit, progress=emit, cancel=cancel),
                     on_done=done, on_error=on_error, on_progress=on_progress)

    def prepare_book_async(self, path: str, on_done, on_error) -> None:
        """The PDF copy of an EPUB (made on this computer, not by the service)."""
        def done(book):
            paper = self._paper_files.pop(os.path.abspath(path), None)
            if paper:                                       # it was opened for a paper of the research list
                self._paper_files[os.path.abspath(book.path)] = paper
            on_done(book)

        self._bg.run(lambda emit, cancel: epub_book.prepare(path, cancel=cancel), on_done=done, on_error=on_error)

    def _offer_to_delete_copy(self, path: str) -> None:
        """After a book was deleted from the library: its copy holds the reader's highlights, so it goes only if they say so."""
        try:
            highlights = HighlightStore(path)
            kept = len(highlights.load())
        except OSError as e:
            self._status(f"The copy of the book was kept: {e}", 10000)
            return
        from PySide6.QtWidgets import QMessageBox
        with_it = f" with the {kept} highlight{'s' * (kept != 1)} and notes on its pages" if kept else ""
        answer = QMessageBox.question(
            self.library_window, "Delete the copy of the book",
            f"The app made a copy of “{epub_book.shown_name(path)}” with fixed pages. Delete this copy too{with_it}?\n\n"
            "The EPUB file itself is not touched.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.No)
        if answer != QMessageBox.StandardButton.Yes:
            return
        try:
            highlights.save([])
            epub_book.delete_copy(path)
        except (OSError, ValueError) as e:
            self._notify_error("Deleting the copy of the book", e)

    def is_known_file(self, path: str) -> bool:
        """This file was already processed by the server before (so opening it again changes nothing there)."""
        target = os.path.abspath(path)
        return any(os.path.abspath(p) == target for p in self.recents.linked_paths())

    def note_opened(self, path: str) -> None:
        """A file was opened (even before the server has processed it): it goes to the top of the recent list."""
        self.recents.add(path)

    def get_recent_documents(self) -> List[str]:
        """Recently opened files that still exist, newest first."""
        return self.recents.paths()

    def last_read(self) -> list:
        """(path, (page read to, pages)) of the files opened recently."""
        return [(path, self.recents.read_to(path)) for path in self.recents.paths()]

    def clear_recent_documents(self) -> None:
        self.recents.clear()

    # ------------------------------------------------------------------ progress dashboard, export
    def show_progress(self, doc_id: str) -> None:
        d = str(doc_id)
        if not self._ready(d):
            return
        if self.progress_window is None:
            self.progress_window = ProgressWindow(self.main_window if isinstance(self.main_window, QWidget) else None)
            self.progress_window.practise_requested.connect(lambda: self.practice_quiz(self._progress_doc))
            self.progress_window.refresh_requested.connect(lambda: self.refresh_progress(self._progress_doc))
            self.progress_window.not_same.connect(lambda name, other: self._about_concept(
                lambda d: self.client.not_same_concept(d, name, other)))
            self.progress_window.said_known.connect(lambda name, known: self._about_concept(lambda d: self.client.say_known(d, name, known)))
        self._progress_doc = d
        self.progress_window.show()
        self.progress_window.raise_()
        self.refresh_progress(d)

    def _about_concept(self, call) -> None:
        """The reader said something about a concept in the progress window: send it, then show what follows from it."""
        d, window = self._progress_doc, self.progress_window
        self._bg.run(lambda emit, cancel: call(d), on_done=lambda _: self.refresh_progress(d),
                     on_error=lambda e: window.set_error(getattr(e, "message", None) or str(e)))

    def refresh_progress(self, doc_id: str) -> None:
        window = self.progress_window

        def work(emit, cancel):
            doc = self.client.get_document(doc_id)
            if doc.knowledge not in ("ready", "partial"):
                return None, [], []
            return (self.client.get_learner(doc_id).model_dump(mode="json"),
                    [h.model_dump(mode="json") for h in self.client.get_history(doc_id)],
                    [r.model_dump(mode="json") for r in self.client.get_review(doc_id, time_zone=clock.zone_name() or None)])

        self._bg.run(work, on_done=lambda r: window.set_data(*r),
                     on_error=lambda e: window.set_error(getattr(e, "message", None) or str(e)))

    @staticmethod
    def write_export(path: str, markdown: str) -> None:
        """Save a conversation as Markdown, or as PDF when the file name ends in .pdf."""
        if path.lower().endswith(".pdf"):
            from PySide6.QtGui import QPageSize, QPdfWriter, QTextDocument
            writer = QPdfWriter(path)
            writer.setPageSize(QPageSize(QPageSize.PageSizeId.A4))
            doc = QTextDocument()
            doc.setMarkdown(markdown)
            doc.print_(writer)
        else:
            Path(path).write_text(markdown, encoding="utf-8")

    def export_chat(self, doc_id: str) -> None:
        d = str(doc_id)
        session = self._sessions.get(d)
        if not session:
            self._status("There is no conversation to export yet.", 5000)
            return

        self._bg.run(lambda emit, cancel: self.client.export_session(d, session, clock.zone_name()),
                     on_done=lambda export: self.save_export(export, self.main_window),
                     on_error=lambda e: self._notify_error("Exporting the conversation", e))

    def save_export(self, export, parent) -> None:
        from PySide6.QtWidgets import QFileDialog
        path, _ = QFileDialog.getSaveFileName(parent, "Export conversation", export.filename, "Markdown (*.md);;PDF (*.pdf)")
        if not path:
            return
        try:
            self.write_export(path, export.markdown)
            self._status(f"Saved {os.path.basename(path)}", 5000)
        except OSError as e:
            self._notify_error("Saving the conversation", e)

    # ------------------------------------------------------------------ the daily review
    def show_review(self) -> None:
        if self.review_window is None:
            self.review_window = window = ReviewWindow(self.main_window if isinstance(self.main_window, QWidget) else None)
            window.questions_wanted.connect(self._review_questions)
            window.answered.connect(self._review_answer)
            window.source_requested.connect(lambda d, where: self.show_source(d, where, window))
            window.export_requested.connect(self._export_review)
            window.finished_session.connect(self.count_review)
            window.set_review({"due": 0, "today": 0})
        self.show_place("review", self.review_window)
        self.count_review(quiet=False)

    # ------------------------------------------------------------------ a question to several documents
    def show_library_chat(self, collection_id: Optional[str] = None, **where) -> None:
        if self.library_chat is None:
            self.library_chat = LibraryChat(self)
            if hasattr(self.main_window, "share_voice"):
                self.main_window.share_voice(self.library_chat.panel)
        self.library_chat.show(collection_id, **where)

    # ------------------------------------------------------------------ papers side by side
    def show_comparisons(self, collection: Optional[dict] = None) -> None:
        if self.comparisons is None:
            self.comparisons = PaperComparisons(self)
        self.comparisons.show(collection)

    def show_review_drafts(self, collection: Optional[dict] = None) -> None:
        if self.review_drafts is None:
            self.review_drafts = ReviewDrafts(self)
        self.review_drafts.show(collection)

    # ------------------------------------------------------------------ search everything
    def show_search(self) -> None:
        if self.search_window is None:
            self.search_window = window = SearchWindow(self.main_window if isinstance(self.main_window, QWidget) else None)
            window.searched.connect(self._search)
            window.chosen.connect(self._open_hit)
            window.ask_requested.connect(lambda words, collection: self.show_library_chat(collection, words=words))
            self._highlight_search = HighlightSearch(HighlightStore.folder, self.recents.file.with_name("document_hashes.json"))
        window = self.search_window
        window.show()
        window.raise_()
        window.activateWindow()
        window.start(bool(self._front_path()))
        self._bg.run(lambda emit, cancel: self.client.list_collections(), on_done=lambda found: window.set_collections([c.model_dump() for c in found]),
                     on_error=lambda e: None)               # the search itself says that the service does not answer

    def _front_path(self) -> str:
        return getattr(self.main_window.tabs.currentWidget(), "current_path", None) or ""

    def _search(self, number: int, wanted: dict) -> None:
        window, client, group = self.search_window, self.client, wanted["group"]
        links, front = self.recents.links(), self._front_path() if wanted["only_this"] else ""
        doc_id = self.main_window._current_doc_id() if front else None
        # of a document read page by page, the service must keep the locked pages to itself
        by_page = [d for d, p in links.items() if p.lower().endswith(".pdf") and (self.recents.mode_for(p) or self.config.indexing.mode) == "interactive"]
        kinds = [k for k in ("titles", "text", "notes", "conversations") if group in ("", k)]

        def failed(kind_names):
            return lambda e: window.set_problem(number, kind_names, getattr(e, "message", None) or str(e))

        def done(r):
            window.add_results(number, [g.model_dump() for g in r.groups], r.complete)
        if kinds and (doc_id or not front):
            self._bg.run(lambda emit, cancel: client.search(wanted["q"], kinds, doc_id, wanted["collection_id"], by_page, wanted["limit"]),
                         on_done=done, on_error=failed(kinds))
        elif kinds:
            window.set_problem(number, kinds, "The service does not have this document yet, so only its highlights are searched.")
        if group not in ("", "highlights"):
            return
        paths = [front] if front else [*links.values(), *self.recents.paths()]

        def highlights(emit, cancel):
            known = paths
            if wanted["collection_id"]:
                inside = {p.doc_id for p in client.research_papers(wanted["collection_id"])}
                known = [p for d, p in links.items() if d in inside]
            hits = self._highlight_search.search(wanted["q"], known)
            if front or wanted["collection_id"]:
                hits = [h for h in hits if h["path"]]
            names = {p: os.path.basename(p) for p in known}
            return [{**h, "kind": "highlight", "title": names.get(h["path"], "Document not found on this computer")} for h in hits]
        self._bg.run(highlights, on_done=lambda hits: window.add_results(number, [{"kind": "highlights", "hits": hits[:wanted["limit"]],
                                                                                   "more": len(hits) > wanted["limit"]}]),
                     on_error=failed(["highlights"]))

    def _open_hit(self, hit: dict) -> None:
        window, d = self.search_window, hit.get("doc_id", "")
        if hit["kind"] == "highlight":
            if hit["path"]:
                self.main_window.show_highlight(hit["path"], hit["item"])
            else:
                self._status("The document of this highlight was moved or deleted.", 6000)
        elif not d:
            self.show_research()
        elif d == "library" or d.startswith("collection:"):
            self.show_library_chat(d.partition(":")[2], name=hit["title"], session_id=hit["session_id"], item_id=hit["ref"])
        elif hit["kind"] == "text":
            self.show_source(d, hit, window)
        elif self.main_window.focus_document(d) or (path := self._file_of(d, window)):
            if hit["kind"] != "title":
                self._going_to = (d, hit["session_id"], hit["ref"])
                self.main_window.show_chat()
            if self.main_window.viewer_for(d) is None:
                self.main_window.open_document(path)            # its conversations are loaded when the service has it
            elif self._going_to:
                self.select_session(d, hit["session_id"])
                if self._chatting:                              # refused while a reply is being written: not later either
                    self._going_to = ()

    def _news(self) -> NewsDesk:
        if self.news is None:
            self.news = NewsDesk(self)
        return self.news

    def show_news(self, make: bool = True) -> None:
        self._news().show(make)

    def check_news(self) -> None:
        self._news().check()

    def count_review(self, quiet: bool = True) -> None:
        """The number in the toolbar, and the review window if it is open. Without the service there is just no number."""
        def done(review):
            self.main_window.toolbar.set_review_count(review.today)
            if self.review_window is not None:
                self.review_window.set_review(review.model_dump())

        def failed(e):
            if not quiet and self.review_window is not None:
                self.review_window.set_error(getattr(e, "message", None) or str(e))
        self._bg.run(lambda emit, cancel: self.client.daily_review(clock.zone_name() or None), on_done=done, on_error=failed)

    def _review_questions(self, have: list, anyway: bool) -> None:
        window, how = self.review_window, self._in_language()
        self._bg.run(lambda emit, cancel: self.client.review_questions(have=have, anyway=anyway, time_zone=clock.zone_name() or None, **how),
                     on_done=lambda questions: window.add_questions([q.model_dump() for q in questions]),
                     on_error=lambda e: window.fetch_failed(getattr(e, "message", None) or str(e)))

    def _review_answer(self, doc_id: str, question_id: str, choice: int) -> None:
        window = self.review_window
        self._bg.run(lambda emit, cancel: self.client.answer_quiz(doc_id, question_id, choice),
                     on_done=lambda r: window.show_result(question_id, r.model_dump()),
                     on_error=lambda e: window.set_error(getattr(e, "message", None) or str(e)))

    def _export_review(self) -> None:
        window = self.review_window

        def done(export):
            from PySide6.QtWidgets import QFileDialog
            path, _ = QFileDialog.getSaveFileName(window, "Save for Anki (contains text from your documents)", export.filename, "Text (*.txt)")
            if not path:
                return
            try:
                Path(path).write_text(export.text, encoding="utf-8", newline="")
                window.set_exported(os.path.basename(path), export.cards, export.left_out)
            except OSError as e:
                window.set_error(f"The file could not be saved: {e}")
        self._bg.run(lambda emit, cancel: self.client.export_review(), on_done=done,
                     on_error=lambda e: window.set_error(getattr(e, "message", None) or str(e)))

    def show_place(self, name: str, window) -> None:
        """In the main window, in place of the documents."""
        if isinstance(self.main_window, QWidget):
            self.main_window.show_place(name, window)
        else:
            window.show()

    # ------------------------------------------------------------------ library
    def show_library(self) -> None:
        """Open (or raise) the library window and fetch the documents now."""
        if self.library_window is None:
            self.library_window = LibraryWindow(self.main_window if isinstance(self.main_window, QWidget) else None)
            self.library_window.refresh_requested.connect(self.refresh_library)
            self.library_window.open_requested.connect(self.open_from_library)
            self.library_window.ask_requested.connect(lambda: self.show_library_chat(""))
            self.library_window.open_file_requested.connect(lambda: self.main_window.toolbar.open_action.trigger())
            self.library_window.pages_requested.connect(self.process_more_of)
            self.library_window.delete_requested.connect(self.delete_from_library)
            self.library_window.build_graph_requested.connect(self.build_graph_for)
            self.library_window.remove_graph_requested.connect(self.remove_graph_for)
        self.show_place("library", self.library_window)
        self.refresh_library()

    def refresh_library(self) -> None:
        window = self.library_window
        if window is None:
            return
        self._bg.run(lambda emit, cancel: self.client.list_documents(),
                     on_done=lambda docs: window.set_documents(self._with_ribbons([d.model_dump(mode="json") for d in docs])),
                     on_error=lambda e: window.set_error(getattr(e, "message", None) or str(e)))

    def _with_ribbons(self, documents: list) -> list:
        """How far the reader has read is known on this computer only."""
        files = self.recents.links()
        for d in documents:
            d["read_to"] = self.recents.read_to(files.get(d["doc_id"]))
        return documents

    def read_to(self, path: str) -> int:
        return self.recents.read_to(path)[0]

    def set_read_to(self, path: str, page: int, pages: int) -> None:
        self.recents.set_read_to(path, page, pages)

    def open_from_library(self, doc_id: str) -> None:
        """Show the tab if the document is already open; otherwise open the local file it came from (asking for it if unknown)."""
        if self.main_window.focus_document(doc_id):
            return
        path = self._file_of(doc_id, self.library_window)
        if path:
            self.main_window.open_document(path)

    def _file_of(self, doc_id: str, window) -> str:
        path = self.recents.path_for(doc_id)
        if path is None:
            from PySide6.QtWidgets import QFileDialog
            path, _ = QFileDialog.getOpenFileName(window, "Where is this file on your computer?", "",
                                                  "Documents (*.pdf *.txt *.md *.html *.htm *.docx *.pptx *.epub);;All Files (*.*)")
        return path

    def show_source(self, doc_id: str, citation: dict, window=None) -> None:
        """Show a passage ({page, passage, sentence, section}) of any document of the library."""
        path = "" if self.main_window.viewer_for(doc_id) is not None else self._file_of(doc_id, window)
        if path or self.main_window.viewer_for(doc_id) is not None:
            self.main_window.show_source(doc_id, path, citation)

    def process_more_of(self, doc_id: str) -> None:
        """More pages of a document of the library, open or not."""
        def ask(document):
            from PySide6.QtWidgets import QInputDialog
            self._remember_pages(document)
            done, total = self.pages_of(doc_id)
            if not 0 < done < total:
                self.refresh_library()                      # finished meanwhile
                return
            page, ok = QInputDialog.getInt(self.library_window, "Process pages", f"Pages 1-{done} of {total} are processed.\nProcess up to page:",
                                           min(total, done + self.config.indexing.pages_step), done + 1, total)
            if ok:
                self.index_up_to(doc_id, page, then=self.refresh_library)

        self._bg.run(lambda emit, cancel: self.client.get_document(doc_id), on_done=ask,
                     on_error=lambda e: self._notify_error("Processing more pages", e))

    def build_graph_for(self, doc_id: str) -> None:
        """Build the knowledge graph of a document that has none (or an incomplete one): same document, no copy."""
        path = self.recents.path_for(doc_id)
        if path is None:
            from PySide6.QtWidgets import QFileDialog
            path, _ = QFileDialog.getOpenFileName(
                self.library_window, "Where is this file on your computer?", "",
                "Documents (*.pdf *.txt *.md *.html *.htm *.docx *.pptx);;All Files (*.*)")
            if not path:
                return
        self._status("Building the knowledge graph (this can take several minutes)...")

        def done(new_id):
            self._registered.add(str(new_id))
            self.recents.link(new_id, path)
            self._status("Knowledge graph ready", 5000)
            self.refresh_library()
            if self.main_window.focus_document(str(new_id)):
                self.refresh_learning(str(new_id))

        def start(document):
            partial = document and 0 < document.indexed_pages < document.pages      # keep to the pages done so far
            self.register_document_async(path, on_done=done, build_graph=True,
                                         pages=document.indexed_pages if partial else None,
                                         on_error=lambda m: (self._status(f"Knowledge graph failed: {m}", 10000), self.refresh_library()))

        self._bg.run(lambda emit, cancel: self.client.get_document(doc_id), on_done=start,
                     on_error=lambda e: self._notify_error("Building the knowledge graph", e))

    def remove_graph_for(self, doc_id: str) -> None:
        def done(_):
            self._status("Knowledge graph removed", 5000)
            self.refresh_library()
            if self.main_window.focus_document(doc_id):
                self.refresh_learning(doc_id)

        self._bg.run(lambda emit, cancel: self.client.delete_knowledge(doc_id), on_done=done,
                     on_error=lambda e: (self._notify_error("Removing the knowledge graph", e), self.refresh_library()))

    def delete_from_library(self, doc_id: str) -> None:
        def done(_):
            path = self.recents.path_for(doc_id)
            self._registered.discard(doc_id)
            self._structures.pop(doc_id, None)
            self._sessions.pop(doc_id, None)
            self.recents.forget_document(doc_id)
            self.main_window.close_document(doc_id)
            self._status("Document deleted from the library", 5000)
            self.refresh_library()
            if path and epub_book.about(path):
                self._offer_to_delete_copy(path)

        def failed(err):
            self._notify_error("Deleting the document", err)
            self.refresh_library()

        self._bg.run(lambda emit, cancel: self.client.delete_document(doc_id), on_done=done, on_error=failed)

    # ------------------------------------------------------------------ research: papers, queue, collections, progress
    def show_research(self) -> None:
        if self.research_window is None:
            w = self.research_window = ResearchWindow(self.main_window if isinstance(self.main_window, QWidget) else None)
            c = self.client
            w.refresh_requested.connect(self.refresh_research)
            w.open_requested.connect(self.open_paper)
            w.add_front_document_requested.connect(self.add_front_document)
            w.library_requested.connect(self._choose_library_papers)
            w.documents_chosen.connect(lambda ids: self._research("Adding the papers", lambda: c.enqueue([c.add_paper(doc_id=i).id for i in ids])))
            w.paper_saved.connect(self.save_paper)
            w.details_requested.connect(self._find_paper_details)
            w.suggestions_requested.connect(self._suggest_papers)
            w.suggestions_chosen.connect(self.add_suggestions)
            w.groups_requested.connect(self._group_papers)
            w.groups_chosen.connect(self.save_groups)
            w.status_requested.connect(lambda i, status: self.save_paper(i, {"status": status}))
            w.delete_requested.connect(lambda i: self._research("Removing the paper", lambda: c.delete_paper(i)))
            w.enqueue_requested.connect(lambda ids: self._research("Changing the queue", lambda: c.enqueue(ids)))
            w.dequeue_requested.connect(lambda i: self._research("Changing the queue", lambda: c.dequeue(i)))
            w.reorder_requested.connect(lambda ids: self._research("Changing the queue", lambda: c.reorder_queue(ids)))
            w.ask_requested.connect(lambda i, name: self.show_library_chat(i, name=name))
            w.compare_requested.connect(self.show_comparisons)
            w.review_requested.connect(self.show_review_drafts)
            w.place_requested.connect(self.place_paper)
            w.quick_pass_requested.connect(self.quick_pass)
            w.areas_requested.connect(lambda: self._placing().edit_areas())
            w.import_requested.connect(self.import_references)
            w.export_requested.connect(self.export_references)
            w.collection_saved.connect(lambda i, f: self._research("Saving the collection", lambda: c.update_collection(i, **f) if i else c.add_collection(**f)))
            w.collection_deleted.connect(lambda i: self._research("Deleting the collection", lambda: c.delete_collection(i)))
            w.collection_papers_changed.connect(lambda i, ids: self._research("Saving the collection", lambda: c.update_collection(i, paper_ids=ids)))
        self.show_place("research", self.research_window)
        self.refresh_research()

    def _placing(self) -> PaperPlacement:
        if self.placements is None:
            self.placements = PaperPlacement(self)
        return self.placements

    def quick_pass(self, papers: List[dict]) -> None:
        if self.quick is None:
            self.quick = QuickPass(self)
        self.quick.start(papers)

    def place_paper(self, paper: dict) -> None:
        self._placing().show(paper)

    def refresh_research(self) -> None:
        self._research("Loading your research", lambda: None)

    def _research(self, label: str, call, then=None, if_failed=None) -> None:
        """Run one change, then show everything afresh: a change to one paper can alter many others. Also after a failure: part of
        the change may have been made."""
        def work(emit, cancel):
            result, problem = None, None
            try:
                result = call()
            except DocExplainerError as e:
                problem = e
            graph = self.client.paper_graph()
            shown = ([p.model_dump(mode="json") for p in graph.papers], [d.model_dump(mode="json") for d in graph.dependencies],
                     [q.model_dump(mode="json") for q in self.client.reading_queue()],
                     [c.model_dump(mode="json") for c in self.client.list_collections(clock.zone_name())], self.client.research_progress(clock.zone_name()).model_dump(mode="json"),
                     [r.model_dump(mode="json") for r in graph.relations], [a.model_dump(mode="json") for a in self.client.research_areas()])
            return result, problem, shown

        def failed(e):
            self._notify_error(label, e)
            if self.research_window is not None:
                self.research_window.set_error(f"{label} failed: {getattr(e, 'message', None) or e}")
            if if_failed:
                if_failed(e)

        def done(outcome):
            result, problem, shown = outcome
            self._paper_of = {p["doc_id"]: p["id"] for p in shown[0] if p["doc_id"]}
            before, self._papers_before = self._papers_before, {p["id"] for p in shown[0]}
            if self.research_window is not None:
                self._with_ribbons(shown[0])
                self.research_window.set_data(*shown)
            if problem is not None:
                failed(problem)
            elif then:
                then(result, shown[0])
            if before is not None:
                self._offer_collections([p["id"] for p in shown[0] if p["id"] not in before and not p["collections"]], bool(shown[3]))

        self._bg.run(work, on_done=done, on_error=failed)

    def _offer_collections(self, new: List[str], there_are_collections: bool) -> None:
        """For papers just added: the collections they seem to belong to."""
        window = self.research_window
        if not (new and there_are_collections and window is not None):
            return

        def show(answer):
            fits = [{**g.model_dump(), "paper_ids": [i for i in g.paper_ids if i in new]} for g in answer.groups if g.collection_id]
            if any(g["paper_ids"] for g in fits):
                window.offer_collections(fits)

        self._bg.run(lambda emit, cancel: self.client.suggest_groups(), on_done=show,
                     on_error=lambda e: self.logger.warning(f"No collection could be suggested: {e}"))       # (the paper itself is saved)

    def _group_papers(self) -> None:
        window = self.research_window
        self._bg.run(lambda emit, cancel: self.client.suggest_groups(), on_done=lambda answer: window.show_groups(answer.model_dump()),
                     on_error=lambda e: window.no_groups(f"Could not group the papers: {getattr(e, 'message', None) or e}"))

    def import_references(self, path: str) -> None:
        """Show what a BibTeX file holds, and save it if the reader agrees."""
        def failed(e):
            self.research_window.set_error(f"The references could not be read: {getattr(e, 'message', None) or e}")

        def look(emit, cancel):
            if os.path.getsize(path) > 5_000_000:
                raise ValueError("the file is larger than 5 MB.")
            raw = Path(path).read_bytes()
            try:
                text = raw.decode("utf-8-sig")
            except UnicodeDecodeError:
                text = raw.decode("latin-1")                    # what older reference managers write
            if not text.strip():
                raise ValueError("the file is empty.")
            return text, self.client.import_references(text)

        def ask(found):
            text, read = found
            entries = [e.model_dump() for e in read.entries]
            if not entries:
                self.research_window.set_error("There are no references in this file.")
                return
            into = self.research_window.choose_references(entries)
            if into is None:
                return
            new = sum(e["state"] == "new" for e in entries)
            self._research("Importing the references", lambda: self.client.import_references(text, into or None, dry_run=False),
                           lambda *_: self.research_window.set_error(f"Imported: {new} new paper{'s' * (new != 1)}."))
        self._bg.run(look, on_done=ask, on_error=failed)

    def export_references(self, collection_id: str, path: str) -> None:
        def work(emit, cancel):
            out = self.client.export_references(collection_id or None)
            Path(path).write_text(out.text, encoding="utf-8")
            return out

        def done(out):
            names = ", ".join(f"{x.key} ({', '.join(x.missing)})" for x in out.incomplete[:3])
            more = len(out.incomplete) - 3
            self.research_window.set_error(f"Saved {out.count} reference{'s' * (out.count != 1)} in {os.path.basename(path)}."
                                           + (f" Something is missing in {len(out.incomplete)}: {names}{f' and {more} more' if more > 0 else ''}." if names else ""))
        self._bg.run(work, on_done=done, on_error=lambda e: self.research_window.set_error(f"Exporting failed: {getattr(e, 'message', None) or e}"))

    def save_groups(self, groups: List[dict]) -> None:
        """New collections, and papers at the end of existing ones, whose own papers keep their order."""
        def call():
            there = {c.id: c.paper_ids for c in self.client.list_collections()}
            for g in groups:
                into = g["collection_id"] or self.client.add_collection(g["name"]).id
                now = there.get(into, [])
                self.client.update_collection(into, paper_ids=[*now, *(i for i in g["paper_ids"] if i not in now)])

        count = sum(len(g["paper_ids"]) for g in groups)
        done = f"Put {count} paper{'s' * (count != 1)} into {len(groups)} collection{'s' * (len(groups) != 1)}."
        self._research("Saving the collections", call, lambda *_: self.research_window.set_error(done))

    def save_paper(self, paper_id: str, fields: dict, needs=(), no_longer=(), queue: bool = False) -> None:
        """Add (no id) or change a paper and what it builds on. Completing one offers the papers that this makes ready."""
        def call():
            before = {p.id: p for p in self.client.research_papers()}
            paper = self.client.update_paper(paper_id, **fields) if paper_id else self.client.add_paper(**fields)
            if queue:
                self.client.enqueue([paper.id])
            for i in no_longer:
                self.client.remove_dependency(paper.id, i)
            for i in needs:                                     # last: a circle is refused, everything else is then saved
                self.client.set_dependency(paper.id, i)
            return before, paper

        def then(result, papers):
            before, paper = result
            if paper.status in COMPLETED and not (paper.id in before and before[paper.id].status in COMPLETED):
                self.research_window.show_finished(paper.title, [p for p in papers if p["readiness"] == "ready" and p["id"] in before
                                                                 and before[p["id"]].readiness == "blocked"])

        self._research("Saving the paper", call, then if self.research_window is not None else None)

    def _find_paper_details(self, link: str) -> None:
        window = self.research_window
        self._bg.run(lambda emit, cancel: paper_details(link), on_done=lambda found: window.set_details(link, found),
                     on_error=lambda e: window.set_details(link, None, str(e)))

    def _suggest_papers(self, paper: dict, kind: str) -> None:
        window = self.research_window
        self._bg.run(lambda emit, cancel: suggest(paper, kind), on_done=lambda answer: window.show_suggestions(paper, kind, *answer),
                     on_error=lambda e: window.no_suggestions(str(e)))

    def add_suggestions(self, paper_id: str, kind: str, chosen: List[dict], queue: bool) -> None:
        """Add the papers and link each with the one they were suggested for. A link that would close a circle is left out and named."""
        def call():
            added, circular = [], []
            for found in chosen:
                other = self.client.add_paper(**{k: found[k] for k in ("title", "authors", "year", "arxiv_id", "doi", "url") if found[k]})
                added.append(other)
                try:
                    self.client.set_dependency(*((paper_id, other.id) if kind == PREREQUISITES else (other.id, paper_id)))
                except DocExplainerError as e:
                    if e.code != "dependency_cycle":
                        raise
                    circular.append(other.title)
            waiting = [p.id for p in added if p.status not in (*COMPLETED, "skipped")]
            if queue and waiting:
                self.client.enqueue(waiting)
            return len(added), circular

        def then(result, _papers):
            count, circular = result
            text = f"Added {count} paper{'s' * (count != 1)}."
            if circular:
                text += (" Not linked, because they already build on each other the other way round: " + ", ".join(f"“{t}”" for t in circular) + ".")
            self.research_window.set_error(text)

        self._research("Adding the suggested papers", call, then if self.research_window is not None else None)

    def add_front_document(self) -> None:
        doc_id = self.main_window._current_doc_id()
        if not doc_id:
            self.research_window.set_error("Open a document and wait until it is ready first.")
            return
        self._research("Adding the paper", lambda: self.client.enqueue([self.client.add_paper(doc_id=doc_id).id]))

    def _choose_library_papers(self) -> None:
        window = self.research_window
        self._bg.run(lambda emit, cancel: self.client.list_documents(),
                     on_done=lambda docs: window.choose_documents([d.model_dump(mode="json") for d in docs]),
                     on_error=lambda e: window.set_error(f"Could not load the library: {getattr(e, 'message', None) or e}"))

    def open_paper(self, paper: dict) -> None:
        """Show its document; otherwise fetch it from its link, or ask for the file. The document then belongs to the paper."""
        link = paper["arxiv_id"] or file_link(paper["url"])
        if paper["doc_id"]:
            self.open_from_library(paper["doc_id"])
        elif link:
            self._paper_files[link] = paper
            self.main_window.open_link(link)
        else:
            from PySide6.QtWidgets import QFileDialog
            path, _ = QFileDialog.getOpenFileName(self.research_window, f"Open the file of “{paper['title']}”", "",
                                                  "Documents (*.pdf *.txt *.md *.html *.htm *.docx *.pptx *.epub);;All Files (*.*)")
            if path:
                self._paper_files[os.path.abspath(path)] = paper
                self.main_window.open_document(path)

    def _link_paper(self, doc_id: str, path: str) -> None:
        paper = self._paper_files.pop(os.path.abspath(path), None)
        if paper:
            known = {k: paper[k] for k in ("title", "arxiv_id", "doi") if paper[k]}
            self._research("Linking the document to the paper", lambda: self.client.add_paper(doc_id=str(doc_id), **known))

    def track_reading(self, doc_id: str, seen: Any) -> None:
        """Called every few seconds: reading time is saved for documents that are papers."""
        done = self._reading_clock.look(str(doc_id), seen)
        if done is None or (self._paper_of is not None and done[0] not in self._paper_of):
            return

        def work(emit, cancel):
            papers = self._paper_of
            if papers is None:
                papers = {p.doc_id: p.id for p in self.client.research_papers() if p.doc_id}
            if done[0] in papers:
                self.client.add_reading_time(papers[done[0]], done[1])
            return papers

        def saved(papers):
            if self._paper_of is None:
                self._paper_of = papers
            if done[0] in papers and self.research_window is not None and self.research_window.isVisible():
                self.refresh_research()

        self._bg.run(work, on_done=saved, on_error=lambda e: self.logger.warning(f"Reading time was not saved: {e}"))

    # ------------------------------------------------------------------ service calls
    # Every call to the service runs on a worker thread (Background); results come back here on the
    # GUI thread. Registration in particular can take many minutes (it is a background job on the
    # server), so nothing in this class may block on it.

    def _status(self, message: str, ms: int = 0) -> None:
        status_bar = getattr(self.main_window, "statusBar", None)
        if callable(status_bar):
            status_bar().showMessage(message, ms)

    def _notify_error(self, action: str, err: Exception) -> None:
        """Log a failed service call and tell the user in the status bar (never raise into Qt)."""
        message = getattr(err, "message", None) or str(err)
        self.logger.warning(f"{action} failed: {err}")
        self._status(f"{action} failed: {message}", 10000)

    @staticmethod
    def _describe(job) -> str:
        if job.state == "queued":
            where = f" (position {job.queue_position})" if job.queue_position else ""
            return f"Waiting to process the document{where}..."
        if job.state == "running":
            return "Processing the document (this can take several minutes)..."
        if job.state == "paused":
            return "Document processing is paused. Resume it from Job status."
        if job.state == "cancelled":
            return "Document processing was cancelled"
        return "Document ready" if job.state == "succeeded" else "Document processing failed"

    def register_document_async(self, path: str, on_done=None, on_error=None, on_progress=None, on_cancelled=None,
                                build_graph: bool = True, pages: Optional[int] = None) -> None:
        """Upload ``path`` and wait for the service to process it, without blocking the UI.

        ``on_done(doc_id)`` / ``on_error(message)`` / ``on_progress(job)`` run on the GUI thread.
        Uploading identical content again is instant: the service returns the existing document.
        """
        self.logger.info(f"Registering document: {path}")

        def work(emit, cancel):
            job = self.client.start_registration(path, build_graph=build_graph, **({"pages": pages} if pages else {}))
            return self._wait_for(job, emit, cancel)

        def done(document):
            self._registered.add(document.doc_id)
            self._structures.pop(document.doc_id, None)
            self._remember_pages(document)
            self.logger.info(f"Document registered with ID: {document.doc_id}")
            self._status("Document ready", 4000)
            if on_done:
                on_done(document.doc_id)

        def failed(err):
            if isinstance(err, JobCancelledError):          # the user's own choice: not an error to apologise for
                self._status("Document processing was cancelled", 6000)
                if on_cancelled:
                    on_cancelled()
                elif on_error:
                    on_error("Processing was cancelled.")
                return
            self._notify_error("Opening the document", err)
            if on_error:
                on_error(getattr(err, "message", None) or str(err))

        def progress(job):
            self._status(self._describe(job))
            if on_progress:
                on_progress(job)

        self._bg.run(work, on_done=done, on_error=failed, on_progress=progress)

    def _wait_for(self, job, emit, cancel):
        """(Worker thread) wait for a job and return its document; raises what the service reports."""
        emit(job)
        while not job.done:
            if cancel.is_set():
                raise Cancelled()
            try:  # wait in short slices so a closing application can interrupt us
                job = self.client.wait_for_job(job.job_id, timeout=2.0, poll_interval=0.5, on_update=emit)
            except JobTimeoutError as t:
                job = t.job or job
        if job.state in ("failed", "cancelled"):  # re-raise through the SDK's own mapping
            self.client.wait_for_job(job.job_id)
        return job.document

    # ------------------------------------------------------------------ processing a long document bit by bit
    def _remember_pages(self, document) -> None:
        done, total = getattr(document, "indexed_pages", 0), getattr(document, "pages", 0)
        self._pages[document.doc_id] = (done, total)
        if 0 < done < total:
            self._status(f"Pages 1-{done} of {total} are processed", 8000)
        self._show_locks(document.doc_id)

    def mode_of(self, doc_id: str) -> str:
        """The reading mode of an open document (chosen when it was opened)."""
        viewer = getattr(getattr(self, "main_window", None), "viewer_for", lambda _d: None)(doc_id)
        return getattr(viewer, "index_mode", None) or self.config.indexing.mode

    def saved_mode(self, path: str) -> Optional[str]:
        return self.recents.mode_for(path)

    def save_mode(self, path: str, mode: Optional[str]) -> None:
        self.recents.set_mode(path, mode)

    def _show_locks(self, doc_id: str, busy: bool = False) -> None:
        """Interactive mode: an open PDF shows as many pages as have been processed."""
        viewer = getattr(self.main_window, "viewer_for", lambda _d: None)(doc_id)
        done, total = self.pages_of(doc_id)
        if total and hasattr(viewer, "set_unlocked") and self.mode_of(doc_id) == "interactive":
            viewer.set_unlocked(done if 0 < done < total else None, busy)

    def finish_page(self, doc_id: str, page: int) -> None:
        """The reader finished the last unlocked page: process and open the next one."""
        done, total = self.pages_of(doc_id)
        if page == done < total:
            self.index_up_to(doc_id, done + 1)
    def pages_of(self, doc_id: str) -> tuple:
        """``(processed, total)``; ``(0, 0)`` when unknown."""
        return self._pages.get(str(doc_id), (0, 0))

    def reading(self, doc_id: str, page: int) -> None:
        """Called every few seconds with the page on screen: process further before the reader gets there."""
        d = str(doc_id)
        settled, self._last_page[d] = self._last_page.get(d) == page, page
        done, total = self.pages_of(d)
        if (self.mode_of(d) != "as_read" or not settled or not 0 < done < total
                or d in self._indexing or d in self._index_stopped or page < done - 2):
            return                  # (``settled``: flipping through to the references should not process everything)
        self.index_up_to(d, max(done + self.config.indexing.pages_step, page), asked=False)

    def index_up_to(self, doc_id: str, page: int, asked: bool = True, then=None) -> None:
        """``then``: instead of going to the document when it is done."""
        d = str(doc_id)
        if asked:
            self._index_stopped.discard(d)
        if d in self._index_paused:                 # asking for the pages again is asking to go on
            self._status("Going on with the pages...")
            self._bg.run(lambda emit, cancel: self.client.index_pages(d, page), on_error=lambda e: self._notify_error("Processing more pages", e))
            return
        if d in self._indexing:
            self._status("Pages are already being processed. Try again when that has finished.", 6000)
            return
        self._indexing.add(d)
        self._show_locks(d, busy=True)

        def work(emit, cancel):
            return self._wait_for(self.client.index_pages(d, page), emit, cancel)

        def done(document):
            self._indexing.discard(d)
            self._index_paused.discard(d)
            self._structures.pop(d, None)
            self._remember_pages(document)
            if then:
                then()
            if self.main_window.focus_document(d) if asked and not then else self.main_window.viewer_for(d):
                self.refresh_learning(d)

        def failed(err):
            self._indexing.discard(d)
            self._index_paused.discard(d)
            self._index_stopped.add(d)
            self._show_locks(d)
            if isinstance(err, JobCancelledError):
                self._status("Processing more pages was cancelled", 6000)
            else:
                self._notify_error("Processing more pages", err)

        def progress(job):
            self._status(self._describe(job))
            paused = job.state == "paused"
            if paused != (d in self._index_paused):         # (only then: showing the locks draws the pages again)
                (self._index_paused.add if paused else self._index_paused.discard)(d)
                self._show_locks(d, busy=not paused)        # the page's button works again while it is paused

        self._status(f"Processing up to page {page}...")
        self._bg.run(work, on_done=done, on_error=failed, on_progress=progress)

    def remember_tabs(self, tabs: list, front: str) -> None:
        self.recents.set_open(tabs, front)

    def open_at_start(self, path: Optional[str] = None) -> None:
        """The documents that were open last time (unless the settings say no), and the one named on the command line."""
        tabs, front = self.recents.open_tabs() if self.config.startup.open_last_docs else ([], "")
        path = os.path.abspath(path) if path else ""
        if path in [p for p, _ in tabs]:
            front, path = path, ""
        if tabs:
            self.logger.info(f"Reopening {len(tabs)} document(s)")
            self.main_window.reopen(tabs, front)
        if path:
            self.main_window.open_document(path)

    def _ready(self, doc_id) -> bool:
        if str(doc_id) in self._registered:
            return True
        self._status("This document is still being processed. Try again when it is ready.", 6000)
        return False

    # ------------------------------------------------------------------ the conversation
    def _chat_panel(self):
        return self.main_window.sidebar.chat_panel

    def _chat(self, doc_id, kind: str, text: str, locate, display: Optional[str] = None, context: Optional[str] = None) -> None:
        """One turn, streamed: the question appears at once, then status messages, then the reply as it is written."""
        d = str(doc_id)
        if not self._ready(d):
            return
        if self.library_chat is not None and self.library_chat.busy:
            self._status("The tutor is still answering in the window \"Ask my library\". Stop it there, or wait a moment.", 5000)
            return
        if self._chatting:
            self._status("The tutor is still answering. Stop it first, or wait a moment.", 4000)
            return
        panel = self._chat_panel()
        stop = self._chat_stop = threading.Event()
        self._chatting = True
        image = getattr(panel, "image", lambda: None)() if kind == "ask" else None
        panel.add_user_message(f"[Picture] {display or text}" if image else display or text)
        panel.begin_reply()
        panel.set_status("Understanding your request")
        session_id = self._sessions.get(d)
        mode = context or getattr(panel, "context_mode", lambda: "earlier")()
        extra = {} if mode == "earlier" else {"context": mode}
        if getattr(panel, "visualize_enabled", lambda: False)():
            extra["visualize"] = True
        if panel.level():
            extra["level"] = panel.level()
        if panel.background():
            extra["background"] = panel.background()
        extra.update(self._in_language())
        if image:
            extra["image"] = base64.b64encode(image).decode()

        def work(emit, cancel):
            section = locate()
            events = self.client.chat_stream(d, text, kind=kind, section_id=section, session_id=session_id, **extra)
            try:
                for ev in events:
                    if stop.is_set() or cancel.is_set():
                        raise Cancelled()
                    emit(ev)
            finally:
                events.close()                      # drops the connection if we stopped early

        def progress(ev):
            if stop.is_set():
                return                              # the reader pressed Stop: ignore what is still in flight
            if ev.type == "session":
                self._sessions[d] = ev.data["id"]
            elif ev.type == "status":
                panel.set_status(ev.data.get("text", ""))
            elif ev.type == "delta":
                panel.append_delta(ev.text)
            elif ev.type == "done":
                panel.finish_reply(ev.data)
                self.main_window.sidebar.on_reply_done(ev.data)

        def done(_):
            if stop is self._chat_stop:
                self._chatting = False
            if not stop.is_set():
                self.load_sessions(d, show=False)

        def failed(err):
            if stop is self._chat_stop:
                self._chatting = False
            if stop.is_set():
                return
            self._notify_error(kind.capitalize(), err)
            panel.fail_reply(getattr(err, "message", None) or str(err))

        self._bg.run(work, on_done=done, on_error=failed, on_progress=progress)

    def stop_chat(self) -> None:
        """The reader pressed Stop: keep what has been written so far."""
        if self._chat_stop is not None:
            self._chat_stop.set()
        self._chatting = False
        self._chat_panel().stop_reply()

    def _locator(self, d: str, page: int, position: int):
        """The section a question is about. Viewers without pages find it from the text position; others use the page."""
        def locate():
            viewer = getattr(self.main_window, "viewer_for", lambda _d: None)(d)
            find = getattr(viewer, "section_at_position", None)
            if find is not None:
                structure = self._structures.get(d) or self.client.get_structure(d)
                self._structures[d] = structure
                section = find([(int(s.ordinal), s.title) for s in structure.sections])
                if section is not None:
                    return section
            return self.client.get_section_id(d, page, position)
        return locate

    @staticmethod
    def _quote(text: str, n: int = 160) -> str:
        text = " ".join(text.split())
        return text if len(text) <= n else text[:n].rstrip() + "..."

    def on_explain(self, doc_id, text: str, page: int, position: int):
        """Handle explain action"""
        self.logger.info(f"Explain requested for doc {doc_id}")
        d = str(doc_id)
        self._chat(d, "explain", text, self._locator(d, page, position), f"Explain: \u201c{self._quote(text)}\u201d")

    def on_summarize(self, doc_id, text: str, page: int, position: int):
        """Handle summarize action"""
        self.logger.info(f"Summarize requested for doc {doc_id}")
        d = str(doc_id)
        self._chat(d, "summarize", text, self._locator(d, page, position), f"Summarize: \u201c{self._quote(text)}\u201d")

    def on_ask(self, doc_id, text: str, page: int, position: int):
        """Handle ask action (typed, spoken, a follow-up, or from the right-click menu)"""
        self.logger.info(f"Ask requested for doc {doc_id}")
        d = str(doc_id)
        self._chat(d, "ask", text, self._locator(d, page, position))

    def ask_again(self, doc_id, text: str, page: int, position: int) -> None:
        """"Explain that again": only makes sense with the conversation, so it is sent even when only selections are used."""
        d = str(doc_id)
        self._chat_panel().interrupt_voice()
        self._chat(d, "ask", text, self._locator(d, page, position), context="earlier")

    def save_level(self, doc_id: str, level: str) -> None:
        self.recents.set_level(doc_id, level)

    def save_background(self, text: str) -> None:
        self.config.explanation.background = text
        self.config.save()

    def save_language(self, setting: str) -> None:
        """One setting for the whole app: the language a person thinks in does not depend on the document."""
        self.config.explanation.language = setting
        self.config.save()
        self._show_language()

    def _show_language(self) -> None:
        for panel in (self._chat_panel(), self.library_chat.panel if self.library_chat is not None else None):
            if panel is not None:
                panel.set_language(self.config.explanation.language)

    def _in_language(self) -> dict:
        """For the requests whose answer is read by the reader; nothing for the language of the document."""
        language = self.config.explanation.language
        return {} if language in ("", DOCUMENT) else {"language": language}

    def _show_pitch(self, d: str) -> None:
        """The level chosen for this document, and what the reader said about themselves."""
        panel = self._chat_panel()
        panel.set_level(self.recents.level_for(d) or self.config.explanation.level)
        panel.set_background(self.config.explanation.background or "")
        panel.set_language(self.config.explanation.language)

    # ------------------------------------------------------------------ sessions and notes
    def load_sessions(self, doc_id: str, select: Optional[str] = None, show: bool = True) -> None:
        """Fetch the document's sessions; ``show`` also displays the chosen one's history."""
        d = str(doc_id)
        going = self._going_to if show and self._going_to[:1] == (d,) else ()

        def work(emit, cancel):
            sessions = self.client.list_sessions(d)
            chosen = select or (going[1] if going else "") or self._sessions.get(d) or (sessions[0].id if sessions else "")
            if chosen and not any(s.id == chosen for s in sessions):
                chosen = sessions[0].id if sessions else ""
            detail = self.client.get_session(d, chosen) if (show and chosen) else None
            return sessions, chosen, detail

        def done(result):
            sessions, chosen, detail = result
            if chosen:
                self._sessions[d] = chosen
            else:
                self._sessions.pop(d, None)
            if not self._is_current(d):
                return
            panel = self._chat_panel()
            panel.set_sessions([s.model_dump() for s in sessions], chosen)
            if show:
                if detail is not None:
                    panel.show_history([m.model_dump() for m in detail.messages], [n.model_dump() for n in detail.notes])
                else:
                    panel.show_history([], [])
                self.main_window.sidebar.on_history([m.model_dump() for m in detail.messages] if detail is not None else [])
                if going and going == self._going_to:
                    self._going_to = ()
                    panel.show_item(going[2])

        self._bg.run(work, on_done=done, on_error=lambda e: self._notify_error("Loading conversations", e))

    def _session_action(self, d: str, label: str, call, then=None) -> None:
        if not self._ready(d):
            return

        def done(result):
            if then:
                then(result)

        self._bg.run(lambda emit, cancel: call(), on_done=done, on_error=lambda e: self._notify_error(label, e))

    def select_session(self, doc_id: str, session_id: str) -> None:
        d = str(doc_id)
        if self._chatting:
            self._status("Wait for the reply to finish before switching sessions.", 4000)
            self.load_sessions(d, show=False)
            return
        self._sessions[d] = session_id
        self.load_sessions(d, select=session_id)

    def new_session(self, doc_id: str) -> None:
        d = str(doc_id)
        self._session_action(d, "Creating a session", lambda: self.client.create_session(d),
                             lambda s: (self._sessions.__setitem__(d, s.id), self.load_sessions(d, select=s.id)))

    def rename_session(self, doc_id: str, session_id: str, title: str) -> None:
        d = str(doc_id)
        self._session_action(d, "Renaming the session", lambda: self.client.rename_session(d, session_id, title),
                             lambda _: self.load_sessions(d, show=False))

    def delete_session(self, doc_id: str, session_id: str) -> None:
        d = str(doc_id)

        def after(_):
            if self._sessions.get(d) == session_id:
                self._sessions.pop(d, None)
            self.load_sessions(d)
        self._session_action(d, "Deleting the session", lambda: self.client.delete_session(d, session_id), after)

    def _ensure_session(self, d: str) -> str:
        """The session notes go to: the one in use, else a new one (called on a worker thread)."""
        sid = self._sessions.get(d)
        if sid:
            return sid
        sid = self.client.create_session(d).id
        self._sessions[d] = sid
        return sid

    def _refresh_notes(self, d: str) -> None:
        sid = self._sessions.get(d)
        if not sid:
            return

        def done(detail):
            if self._is_current(d):
                self._chat_panel().set_notes([n.model_dump() for n in detail.notes])
                self.load_sessions(d, show=False)
        self._bg.run(lambda emit, cancel: self.client.get_session(d, sid), on_done=done,
                     on_error=lambda e: self._notify_error("Loading notes", e))

    def add_note(self, doc_id: str, text: str) -> None:
        d = str(doc_id)
        self._session_action(d, "Saving the note", lambda: self.client.add_note(d, self._ensure_session(d), text),
                             lambda _: (self._status("Note saved", 3000), self._refresh_notes(d)))

    def edit_note(self, doc_id: str, note_id: str, text: str) -> None:
        d = str(doc_id)
        self._session_action(d, "Saving the note", lambda: self.client.edit_note(d, self._ensure_session(d), note_id, text),
                             lambda _: self._refresh_notes(d))

    def delete_note(self, doc_id: str, note_id: str) -> None:
        d = str(doc_id)
        self._session_action(d, "Deleting the note", lambda: self.client.delete_note(d, self._ensure_session(d), note_id),
                             lambda _: self._refresh_notes(d))

    def summarize_session(self, doc_id: str) -> None:
        d = str(doc_id)
        if not self._sessions.get(d):
            self._status("Ask something first: there is no conversation to summarize yet.", 5000)
            return
        sid = self._sessions[d]
        self._status("Writing a summary of this session...")
        self._session_action(d, "Summarizing the session", lambda: self.client.summarize_session(d, sid, **self._in_language()),
                             lambda _: (self._status("Summary added to your notes", 5000), self._refresh_notes(d)))

    def finish_section(self, doc_id: str, page: int, position: int) -> None:
        """"I finished this section": the section the reader is looking at right now."""
        d = str(doc_id)

        def work(emit, cancel):
            section = self.client.get_section_id(d, page, position)
            self.client.mark_progress(d, section)
            return section

        if not self._ready(d):
            return
        self._bg.run(work, on_done=lambda s: (self._status("Noted: you finished this section", 4000), self.refresh_learning(d)),
                     on_error=lambda e: self._notify_error("Saving your progress", e))

    # ------------------------------------------------------------------ learning: knowledge, quizzes, feedback, resources
    # Results are dropped when the user has meanwhile switched to another document.

    def _learn(self):
        return self.main_window.sidebar.learn_panel

    def _is_current(self, doc_id) -> bool:
        return self._learn().doc_id == str(doc_id)

    def show_document(self, doc_id: str) -> None:
        """A document became the active one: fill the Learn and Resources tabs for it."""
        d = str(doc_id)
        sidebar = self.main_window.sidebar
        self._show_pitch(d)
        sidebar.learn_panel.set_document(d)
        sidebar.recommendations_panel.clear()
        sidebar.recommendations_panel.set_document(d)
        sidebar.lab_panel.set_document(d)
        if d in self._registered and sidebar.tab_widget.currentWidget() is sidebar.lab_panel:
            self.refresh_lab(d)
        if d in self._registered:
            self.refresh_learning(d)
            self.load_sessions(d)

    # ------------------------------------------------------------------ from the paper to a model in Modelwright (D09)
    def _lab(self):
        return self.main_window.sidebar.lab_panel

    def _lab_call(self, doc_id: str, label: str, call, then=None, reload: bool = True) -> None:
        """One lab request on a worker thread; the panel says what is under way, and afterwards shows everything again
        (a build adds a model, a removal takes one away). A result for a document that is no longer shown is dropped."""
        d, panel = str(doc_id), self._lab()
        panel.set_busy(label + "...")
        panel.show_error("")

        def work(emit, cancel):
            result = call()
            return result, (self._lab_state(d) if reload else None)

        def done(outcome):
            result, state = outcome
            if panel.doc_id != d:
                return
            panel.set_busy("")
            if state is not None:
                panel.set_data(*state)
            if then:
                then(result)

        def failed(e):
            self._notify_error(label, e)
            if panel.doc_id == d:
                panel.set_busy("")
                panel.show_error(f"{label} failed: {getattr(e, 'message', None) or e}")

        self._bg.run(work, on_done=done, on_error=failed)

    def _lab_state(self, d: str):
        """The paper's spec (None before it is read), its models and its comparisons, as plain dicts."""
        try:
            spec = self.client.get_spec(d).model_dump(mode="json")
        except DocExplainerError as e:
            if e.code != "spec_not_found":               # a missing document is a real failure
                raise
            spec = None
        return (spec, [m.model_dump(mode="json") for m in self.client.lab_models(d)],
                [e.model_dump(mode="json") for e in self.client.lab_experiments(d)], self.client.lab_project(d).model_dump(mode="json"))

    def _ask_modelwright(self):
        """Its status, and the projects the token can open: none when it cannot list them (an older Modelwright, a refused token)."""
        status, projects = self.client.lab_status().model_dump(mode="json"), []
        if status.get("reachable"):
            try:
                projects = [p.model_dump(mode="json") for p in self.client.lab_projects()]
            except DocExplainerError as e:
                self.logger.info("Modelwright did not list its projects: %s", getattr(e, "code", e))
        return status, projects

    def _modelwright_known(self, answer) -> None:
        self._lab_status, self._lab_projects = answer
        self._lab().set_status(answer[0])
        self._lab().set_projects(answer[1])

    def refresh_lab(self, doc_id: str, ask_modelwright: bool = False) -> None:
        """Fill the Paper to model tab. Modelwright is asked once per run of the app (and again on Refresh): it may be off."""
        d, panel = str(doc_id), self._lab()
        lab = self.config.lab
        if not getattr(self, "_lab_defaults_set", False):
            panel.set_defaults(lab.seeds, lab.data_seed, lab.metric)
            self._lab_defaults_set = True
        panel.set_document(d)
        ask = ask_modelwright or getattr(self, "_lab_status", None) is None
        self._lab_call(d, "Loading the paper's models",
                       lambda: self._ask_modelwright() if ask else (self._lab_status, getattr(self, "_lab_projects", [])),
                       then=self._modelwright_known)

    def choose_lab_project(self, doc_id: str, project: str) -> None:
        """Where the paper's new models go; models built before stay in their project."""
        self._lab_call(doc_id, "Choosing the Modelwright project", lambda: self.client.set_lab_project(str(doc_id), project))

    def read_paper(self, doc_id: str) -> None:
        self._lab_call(doc_id, "Reading the paper (one model call, up to a few minutes)", lambda: self.client.extract_spec(str(doc_id)))

    def save_spec(self, doc_id: str, spec: dict) -> None:
        self._lab_call(doc_id, "Saving your changes", lambda: self.client.update_spec(str(doc_id), spec))

    def build_lab_model(self, doc_id: str, role: str, idea: str = "", based_on: str = "") -> None:
        label = ("Building the paper's model in Modelwright" if role == "baseline" else "Building your idea in Modelwright")
        self._lab_call(doc_id, label + " (a few model calls)",
                       lambda: self.client.build_model(str(doc_id), role=role, idea=idea or None, based_on=based_on or None),
                       then=lambda model: role == "variant" and self._lab().idea_built())

    def remove_lab_model(self, doc_id: str, model_id: str) -> None:
        self._lab_call(doc_id, "Removing the model", lambda: self.client.remove_lab_model(str(doc_id), model_id))

    def start_lab_experiment(self, doc_id: str, body: dict) -> None:
        self._lab_call(doc_id, "Starting the comparison in Modelwright",
                       lambda: self.client.start_experiment(str(doc_id), body["model_ids"], dataset=body["dataset"], seeds=body["seeds"],
                                                            data_seed=body["data_seed"], metric=body["metric"]),
                       then=lambda exp: self.open_lab_experiment(str(doc_id), exp.id))

    def open_lab_experiment(self, doc_id: str, experiment_id: str) -> None:
        self._lab_call(doc_id, "Asking Modelwright for the result",
                       lambda: self.client.lab_experiment(str(doc_id), experiment_id).model_dump(mode="json"),
                       then=self._lab().set_detail, reload=False)

    def refresh_learning(self, doc_id: str) -> None:
        """Knowledge-build status, the learner's level and what to review."""
        d = str(doc_id)

        def work(emit, cancel):
            doc = self.client.get_document(d)
            learner = None
            if doc.knowledge in ("ready", "partial"):
                learner = self.client.get_learner(d)
            return doc, learner

        def done(result):
            doc, learner = result
            if not self._is_current(d):
                return
            self._terms[d] = None if learner else NO_GRAPH                  # (new, or with other beliefs)
            self.keep_terms(d)
            panel = self._learn()
            panel.set_knowledge(doc.knowledge, doc.sections, doc.concepts)
            if learner:
                beliefs = [b.model_dump() for b in learner.concepts]
                panel.set_learner(learner.level, beliefs, known_before(learner.model_dump()))
                self.main_window.sidebar.recommendations_panel.set_review(beliefs)
                self.count_review()

        self._bg.run(work, on_done=done, on_error=lambda e: self._notify_error("Loading learning status", e))

    # ------------------------------------------------------------------ definitions on hover
    def keep_terms(self, doc_id: str) -> None:
        """Called every few seconds: the viewer of a document has the terms the reader has met. They are fetched when they are not known,
        and again when the reader has come further than before."""
        d = str(doc_id)
        viewer = getattr(self.main_window, "viewer_for", lambda _: None)(d)
        if viewer is None or not hasattr(viewer, "set_terms"):
            return
        known = self._terms.get(d)
        if not self.config.reading.hover_definitions or known is NO_GRAPH:
            viewer.set_terms(Terms([]) if known is NO_GRAPH and self.config.reading.hover_definitions else None, known is NO_GRAPH)
            return
        if d not in self._terms or d in self._fetching_terms:               # (whether there is a graph is not known yet)
            return
        structure, upto = self._structures.get(d), 0
        if structure is not None:
            before = self._terms_upto.get(d, 0)
            upto = max(before, seen_to(structure.sections, viewer))
            if known is not None and upto == before:
                if viewer.terms is not known:                               # a viewer that was built again
                    viewer.set_terms(known)
                return
        self._fetching_terms.add(d)

        def work(emit, cancel):
            if structure is None:
                return self.client.get_structure(d), None
            return structure, [t.model_dump() for t in self.client.get_terms(d, None if upto == math.inf else upto)]

        def done(result):
            self._fetching_terms.discard(d)
            self._structures[d], terms = result
            if terms is not None and d in self._terms and self._terms[d] is not NO_GRAPH:
                self._terms[d], self._terms_upto[d] = Terms(terms), upto
            self.keep_terms(d)

        def failed(e):                                                      # nothing is shown on hover; not asked again with every call
            QTimer.singleShot(int(self.TERMS_RETRY * 1000), lambda: self._fetching_terms.discard(d))
            logging.getLogger(__name__).warning("The terms could not be loaded: %s", type(e).__name__)
        self._bg.run(work, on_done=done, on_error=failed)

    # ------------------------------------------------------------------ equations and figures (docs/design/d14-equations-and-figures.md)
    def load_regions(self, doc_id: str, page: int, viewer) -> None:
        """A page came into sight: where its equations, figures and tables are. Without an answer there are no frames, and Snip still works."""
        d = str(doc_id)
        if d not in self._registered:
            return

        def done(regions):
            if shiboken6.isValid(viewer) and str(viewer.doc_id) == d:
                viewer.set_regions(page, [r.model_dump() for r in regions])

        def failed(e):
            logging.getLogger(__name__).info("No equations and figures for page %s: %s", page, type(e).__name__)
        self._bg.run(lambda emit, cancel: self.client.get_regions(d, page), on_done=done, on_error=failed)

    def explain_region(self, doc_id: str, card, again: bool = False) -> None:
        """Fills a card. The reader may close the document or start another conversation meanwhile: then the card is gone, and the
        explanation is kept by the service."""
        card.wait()

        def done(answer):
            if shiboken6.isValid(card):
                card.show_answer(answer.model_dump())

        def failed(e):
            self.logger.warning(f"Explaining a region failed: {e}")
            if shiboken6.isValid(card):
                card.fail(getattr(e, "message", None) or str(e))
        how = self._in_language()
        self._bg.run(lambda emit, cancel: self.client.explain_region(str(doc_id), card.region["id"], again, **how), on_done=done, on_error=failed)

    def start_diagnostic(self, doc_id: str, level: str, topics: list) -> None:
        d = str(doc_id)
        self._quiz_call(d, "diagnostic", lambda: self.client.start_diagnostic(d, level, known_topics=topics, **self._in_language()).questions)

    def practice_quiz(self, doc_id: str, section_id: Optional[int] = None) -> None:
        d = str(doc_id)
        self._quiz_call(d, "practice", lambda: self.client.practice_quiz(d, section_id=section_id, count=5, **self._in_language()))

    def _quiz_call(self, d: str, kind: str, call) -> None:
        if not self._ready(d):
            return
        self._status("Preparing questions...")

        def done(questions):
            self._status("Questions ready", 3000)
            if self._is_current(d):
                self._learn().show_questions([q.model_dump() for q in questions], kind)

        def failed(e):
            self._notify_error("Preparing questions", e)
            if self._is_current(d):
                self._learn().show_questions([], kind)
                self._learn().set_message(getattr(e, "message", None) or str(e))

        self._bg.run(lambda emit, cancel: call(), on_done=done, on_error=failed)

    def answer_quiz(self, doc_id: str, question_id: str, choice: int) -> None:
        d = str(doc_id)

        def done(result):
            if self._is_current(d):
                self._learn().show_answer(result.model_dump(), choice)

        def failed(e):
            self._notify_error("Checking the answer", e)
            if self._is_current(d):
                self._learn().show_answer_error(getattr(e, "message", None) or str(e))

        self._bg.run(lambda emit, cancel: self.client.answer_quiz(d, question_id, choice), on_done=done, on_error=failed)

    def quiz_finished(self, doc_id: str, kind: str) -> None:
        """Finishing a level check re-estimates the learner; either way, refresh what the tutor knows."""
        d = str(doc_id)
        if kind != "diagnostic":
            self.refresh_learning(d)
            return

        def done(_):
            self._status("Your level was updated", 4000)
            self.refresh_learning(d)

        self._bg.run(lambda emit, cancel: self.client.finish_diagnostic(d), on_done=done,
                     on_error=lambda e: self._notify_error("Updating your level", e))

    def send_feedback(self, doc_id: str, verdict: str, concept_ids: list) -> None:
        d = str(doc_id)
        if not concept_ids:
            return

        def done(_):
            self.refresh_learning(d)

        self._bg.run(lambda emit, cancel: self.client.send_feedback(d, verdict, concept_ids), on_done=done,
                     on_error=lambda e: self._notify_error("Sending feedback", e))

    def mark_progress(self, doc_id: str, section_id: int) -> None:
        d = str(doc_id)
        if d in self._registered:
            self._bg.run(lambda emit, cancel: self.client.mark_progress(d, section_id),
                         on_error=lambda e: self._notify_error("Saving your progress", e))

    def load_sections(self, doc_id: str, on_done) -> None:
        """The headings of a document, for ``on_done`` (nothing if its tab was closed meanwhile)."""
        d = str(doc_id)

        def work(emit, cancel):
            self._structures[d] = structure = self._structures.get(d) or self.client.get_structure(d)
            return structure.sections

        def done(sections):
            if self.main_window.viewer_for(d) is not None:
                on_done(sections)

        self._bg.run(work, on_done=done, on_error=lambda e: self._notify_error("Loading the contents", e))

    def go_to_section(self, doc_id: str, section_id: str) -> None:
        """Scroll the document to a section named by a ``doc://`` resource."""
        d = str(doc_id)

        def work(emit, cancel):
            structure = self._structures.get(d) or self.client.get_structure(d)
            self._structures[d] = structure
            return next((s for s in structure.sections if s.id == section_id), None)

        def done(section):
            if section is None:
                self._status("That section is no longer in the document", 5000)
            else:
                self.main_window.show_section(d, section.page_start, section.title)

        self._bg.run(work, on_done=done, on_error=lambda e: self._notify_error("Opening the section", e))

    def show_jobs(self) -> None:
        """Show the job status in place of the documents and fetch fresh data now; it refreshes itself while visible."""
        if self.jobs_window is None:
            self.jobs_window = JobStatusWindow(self.main_window if isinstance(self.main_window, QWidget) else None)
            self.jobs_window.refresh_requested.connect(self.refresh_jobs)
            self.jobs_window.pause_requested.connect(self.pause_job)
            self.jobs_window.resume_requested.connect(self.resume_job)
            self.jobs_window.cancel_requested.connect(self.cancel_job)
        self.show_place("jobs", self.jobs_window)
        self.refresh_jobs()

    def refresh_jobs(self) -> None:
        window = self.jobs_window
        if window is None or self._jobs_refreshing:
            return
        self._jobs_refreshing = True          # a slow server must not pile up requests behind the timer

        def finish():
            self._jobs_refreshing = False

        def done(jobs):
            finish()
            window.set_jobs([j.model_dump(mode="json") for j in jobs])

        def failed(err):
            finish()
            window.set_error(getattr(err, "message", None) or str(err))

        self._bg.run(lambda emit, cancel: self.client.list_jobs(), on_done=done, on_error=failed)

    def _job_action(self, label: str, call) -> None:
        def done(_):
            self.refresh_jobs()
        self._bg.run(lambda emit, cancel: call(), on_done=done, on_error=lambda e: (self._notify_error(label, e), self.refresh_jobs()))

    def pause_job(self, job_id: str) -> None:
        self._job_action("Pausing", lambda: self.client.pause_job(job_id))

    def resume_job(self, job_id: str) -> None:
        self._job_action("Resuming", lambda: self.client.resume_job(job_id))

    def cancel_job(self, job_id: str) -> None:
        self._job_action("Cancelling", lambda: self.client.cancel_job(job_id))

    def show_settings(self):
        """Show the settings in place of the documents. Left for another place without Save or Cancel, they come back as they were
        left; once saved or cancelled, they are made anew with the values of the moment."""
        if self.settings_window is None:
            window = self.settings_window = SettingsWindow(self.config, self.theme_manager,
                                                           self.main_window if isinstance(self.main_window, QWidget) else None, client=self.client)
            window.accepted.connect(self._apply_time_zone)
            window.accepted.connect(self._show_language)
            window.finished.connect(lambda _result: self.know_ocr())      # switched at once, even when cancelled
            window.finished.connect(lambda _result: self.settings_window is window and setattr(self, "settings_window", None))
        self.show_place("settings", self.settings_window)
    
    def ask_for_key(self) -> None:
        """At start (D29): the service on this computer has no model because its key is missing, so Settings > Model opens, after the
        tour if that is running. Once each run; skipping is fine (documents open and read without a model)."""
        if not can_start(self.config.server.url):
            return

        def known(info) -> None:
            if getattr(info, "connected", True):
                return
            chosen = next((p for p in info.providers if p.name == info.provider), None)
            note = (f"Connect a model: the tutor needs your {info.provider} API key"
                    f"{f' ({chosen.key_env})' if chosen and chosen.key_env else ''}. Paste it below and press Save key. "
                    "You can skip this: documents open and can be read without it.")
            tour = getattr(self.main_window, "tour", None)
            if tour is not None:
                tour.finished.connect(lambda: self.offer_key(note))
            else:
                self.offer_key(note)

        self._bg.run(lambda emit, cancel: self.client.get_llm(), on_done=known,
                     on_error=lambda e: self.logger.info("Whether the model is connected is not known: %s", e))

    def offer_key(self, note: str) -> None:
        self.show_settings()
        self.settings_window.show_model(note)

    def _apply_time_zone(self) -> None:
        """The times on screen follow the setting at once."""
        before = clock.zone_name()
        clock.set_zone(self.config.time.zone)
        if clock.zone_name() == before:
            return
        self.main_window.sidebar.chat_panel.show_times()
        for window, refresh in ((self.library_window, self.refresh_library), (self.research_window, self.refresh_research)):
            if window is not None and window.isVisible():
                refresh()

    def show_about(self):
        """Show about window"""
        if not self.about_window:
            self.about_window = AboutWindow(self.main_window)
            self.about_window.setModal(True)
        
        self.about_window.show()
        self.about_window.raise_()
    
    def launch(self):
        """Launch the application"""
        self.main_window.show()
        
        # Apply window state from config
        if self.config.window.maximized:
            self.main_window.showMaximized()
    
    def quit(self):
        """Quit the application"""
        # Stop background work (daemon threads: exit never waits on them)
        self._bg.shutdown()

        # Save configuration
        self.config.save()
        
        # Close all windows
        if self.main_window:
            self.main_window.close()
        
        if self.settings_window:
            self.settings_window.close()
        
        if self.about_window:
            self.about_window.close()

        if self.jobs_window:
            self.jobs_window.close()

        if self.library_window:
            self.library_window.close()

        if self.progress_window:
            self.progress_window.close()

        if self.research_window:
            self.research_window.close()
        
        # Quit application
        self.app.quit()


