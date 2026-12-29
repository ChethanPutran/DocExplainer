from __future__ import annotations
from typing import TYPE_CHECKING
import os
from PySide6.QtWidgets import (
    QApplication, QHBoxLayout, QLabel, QMainWindow, QDockWidget, QStackedWidget, QTabWidget, QMessageBox, QToolButton, QWidget, QVBoxLayout
)
from ..widgets.common.contents_panel import ContentsPanel
from ..widgets.common.find_bar import FindBar
from ..widgets.common.tour import Tour
from PySide6.QtCore import Qt, QTimer

from ..factories import WidgetFactory, ViewerFactory
from ..widgets.voice.piper_engine import engine_factory, voice_for
from ..widgets import BaseDocumentViewer, Sidebar, SentenceSpeaker, VoiceInput, MainToolbar
from ..models.signals import UISignals
from doc_explainer_ui.config import UIConfig
from PySide6.QtGui import QCursor, QDesktopServices, QIcon
from PySide6.QtCore import QUrl
from .mode_dialog import ask_mode
from .tour_steps import tour_steps
from ..utils.epub_book import about, damaged, is_epub, shown_name
from ..utils.scanned_pages import scanned_pages
from ..managers.viewer_lifecycle import ViewerLifecycle
from ..styles.icons import ALERT, icon, swatch
from ..styles.theme import LABELS
from ..widgets.base.base_viewer import ViewerState
from ..widgets.common.places import READ, Places
from ..widgets.common.ribbon import read_on
from ..widgets.common.welcome import WelcomePage
from ..widgets.sidebar.region_card import RegionCard
from ..widgets.viewers.notes_text import question
from ..widgets.viewers.term_hover import ShowTermsKey
from ..widgets.viewers.sleeping_tab import SleepingTab

if TYPE_CHECKING:
    from ..managers import ShortcutManager, ThemeManager


def _is_web(url) -> bool:
    return url.scheme() in ("http", "https")


class _DockTitle(QWidget):
    """A dock's title with a close button that can be seen on every theme."""

    def __init__(self, dock: QDockWidget):
        super().__init__(dock)
        self.close_button = QToolButton()
        self.close_button.setIcon(icon("close"))
        self.close_button.setToolTip(f"Close (open it again with {dock.windowTitle()} in the toolbar)")
        self.close_button.setAccessibleName(f"Close {dock.windowTitle()}")
        self.close_button.clicked.connect(dock.close)
        title = QLabel(dock.windowTitle())
        title.setStyleSheet("font-weight: 600;")
        row = QHBoxLayout(self)
        row.setContentsMargins(12, 4, 6, 4)
        row.addWidget(title)
        row.addStretch()
        row.addWidget(self.close_button)


def scanned_pages_declined(window, path: str, quiet: bool) -> str:
    """While the vision model reads scanned pages, a PDF never processed before that has some is processed only after the reader
    saw how many and said yes (D27, Y3). "" = go on; else why it was not sent."""
    info = getattr(window.window_manager, "ocr_info", None)
    where = getattr(info, "where", None)
    no_local = where == "local" and getattr(info, "local_ready", True) is False      # the program without Python, before the OCR pack (D26 X8)
    if (where != "online" and not no_local) or path in window.window_manager.recents.linked_paths():
        return ""
    scanned, pages = scanned_pages(path)
    if not scanned:
        return ""
    if no_local:
        why = (f"{scanned} of its {pages} pages are scanned, and this computer cannot read them yet: download local OCR, or choose the "
               "vision model, in Settings > Learning (Text of scanned pages). Then open it again.")
        if quiet:
            return why
        answer = QMessageBox.question(window, "Scanned pages",
                                      f"{scanned} of the {pages} pages of {os.path.basename(path)} are scanned (only a picture). This program "
                                      "reads them after a one-time download of local OCR, or with the vision model (Settings > Learning).\n\n"
                                      "Process it now without the text of those pages?")
        return "" if answer == QMessageBox.StandardButton.Yes else why
    why = (f"{scanned} of its {pages} pages are scanned, and scanned pages are read by the vision model only after you agree. Open it "
           "again to be asked, or have them read on this computer (Settings > Learning).")
    if quiet:
        return why
    cost = f", about {info.price_per_page * scanned:.3f} $" if info.price_per_page is not None else ""
    text = (f"{scanned} of the {pages} pages of {os.path.basename(path)} are scanned (only a picture). Each is sent as a picture to "
            f"{info.provider} ({info.vision_model}), which reads its text: {scanned} request{'s' if scanned != 1 else ''}{cost}.\n\n"
            "Process them online? (No: you can still read the document; the AI tutor waits.)")
    answer = QMessageBox.question(window, "Scanned pages", text)
    return "" if answer == QMessageBox.StandardButton.Yes else why


class MainWindow(QMainWindow):
    """Main application window"""
    sidebar: Sidebar
    toolbar: MainToolbar
    tour: Tour | None = None                                # while it is shown

    def __init__(self, window_manager,
                 theme_manager: ThemeManager,
                 shortcut_manager: ShortcutManager,
                 widget_factory: WidgetFactory,
                 signals: UISignals,
                 config: UIConfig):
        super().__init__()
        self.window_manager = window_manager
        self.theme_manager = theme_manager
        self.shortcut_manager = shortcut_manager
        self.widget_factory = widget_factory
        self.signals = signals
        self.config = config

        self.setWindowTitle("Doc Explainer")
        self.resize(1200, 800)

        self._setup_ui()
        self._setup_shortcuts()
        self._connect_signals()

    def _setup_ui(self):
        """Setup main window UI"""
        # Tab widget for documents
        self.tabs = QTabWidget()
        self.tabs.setTabsClosable(True)
        self.tabs.setDocumentMode(True)
        self.lifecycle = ViewerLifecycle(self.tabs, self._build_viewer, lambda: self.config.documents.live_viewers, self.signals, self)
        self.find_bar = FindBar()
        centre = QWidget()
        column = QVBoxLayout(centre)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(0)
        self.toolbar = MainToolbar()
        self.toolbar.toggle_sidebar_action.setChecked(self.config.sidebar.visible)
        column.addWidget(self.toolbar)
        self.welcome = WelcomePage()
        self.front = QStackedWidget()                       # the documents, or how to open one
        self.front.addWidget(self.tabs)
        self.front.addWidget(self.welcome)
        self.front.setCurrentWidget(self.welcome)
        column.addWidget(self.front, 1)
        column.addWidget(self.find_bar)
        self.places = Places(centre)
        self.setCentralWidget(self.places)
        self.setAcceptDrops(True)
        self.tabs.tabCloseRequested.connect(self._close_tab)
        self._panels = None                                 # those that were open, while another place is in front
        self._keep_tabs = True                              # note which tabs are open, for the next start

        # Voice: the microphone and the speaker live in the chat box (like a chat app). The recogniser itself is a
        # hidden widget that owns the microphone; the chat panel's mic button switches it, its words land in the input.
        voice = self.config.voice
        wm = self.window_manager                                         # online speech goes through the service (D27); its client of the moment
        say = (lambda text: wm.client.say(text)) if getattr(wm, "client", None) is not None else None
        heard = (lambda wav, language: wm.client.transcribe(wav, language)) if getattr(wm, "client", None) is not None else None
        self.speaker = SentenceSpeaker(engine_factory=engine_factory(voice, say), rate=voice.output_rate, volume=voice.output_volume) if voice.output_enabled else None
        self.voice_input = VoiceInput(self, signals=self.signals, voice_config=voice, transcribe=heard,
                                      answer_language=lambda: self.config.explanation.language)
        self.voice_input.hide()

        # Sidebar
        self.sidebar = Sidebar(signals=self.signals, speaker=self.speaker)
        self.dock = QDockWidget("AI Tutor", self)
        self.dock.setWidget(self.sidebar)
        self.dock.setFloating(False)
        self.dock.setTitleBarWidget(_DockTitle(self.dock))
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.dock)
        self.dock.setVisible(self.config.sidebar.visible)

        # Pages and table of contents
        self.contents = ContentsPanel()
        self.contents_dock = QDockWidget("Contents", self)
        self.contents_dock.setWidget(self.contents)
        self.contents_dock.setTitleBarWidget(QWidget())        # its buttons say what it is
        self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, self.contents_dock)
        self.resizeDocks([self.contents_dock], [250], Qt.Orientation.Horizontal)

        chat = self.sidebar.chat_panel
        chat.mic_button.setVisible(voice.enabled)
        chat.speaker_button.setChecked(False)          # reading aloud is opt-in for each session of use

        self.addToolBar(Qt.ToolBarArea.LeftToolBarArea, self.toolbar.rail)
        self.addAction(self.toolbar.open_link_action)           # its key works in every place

        # Help is a menu, not one more button: the toolbar has no room left in a narrow window
        self.help_menu = self.menuBar().addMenu("&Help")
        self.tour_action = self.help_menu.addAction("Take the tour")

    def _setup_shortcuts(self):
        """Setup keyboard shortcuts"""
        close = self.shortcut_manager.register_action("close_tab", "Ctrl+W", "Close current tab",
                                                      lambda: self._close_tab(self.tabs.currentIndex()), parent=self)
        self.addAction(close)                               # (an action works only where it was added)
        self.addAction(self.shortcut_manager.register_action("open_document", "Ctrl+O", "Open document",
                                                             lambda: self._open_document(), parent=self))

        for name, keys, text, how in (("zoom_in", "Ctrl++", "Zoom in", "zoom_in"),
                                      ("zoom_in_eq", "Ctrl+=", "Zoom in", "zoom_in"),
                                      ("zoom_out", "Ctrl+-", "Zoom out", "zoom_out"),
                                      ("zoom_reset", "Ctrl+0", "Reset zoom", "zoom_reset")):
            action = self.shortcut_manager.register_action(name, keys, text, lambda _=False, h=how: self._zoom(h), parent=self)
            self.addAction(action)

        for name, keys, text, slot in (("find", "Ctrl+F", "Find", self._open_find),
                                       ("find_next", "F3", "Find next", lambda: self._find_step(True)),
                                       ("find_prev", "Shift+F3", "Find previous", lambda: self._find_step(False)),
                                       ("add_note", "Ctrl+Shift+N", "Write a note here", self._add_note),
                                       ("ask_library", "Ctrl+Shift+K", "Ask my library", lambda: self.window_manager.show_library_chat())):
            action = self.shortcut_manager.register_action(name, keys, text, lambda _=False, f=slot: f(), parent=self)
            self.addAction(action)

    def show_place(self, name: str, window) -> None:
        self.places.show_place(name, window)
        self.activateWindow()

    def _on_place(self, name: str) -> None:
        """The panels belong to the document: they leave with it, and come back as they were."""
        reading = name == READ
        if not reading and self._panels is None:
            self._panels = [dock for dock in (self.dock, self.contents_dock) if not dock.isHidden()]
        for dock in self._panels or ():
            dock.setVisible(reading)
        if reading:
            self._panels = None
        self.toolbar.rail.show_place(name)

    def _zoom(self, how: str):
        viewer = self.tabs.currentWidget()
        if viewer is not None and hasattr(viewer, how):
            getattr(viewer, how)()

    # ------------------------------------------------------------------ find, drag and drop
    def _open_find(self):
        if isinstance(self.tabs.currentWidget(), BaseDocumentViewer):
            self.find_bar.open_bar()

    def _add_note(self):
        viewer = self.tabs.currentWidget()
        if getattr(viewer, "can_note", False) and not viewer.add_note():
            self.statusBar().showMessage("Select the words the note is about, or point at a place on the page, then press Ctrl+Shift+N.", 6000)

    def _find(self, text: str, forward: bool, case: bool):
        viewer = self.tabs.currentWidget()
        if isinstance(viewer, BaseDocumentViewer):
            self.find_bar.set_result(viewer.find(text, forward, case))

    def _find_step(self, forward: bool):
        if self.find_bar.edit.text():
            self._find(self.find_bar.edit.text(), forward, self.find_bar.case.isChecked())

    def _close_find(self):
        viewer = self.tabs.currentWidget()
        if isinstance(viewer, BaseDocumentViewer):
            viewer.clear_find()
            viewer.setFocus()

    SUPPORTED = (".pdf", ".txt", ".md", ".markdown", ".html", ".htm", ".docx", ".pptx", ".epub")

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls() and any(_is_web(u) or u.toLocalFile().lower().endswith(self.SUPPORTED)
                                              for u in event.mimeData().urls()):
            event.acceptProposedAction()

    def dropEvent(self, event):
        for url in event.mimeData().urls():
            path = url.toLocalFile()
            if _is_web(url):                       # a link dragged from a browser
                self.open_link(url.toString())
            elif path.lower().endswith(self.SUPPORTED):
                self.open_document(path)
        event.acceptProposedAction()

    def _connect_signals(self):
        """Connect signals"""
        # Places
        self.places.changed.connect(self._on_place)
        self.toolbar.rail.read_action.triggered.connect(lambda: self.places.read())

        # Toolbar signals
        self.toolbar.open_action.triggered.connect(self._open_document)
        self.toolbar.open_link_action.triggered.connect(lambda: self._open_link())
        self.welcome.open_requested.connect(lambda: self._open_document())
        self.welcome.link_requested.connect(lambda: self._open_link())
        self.welcome.document_requested.connect(lambda path: self.open_document(path))
        QTimer.singleShot(0, self, self._show_front)
        self.toolbar.snip_action.triggered.connect(lambda: self._start_snip())
        self.signals.image_snipped.connect(self._on_snip)
        self.signals.question_prepared.connect(self._on_question_prepared)
        self.contents.notes.asked.connect(lambda item: self._on_question_prepared(str(self._current_doc_id()), question(item)))
        self.toolbar.index_action.triggered.connect(lambda: self._index_pages())
        self._reading_timer = QTimer(self)
        self._reading_timer.timeout.connect(self._note_reading)
        self._reading_timer.start(3000)
        ShowTermsKey(self, self.tabs.currentWidget)
        self.toolbar.toggle_sidebar_action.toggled.connect(self.dock.setVisible)
        # closed with its own button, or opened to show an answer: the toolbar button follows. (isHidden: a minimised
        # window also reports its docks as not visible.)
        self.dock.visibilityChanged.connect(self._on_tutor_visibility)
        for asked in (self.signals.explain_requested, self.signals.summarize_requested, self.signals.ask_requested):
            asked.connect(lambda *_: self.dock.show())
        self.toolbar.contents_action.toggled.connect(self.contents_dock.setVisible)
        self.toolbar.zoom_in_action.triggered.connect(lambda: self._zoom("zoom_in"))
        self.toolbar.zoom_out_action.triggered.connect(lambda: self._zoom("zoom_out"))
        self.toolbar.search_action.triggered.connect(lambda: self.window_manager.show_search())
        self.toolbar.news_action.triggered.connect(lambda: self.window_manager.show_news())
        self.toolbar.review_action.triggered.connect(lambda: self.window_manager.show_review())
        self.toolbar.progress_action.triggered.connect(lambda: self._with_doc(self.window_manager.show_progress))
        self.toolbar.export_action.triggered.connect(lambda: self._with_doc(self.window_manager.export_chat))
        self.find_bar.find_requested.connect(self._find)
        self.find_bar.closed.connect(self._close_find)
        self.toolbar.recent_menu.aboutToShow.connect(self._fill_recent_menu)
        self.toolbar.library_action.triggered.connect(lambda: self.window_manager.show_library())
        self.toolbar.research_action.triggered.connect(lambda: self.window_manager.show_research())
        self.toolbar.theme_action.triggered.connect(self._toggle_theme)
        self.toolbar.theme_menu.aboutToShow.connect(self._fill_theme_menu)
        self.toolbar.mode_action.triggered.connect(lambda: self._change_mode())
        self.toolbar.settings_action.triggered.connect(lambda: self.window_manager.show_settings())
        self.tour_action.triggered.connect(lambda: self.start_tour())
        self.toolbar.quiz_action.triggered.connect(self._show_quiz)
        self.toolbar.jobs_action.triggered.connect(lambda: self.window_manager.show_jobs())
        self.sidebar.details_requested.connect(lambda: self.window_manager.show_jobs())

        # Chat
        chat = self.sidebar.chat_panel
        wm = self.window_manager
        chat.send_requested.connect(self._ask_from_input)
        chat.level_chosen.connect(lambda level: self._current_doc_id() and wm.save_level(self._current_doc_id(), level))
        chat.background_changed.connect(lambda text: wm.save_background(text))
        chat.language_chosen.connect(lambda setting: wm.save_language(setting))
        chat.set_language(self.config.explanation.language)
        chat.voice_for = lambda language: voice_for(self.config.voice, language)
        chat.stop_requested.connect(lambda: wm.stop_chat())
        chat.citation_clicked.connect(self._show_citation)
        chat.new_session_requested.connect(lambda: self._with_doc(wm.new_session))
        chat.session_selected.connect(lambda sid: self._with_doc(wm.select_session, sid))
        chat.rename_session_requested.connect(lambda sid, title: self._with_doc(wm.rename_session, sid, title))
        chat.delete_session_requested.connect(lambda sid: self._with_doc(wm.delete_session, sid))
        chat.note_add_requested.connect(lambda text: self._with_doc(wm.add_note, text))
        chat.note_edit_requested.connect(lambda nid, text: self._with_doc(wm.edit_note, nid, text))
        chat.note_delete_requested.connect(lambda nid: self._with_doc(wm.delete_note, nid))
        chat.summarize_requested.connect(lambda: self._with_doc(wm.summarize_session))
        self._voice_panel = chat                                    # where the spoken words go
        chat.mic_toggled.connect(self._toggle_microphone)
        self.voice_input.recording_changed.connect(lambda on: self._voice_panel.set_listening(on))
        self.voice_input.status_changed.connect(self._on_voice_status)
        learn, recs = self.sidebar.learn_panel, self.sidebar.recommendations_panel
        learn.diagnostic_requested.connect(lambda level, topics: self._with_doc(self.window_manager.start_diagnostic, level, topics))
        learn.practice_requested.connect(self._practice)
        learn.finished_section.connect(self._finished_section)
        learn.answer_submitted.connect(lambda qid, choice: self._with_doc(self.window_manager.answer_quiz, qid, choice))
        learn.quiz_finished.connect(lambda kind: self._with_doc(self.window_manager.quiz_finished, kind))
        learn.refresh_requested.connect(lambda: self._with_doc(self.window_manager.refresh_learning))
        recs.refresh_requested.connect(lambda: self._with_doc(self.window_manager.refresh_learning))
        recs.section_requested.connect(lambda sid: self._with_doc(self.window_manager.go_to_section, sid))
        recs.concept_requested.connect(lambda name: self._ask_from_input(f"Explain {name}"))
        self.sidebar.feedback_given.connect(lambda verdict, ids: self._with_doc(self.window_manager.send_feedback, verdict, ids))
        lab = self.sidebar.lab_panel
        lab.refresh_requested.connect(lambda: self._with_doc(wm.refresh_lab, True))
        lab.read_requested.connect(lambda: self._with_doc(wm.read_paper))
        lab.spec_saved.connect(lambda spec: self._with_doc(wm.save_spec, spec))
        lab.build_requested.connect(lambda role, idea, based_on: self._with_doc(wm.build_lab_model, role, idea, based_on))
        lab.remove_requested.connect(lambda model_id: self._with_doc(wm.remove_lab_model, model_id))
        lab.experiment_requested.connect(lambda body: self._with_doc(wm.start_lab_experiment, body))
        lab.experiment_opened.connect(lambda exp_id: self._with_doc(wm.open_lab_experiment, exp_id))
        lab.studio_requested.connect(lambda url: QDesktopServices.openUrl(QUrl(url)))
        lab.source_requested.connect(self._show_citation)
        lab.project_chosen.connect(lambda project: self._with_doc(wm.choose_lab_project, project))
        self.sidebar.tab_widget.currentChanged.connect(lambda _i: self.sidebar.tab_widget.currentWidget() is lab
                                                       and self._current_doc_id() and wm.refresh_lab(self._current_doc_id()))
        self.sidebar.again_requested.connect(self._ask_again)
        self.sidebar.check_requested.connect(self._check_knowledge)
        self.tabs.currentChanged.connect(self._on_tab_changed)
        self._review_timer = QTimer(self)                           # what is due changes at midnight, and the service may start later
        self._review_timer.timeout.connect(lambda: self.window_manager.count_review())
        self._review_timer.start(5 * 60 * 1000)
        QTimer.singleShot(4000, self._review_timer, lambda: self.window_manager.count_review())
        self._news_timer = QTimer(self)
        self._news_timer.timeout.connect(lambda: self.window_manager.check_news())
        self._news_timer.start(3 * 60 * 60 * 1000)
        QTimer.singleShot(8000, self._news_timer, lambda: self.window_manager.check_news())
        self._tabs_timer = QTimer(self)
        self._tabs_timer.timeout.connect(self.remember_tabs)
        self._tabs_timer.timeout.connect(self._move_ribbon)
        self._stayed = ("", 0)                                      # the page in front at the last look
        self._tabs_timer.start(5000)

        # Spoken words go into the chat box
        self.voice_input.voice_text.connect(lambda text: self._voice_panel.add_transcription(text))

        # Document signals
        self.signals.text_selected.connect(self._on_text_selected)

    def _current_doc_id(self) -> str:
        current = self.tabs.currentWidget()
        return getattr(current, "doc_id", "") if isinstance(current, BaseDocumentViewer) else ""

    def _note_reading(self):
        viewer = self.tabs.currentWidget()
        reading = getattr(self.window_manager, "reading", None)
        if reading and isinstance(viewer, BaseDocumentViewer) and viewer.doc_id:
            reading(viewer.doc_id, viewer.get_current_page())
        keep_terms = getattr(self.window_manager, "keep_terms", None)
        if keep_terms and isinstance(viewer, BaseDocumentViewer) and viewer.doc_id:
            keep_terms(viewer.doc_id)
        track = getattr(self.window_manager, "track_reading", None)
        if track:
            in_front = QApplication.applicationState() == Qt.ApplicationState.ApplicationActive
            doc_id = self._current_doc_id() if in_front else ""
            track(doc_id, (viewer.get_current_page(), viewer.get_current_position(), QCursor.pos().toTuple(),
                           len(self.sidebar.chat_panel.input.toPlainText())) if doc_id else None)

    def _index_pages(self):
        """Toolbar "Process pages": the reader says how far from the start to process."""
        from PySide6.QtWidgets import QInputDialog

        doc_id = self._current_doc_id()
        done, total = self.window_manager.pages_of(doc_id) if doc_id else (0, 0)
        if not doc_id or not 0 < done < total:
            self.statusBar().showMessage("The whole document is already processed." if done else
                                         "Open a document and wait until it is ready first.", 5000)
            return
        page, ok = QInputDialog.getInt(self, "Process pages", f"Pages 1-{done} of {total} are processed.\nProcess up to page:",
                                       min(total, done + self.config.indexing.pages_step), done + 1, total)
        if ok:
            self.window_manager.index_up_to(doc_id, page)

    def _with_doc(self, action, *args):
        """Run ``action(doc_id, *args)`` for the document in the active tab (nothing if it is not ready yet)."""
        doc_id = self._current_doc_id()
        if doc_id:
            action(doc_id, *args)
        else:
            self.statusBar().showMessage("Open a document and wait until it is ready first.", 5000)

    def _show_quiz(self):
        """Toolbar \"Quiz me\": open the Learn tab (only once the server has the document)."""
        if not self._current_doc_id():
            self.statusBar().showMessage("Quizzes are available once the document has been processed. See the sidebar for progress.", 6000)
            return
        self.dock.show()
        self.sidebar.show_learn_tab()

    def _practice(self):
        self._with_doc(self.window_manager.practice_quiz)

    def _finished_section(self):
        """"I finished this section": the section at the reader's current position in the document."""
        current = self.tabs.currentWidget()
        if not (isinstance(current, BaseDocumentViewer) and current.doc_id):
            self.statusBar().showMessage("Open a document and wait until it is ready first.", 5000)
            return
        self.window_manager.finish_section(current.doc_id, current.get_current_page(), current.get_current_position())

    def _ask_from_input(self, text: str):
        """A question typed (or spoken, or picked as a follow-up): asked at the reader's current position."""
        current = self.tabs.currentWidget()
        if not (isinstance(current, BaseDocumentViewer) and current.doc_id):
            self.statusBar().showMessage("Open a document and wait until it is ready first.", 5000)
            return
        selected = current.get_selected_text().strip()
        if selected and "About this passage:" not in text:
            text = f"{text}\n\nAbout this passage: \u201c{selected[:current.MAX_CONTEXT_CHARS]}\u201d"
        self.window_manager.on_ask(current.doc_id, text, current.get_current_page(), current.get_current_position())

    def _ask_again(self, text: str):
        viewer = self.tabs.currentWidget()
        self.sidebar.tab_widget.setCurrentWidget(self.sidebar.chat_panel)
        self._with_doc(self.window_manager.ask_again, text, *((viewer.get_current_page(), viewer.get_current_position())
                                                              if isinstance(viewer, BaseDocumentViewer) else (1, 0)))

    def _check_knowledge(self):
        """After feedback: a click says little about what the reader knows, a few questions say more."""
        self.sidebar.show_learn_tab()
        self._practice()

    def share_voice(self, panel) -> None:
        """A second conversation with the same microphone."""
        panel.mic_button.setVisible(self.config.voice.enabled)
        panel.speaker_button.setChecked(False)
        panel.mic_toggled.connect(lambda on: self._toggle_microphone(on, panel))

    def _toggle_microphone(self, on: bool, panel=None):
        panel = panel or self.sidebar.chat_panel
        if on and panel is self.sidebar.chat_panel and not self._current_doc_id():
            panel.set_listening(False)
            self.statusBar().showMessage("Open a document and wait until it is ready first.", 5000)
            return
        if on and panel is not self._voice_panel:               # what was said for the other one stays there
            self.voice_input.stop_listening()
            self._voice_panel.set_listening(False)
            self._voice_panel = panel
        elif not on and panel is not self._voice_panel:
            return
        (self.voice_input.start_listening if on else self.voice_input.stop_listening)()

    def _on_voice_status(self, text: str):
        if not self._voice_panel._busy:                  # a reply's own status ("Writing the reply") takes precedence
            self._voice_panel.set_status(text if self.voice_input.is_recording else "")

    def _show_front(self) -> None:
        """The start page while no document is open."""
        self.front.setCurrentWidget(self.tabs if self.tabs.count() else self.welcome)
        read = getattr(self.window_manager, "last_read", None)
        if read and not self.tabs.count():
            self.welcome.set_documents([(path, shown_name(path), *place) for path, place in read()])

    def _on_tab_changed(self, index: int):
        self._show_front()
        self.lifecycle.activate(index)
        self._resume(self.tabs.currentWidget())
        self.remember_tabs()
        self._show_ribbon()
        if self.voice_input.is_recording and self._voice_panel is self.sidebar.chat_panel:       # never let a question meant for one document reach another
            self.voice_input.stop_listening()
        self._show_contents()
        self.sidebar.clear()
        self._refresh_ai()
        doc_id = self._current_doc_id()
        if doc_id:
            self.window_manager.show_document(doc_id)

    def _show_contents(self):
        """The pages and contents of the document in front. A PDF without contents gets the headings the server found."""
        viewer = self.tabs.currentWidget()
        viewer = viewer if isinstance(viewer, BaseDocumentViewer) else None
        if viewer is not self.contents.viewer:
            self.contents.set_viewer(viewer)
        load = getattr(self.window_manager, "load_sections", None)
        if load and hasattr(viewer, "set_sections") and viewer.doc_id and not viewer.outline():
            tab = viewer.tab                                # (the viewer can be put away before the answer comes)

            def show(sections, d=viewer.doc_id):
                if tab is not None and hasattr(tab.widget, "set_sections") and tab.widget.doc_id == d:
                    tab.widget.set_sections(sections)
            load(viewer.doc_id, show)

    def _start_snip(self):
        viewer = self.tabs.currentWidget()
        if not isinstance(viewer, BaseDocumentViewer) or not viewer.doc_id:
            self.statusBar().showMessage("Open a document and wait until it is ready, then snip.", 5000)
            return
        viewer.start_snip()

    def _on_snip(self, doc_id: str, png: bytes, page: int):
        if str(doc_id) != str(self._current_doc_id()):
            return
        self.dock.show()
        chat = self.sidebar.chat_panel
        self.sidebar.tab_widget.setCurrentWidget(chat)
        chat.attach_image(png, page)
        self.statusBar().showMessage("Type your question about the picture, then press Enter.", 6000)

    def _explain_region(self, viewer, region: dict):
        """"Explain this equation": a card in the conversation, with what the service keeps or the model writes."""
        if not viewer.doc_id or str(viewer.doc_id) != str(self._current_doc_id()):
            return
        self.dock.show()
        chat = self.sidebar.chat_panel
        self.sidebar.tab_widget.setCurrentWidget(chat)
        doc_id, card = str(viewer.doc_id), RegionCard(region, viewer.region_picture(region))
        card.place_clicked.connect(self._show_citation)
        card.again_requested.connect(lambda: self.window_manager.explain_region(doc_id, card, again=True))
        card.ask_requested.connect(lambda: self._on_snip(doc_id, card.picture(), region["page"]))
        card.draw_requested.connect(self._start_snip)
        chat.add_card(card)
        self.window_manager.explain_region(doc_id, card)

    def _on_question_prepared(self, doc_id: str, words: str):
        """"Ask about this note": its words go into the question box, where they can be changed. Nothing is sent."""
        if doc_id != str(self._current_doc_id()):
            return
        self.dock.show()
        chat = self.sidebar.chat_panel
        self.sidebar.tab_widget.setCurrentWidget(chat)
        chat.prepare(words)

    def _refresh_ai(self):
        """Offer the AI features (sidebar tabs, voice questions) only for a document the server has processed.

        Until then the document is fully readable, and the sidebar says what is happening instead.
        """
        viewer = self.tabs.currentWidget()
        if not isinstance(viewer, BaseDocumentViewer):
            self.sidebar.set_unavailable("Open a document to use the AI tutor.")
            ready = False
        elif viewer.doc_id:
            self.sidebar.set_available()
            ready = True
        else:
            note = getattr(viewer, "ai_note", "") or "Document is being processed..."
            later = "" if note == damaged(viewer.current_path) else (
                "\n\nYou can read the document now. Explanations, questions and quizzes appear here when it is ready.")
            self.sidebar.set_unavailable(note + later)
            ready = False
        self.sidebar.chat_panel.set_enabled_for_document(ready)

    def show_section(self, doc_id: str, page: int, title: str = ""):
        """Bring the tab of ``doc_id`` to the front and scroll it to ``page``."""
        for i in range(self.tabs.count()):
            viewer = self.tabs.widget(i)
            if getattr(viewer, "doc_id", None) == doc_id:
                self.tabs.setCurrentIndex(i)
                viewer = self.tabs.widget(i)                    # (it may have been asleep)
                moved = viewer.go_to_section(page, title) if hasattr(viewer, "go_to_section") else False
                where = f"page {page}" + (f": {title}" if title else "")
                self.statusBar().showMessage(("Jumped to " if moved else "This section is on ") + where, 5000)
                return

    def _show_citation(self, citation: dict):
        """The reader clicked the source of a statement in the chat: show it in the document the chat is about."""
        viewer = self.tabs.currentWidget()
        if not isinstance(viewer, BaseDocumentViewer):
            return
        page, section = citation.get("page"), citation.get("section", "")
        where = ", ".join(x for x in (f"page {page}" if page else "", section) if x) or "this document"

        def found(there: bool):
            if there:
                self.statusBar().showMessage(f"Source: {where}", 5000)
                return
            viewer.go_to_section(page or 1, section.split(" > ")[-1])
            self.statusBar().showMessage(f"The passage could not be marked. It is in: {where}", 8000)

        viewer.show_passage(page or 1, citation.get("passage", ""), citation.get("sentence", ""), found)

    def show_source(self, doc_id: str, path: str, citation: dict) -> None:
        """Show a passage of any document, which was just opened if it had no tab."""
        def go():
            viewer = self.tabs.currentWidget()
            if isinstance(viewer, BaseDocumentViewer) and (viewer.doc_id == doc_id or viewer.current_path == path):
                self._show_citation(citation)
        if self.focus_document(doc_id):
            go()
        else:
            self.open_document(path)
            QTimer.singleShot(200, self, go)                        # only a document on screen has a layout

    def show_highlight(self, path: str, item: dict) -> None:
        """Go to a highlight or note on the page of any document on this computer."""
        def go():
            viewer = self.tabs.currentWidget()
            if isinstance(viewer, BaseDocumentViewer) and os.path.abspath(viewer.current_path or os.sep) == os.path.abspath(path):
                viewer.go_to_highlight(item)
        self.open_document(path)
        QTimer.singleShot(200, self, go)                            # only a document on screen has a layout

    def show_chat(self) -> None:
        self.dock.show()
        self.sidebar.tab_widget.setCurrentWidget(self.sidebar.chat_panel)

    def _fill_recent_menu(self):
        menu = self.toolbar.recent_menu
        menu.clear()
        paths = self.window_manager.get_recent_documents()
        for path in paths:
            action = menu.addAction(shown_name(path))
            action.setToolTip(path)
            action.setStatusTip(path)
            action.triggered.connect(lambda _=False, p=path: self.open_document(p))
        if not paths:
            menu.addAction("No recent files").setEnabled(False)
        else:
            menu.addSeparator()
            menu.addAction("Clear recent files").triggered.connect(lambda: self.window_manager.clear_recent_documents())

    def viewer_for(self, doc_id: str):
        for i in range(self.tabs.count()):
            if getattr(self.tabs.widget(i), "doc_id", None) == doc_id:
                return self.tabs.widget(i)
        return None

    def focus_document(self, doc_id: str) -> bool:
        """Bring the tab of ``doc_id`` to the front. False if it is not open."""
        for i in range(self.tabs.count()):
            if getattr(self.tabs.widget(i), "doc_id", None) == doc_id:
                self.places.read()
                self.tabs.setCurrentIndex(i)
                return True
        return False

    def close_document(self, doc_id: str) -> None:
        """Close the tab of ``doc_id`` if it is open (the document was deleted)."""
        for i in range(self.tabs.count()):
            if getattr(self.tabs.widget(i), "doc_id", None) == doc_id:
                self._close_tab(i)
                return

    def _open_document(self):
        """Open document dialog"""
        from PySide6.QtWidgets import QFileDialog

        path, _ = QFileDialog.getOpenFileName(
            self, "Open Document", "",
            "All Files (*.*);;PDF Files (*.pdf);;Books (*.epub);;Word (*.docx);;PowerPoint (*.pptx);;Text Files (*.txt *.md);;HTML Files (*.html *.htm)"
        )

        if not path:
            return
        self.open_document(path)

    def _open_link(self):
        """Ask for a link (filled in from the clipboard when it holds one)."""
        from PySide6.QtWidgets import QApplication, QInputDialog, QLineEdit

        copied = QApplication.clipboard().text().strip()
        if not copied.startswith(("http://", "https://")) or len(copied.split()) > 1:
            copied = ""
        link, ok = QInputDialog.getText(self, "Open link", "Web link or arXiv id (for example 1706.03762):",
                                        QLineEdit.EchoMode.Normal, copied)
        if ok and link.strip():
            self.open_link(link.strip())

    def open_link(self, link: str):
        """Download a linked document in the background, then open it like a local file."""
        def done(path: str):
            self.statusBar().clearMessage()
            self.open_document(path)

        def failed(error: BaseException):
            self.statusBar().clearMessage()
            QMessageBox.warning(self, "Could not open the link", str(error))

        self.statusBar().showMessage("Downloading...")
        self.window_manager.download_document_async(link, on_done=done, on_error=failed,
                                                    on_progress=self.statusBar().showMessage)

    def _index_mode(self, path: str) -> str:
        """How this file is to be processed: the setting, else what was chosen for the file, else ask now."""
        indexing = self.config.indexing
        if indexing.mode != "ask" or not path.lower().endswith((".pdf", ".pptx")):
            return indexing.mode if indexing.mode != "ask" else "all"
        wm = self.window_manager
        saved = getattr(wm, "saved_mode", lambda _p: None)(path)
        if saved:
            return saved
        answer = ask_mode(shown_name(path), path.lower().endswith(".pdf"), indexing.pages_step, self, about(path) is not None)
        if answer is None:
            return "as_read"                             # closed the question: a modest default, asked again next time
        mode, for_all = answer
        if for_all:
            indexing.mode = mode
            try:
                self.config.save()
            except OSError as e:
                self.statusBar().showMessage(f"Could not save the choice: {e}", 8000)
        else:
            getattr(wm, "save_mode", lambda *_: None)(path, mode)
        return mode

    def _change_mode(self):
        """Toolbar "Reading mode": choose again for the document in front, and reopen it that way."""
        viewer = self.tabs.currentWidget()
        path = getattr(viewer, "current_path", "")
        if not path.lower().endswith((".pdf", ".pptx")):
            self.statusBar().showMessage("Reading modes apply to PDFs and slide decks. Open one first.", 5000)
            return
        answer = ask_mode(shown_name(path), path.lower().endswith(".pdf"), self.config.indexing.pages_step, self, about(path) is not None)
        if answer is None:
            return
        mode, for_all = answer
        self.config.indexing.mode = mode if for_all else "ask"
        self.config.save()
        self.window_manager.save_mode(path, None if for_all else mode)
        self._close_tab(self.tabs.indexOf(viewer))
        self.open_document(path)

    def _wants_graph(self, path: str) -> bool:
        """The knowledge-graph choice for this file: the setting, or (when it says "ask") the user, once per new file."""
        mode = self.config.knowledge.build_graph
        if mode == "never" or damaged(path):
            return False
        if mode == "ask":
            known = getattr(self.window_manager, "is_known_file", lambda p: False)
            if known(path):
                return False                 # already on the server: opening it again changes nothing
            answer = QMessageBox.question(
                self, "Knowledge graph",
                f"Build the knowledge graph for \u201c{shown_name(path)}\u201d?\n\n"
                "Yes: explanations adapt to what you know, and quizzes and knowledge tracking work. Takes a few minutes.\n"
                "No: read the document and ask questions only. You can build it later from the Library.",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.Yes)
            return answer == QMessageBox.StandardButton.Yes
        return True

    # ------------------------------------------------------------------ the tabs of last time
    def reopen(self, tabs: list, front: str) -> None:
        """Open the documents that were open when the app was left, each at the place where the reader was."""
        self._keep_tabs = False                             # half of the tabs are not "the tabs that were open"
        blocked = self.tabs.blockSignals(True)              # only the tab in front is built, the others when they are looked at
        try:
            for path, place in tabs:
                self.open_document(path, place=place, quiet=True)
            for i in range(self.tabs.count()):
                if os.path.abspath(getattr(self.tabs.widget(i), "current_path", "")) == front:
                    self.tabs.setCurrentIndex(i)
        finally:
            self.tabs.blockSignals(blocked)
            self._keep_tabs = True
        if self.tabs.count():
            self._on_tab_changed(self.tabs.currentIndex())
        while isinstance(self.tabs.currentWidget(), SleepingTab):       # a file that cannot be read any more: on to the next one
            self.statusBar().showMessage(f"Could not reopen {self.tabs.currentWidget().current_path}", 10000)
            self._close_tab(self.tabs.currentIndex())

    def remember_tabs(self) -> None:
        """Note which documents are open, and where the reader is in each. Also while working: a crash loses nothing."""
        remember = getattr(self.window_manager, "remember_tabs", None)
        if not self._keep_tabs or remember is None:
            return
        viewers = [v for v in (self.tabs.widget(i) for i in range(self.tabs.count())) if getattr(v, "current_path", "")]
        front = getattr(self.tabs.currentWidget(), "current_path", "")
        remember([(v.current_path, v.resume_at or v.place()) for v in viewers], front)

    def _show_ribbon(self) -> int:
        """Of the document in front; its page, 0 for documents without pages."""
        viewer, read_to = self.tabs.currentWidget(), getattr(self.window_manager, "read_to", None)
        if read_to is None or not hasattr(viewer, "show_ribbon") or not viewer.current_path:
            return 0
        viewer.show_ribbon(read_to(viewer.current_path) or 0)
        return viewer.get_current_page()

    def _move_ribbon(self) -> None:
        """Forward, when the reader is still on the page of the last look."""
        page, viewer = self._show_ribbon(), self.tabs.currentWidget()
        here = (viewer.current_path, page) if page else ("", 0)
        stayed, self._stayed = here == self._stayed, here
        if page and stayed and QApplication.applicationState() == Qt.ApplicationState.ApplicationActive:
            mark = viewer.rail.mark
            if (new := read_on(mark, page)) != mark:
                self._put_ribbon(viewer, new)

    def _put_ribbon(self, viewer, page: int) -> None:
        self.window_manager.set_read_to(viewer.current_path, page, viewer.page_count())
        viewer.show_ribbon(page)

    def _resume(self, viewer) -> None:
        """Go to where the reader was. Only a document on screen has a layout, and a locked page has to be opened first."""
        def go():
            try:
                if viewer.resume_at and self.tabs.currentWidget() is viewer and viewer.go_to_place(viewer.resume_at):
                    viewer.resume_at = None
            except RuntimeError:                            # its tab was closed meanwhile
                pass
        if getattr(viewer, "resume_at", None):
            QTimer.singleShot(50, go)

    def open_document(self, path: str, place: tuple = (), quiet: bool = False):
        """Show the document now; register it with the service in the background.

        The file is readable straight away. Asking questions needs the service to have processed it
        (minutes for a long document), so the tab shows a progress marker until then.
        ``place``: where to go in it. ``quiet``: the reader did not just ask for it (it was open last time), so problems are shown
        without a dialog, and the document itself is loaded when its tab is looked at.
        """
        if not quiet:
            self.places.read()
        if is_epub(path):
            self._open_book(path)
            return
        if self._go_to_open(path, quiet):
            return
        try:
            if quiet:
                if not os.path.isfile(path):
                    raise FileNotFoundError("the file is not there any more")
                viewer = self.lifecycle.sleeping(ViewerState(path, tuple(place)))
            else:
                viewer = self._new_viewer(path)
                if not viewer.load(path):
                    QMessageBox.warning(self, "Error", f"Failed to load document: {path}")
                    return
            name = shown_name(path)
            note = getattr(self.window_manager, "note_opened", None)
            if note:
                note(path)
            viewer.tab_state = "wait"
            viewer.resume_at = tuple(place) or None
            self.lifecycle.add(viewer)
            index = self.tabs.addTab(viewer, icon("wait"), name)
            if not quiet:
                self.tabs.setCurrentIndex(index)
        except Exception as e:
            if quiet:
                self.statusBar().showMessage(f"Could not reopen {path}: {e}", 10000)
            else:
                QMessageBox.critical(self, "Error", f"Failed to open document: {e}")
            return

        self._process(viewer, path, name, self._wants_graph(path), quiet)

    def _open_book(self, path: str) -> None:
        """An EPUB is read as a PDF copy with fixed pages, made the first time in the background."""
        def done(book):
            self.statusBar().clearMessage()
            if book.lost:
                answer = QMessageBox.question(
                    self, "Text of this book is damaged", f"{damaged(book.path)}\n\nOpen it for reading only?",
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.Yes)
                if answer != QMessageBox.StandardButton.Yes:
                    return
            elif book.new and book.formulas:
                QMessageBox.information(
                    self, "Formulas in this book", f"This book has {book.formulas} formulas in a form (MathML) whose structure is lost in the pages of the app: "
                    "a fraction can appear as two letters in a row, and brackets and signs can be missing. The AI tutor sees them in the same way. "
                    "If there is a PDF of this book, that is the better file to open.")
            self.open_document(book.path)
            if book.new:
                self.statusBar().showMessage(f"{book.pages} pages in this copy. They are not the pages of the printed book.", 15000)

        def failed(error: BaseException):
            self.statusBar().clearMessage()
            QMessageBox.warning(self, "Could not open the book", str(error))

        self.statusBar().showMessage("Preparing the book...")
        self.window_manager.prepare_book_async(path, on_done=done, on_error=failed)

    def _new_viewer(self, path: str):
        """A viewer for ``path``, connected but without the document."""
        viewer = ViewerFactory.create_viewer(path, signals=self.signals)
        if hasattr(viewer, "page_memory_mb"):
            viewer.page_memory_mb = self.config.documents.page_memory_mb
        if hasattr(viewer, "passage_requested"):
            viewer.passage_requested.connect(lambda where: self._show_citation(where))
            viewer.hint.connect(lambda text: self.statusBar().showMessage(text, 8000))
        if hasattr(viewer, "regions_wanted"):
            viewer.regions_wanted.connect(lambda n, v=viewer: self.window_manager.load_regions(v.doc_id, n, v))
            viewer.region_requested.connect(lambda region, v=viewer: self._explain_region(v, region))
        if hasattr(viewer, "show_ribbon"):
            viewer.read_to_here.connect(lambda n, v=viewer: self._put_ribbon(v, n))
        if hasattr(viewer, "page_finished"):
            viewer.page_finished.connect(lambda n, v=viewer: self.window_manager.finish_page(v.doc_id, n))
        if hasattr(viewer, "left_page"):                     # a web page: its links open in the same tab
            viewer.left_page.connect(lambda v=viewer: self._left_page(v))
            viewer.navigated.connect(lambda url, v=viewer: self._follow_page(v, url))
            viewer.link_requested.connect(self.open_link)
        return viewer

    def _build_viewer(self, state: ViewerState):
        """For a tab that was asleep."""
        if not os.path.isfile(state.path):
            raise FileNotFoundError(f"{state.path} is not there any more.")
        viewer = self._new_viewer(state.path)
        try:
            if not viewer.restore(state):
                raise ValueError("the file could not be read.")
        except Exception:
            viewer.clear()
            viewer.deleteLater()
            raise
        return viewer

    def _go_to_open(self, path: str, quiet: bool) -> bool:
        """A document is open once: opening it again, from a link, a file or a list, goes to its tab."""
        for i in range(self.tabs.count()):
            viewer = self.tabs.widget(i)
            if (os.path.abspath(getattr(viewer, "current_path", "") or os.sep) == os.path.abspath(path)
                    and getattr(viewer, "run", None) is not None):       # (None: a web page whose reader has just left it)
                if not quiet:
                    self.tabs.setCurrentIndex(i)
                    self.statusBar().showMessage(f"“{os.path.basename(path)}” is already open: this is its tab.", 8000)
                    if viewer.doc_id:                                    # who asked may wait for the document (a paper of the research list)
                        self.signals.document_opened.emit(viewer.doc_id, path)
                    elif viewer.tab_state in ("warning", "cancelled"):   # opening it again is how to retry
                        self._retry(self.tabs.widget(i), path)
                return True
        return False

    def _retry(self, viewer, path: str) -> None:
        viewer.tab_state, viewer.ai_note = "wait", ""
        self.tabs.setTabIcon(self.tabs.indexOf(viewer), icon("wait"))
        self._refresh_ai()
        self._process(viewer, path, shown_name(path), self._wants_graph(path), False)

    def _left_page(self, viewer) -> None:
        """A link was followed: until the new page is processed, nothing on the right belongs to it."""
        viewer.run = None                                    # what is still being processed was for the page before
        viewer.set_doc_id("")
        viewer.ai_note = "Reading the new page..."
        index = self.tabs.indexOf(viewer)
        if index >= 0:
            self.tabs.setTabText(index, viewer.page_title())
            self.tabs.setTabIcon(index, icon("wait"))
        if self.tabs.currentWidget() is viewer:
            self._on_tab_changed(index)

    def _follow_page(self, viewer, url: str) -> None:
        """The reader stayed on a page reached by a link: it becomes the document of this tab."""
        def still_there() -> bool:
            try:
                return self.tabs.indexOf(viewer) >= 0 and viewer.url() == url
            except RuntimeError:
                return False

        def saved():
            if viewer.saving == url:                         # (else the reader is on yet another page, still being fetched)
                viewer.saving = ""

        def done(path: str):
            saved()
            if still_there():
                viewer.set_copy(path)
                self.remember_tabs()
                self._process(viewer, path, os.path.basename(path), False, True)    # a graph for each link would cost too much

        def failed(error: BaseException):
            saved()
            if still_there():
                viewer.ai_note = f"You can read this page, but the AI tutor cannot: {error}"
                self.tabs.setTabIcon(self.tabs.indexOf(viewer), icon("warning", ALERT))
                if self.tabs.currentWidget() is viewer:
                    self._refresh_ai()

        viewer.saving = url                                  # its tab is not put away while the page has no copy
        self.window_manager.download_document_async(url, on_done=done, on_error=failed)

    def _process(self, viewer, path: str, name: str, build_graph: bool, quiet: bool) -> None:
        """Have the service process ``path``, and show how that goes on the tab of ``viewer``. That takes minutes, in which the
        tab can fall asleep and wake: the callbacks keep its handle, not the viewer."""
        run, tab = object(), viewer.tab
        viewer.run = run
        unusable = damaged(path)
        if unusable:                                         # a book whose text is not what is on its pages: nothing is sent
            viewer.tab_state, viewer.ai_note = "warning", unusable
            self.tabs.setTabIcon(self.tabs.indexOf(viewer), icon("warning", ALERT))
            if self.tabs.currentWidget() is viewer:
                self._refresh_ai()
            return
        stopped = scanned_pages_declined(self, path, quiet)
        if stopped:                                          # scanned pages wait for the reader's yes: nothing is sent
            viewer.tab_state, viewer.ai_note = "warning", stopped
            self.tabs.setTabIcon(self.tabs.indexOf(viewer), icon("warning", ALERT))
            if self.tabs.currentWidget() is viewer:
                self._refresh_ai()
            return
        first_pages = {}
        indexing = self.config.indexing
        mode = viewer.index_mode = self._index_mode(path)
        if mode == "interactive" and path.lower().endswith(".pdf"):        # page 1 first
            first_pages["pages"] = 1
            viewer.set_unlocked(1)
        elif mode == "as_read" and path.lower().endswith((".pdf", ".pptx")):
            first_pages["pages"] = indexing.pages_step

        del viewer

        def retitle(text: str, state: str = "") -> bool:
            viewer = tab.widget                              # None: the tab was closed while we waited
            if viewer is None or viewer.run is not run:      # (or the reader followed a link to another page)
                return False
            index = self.tabs.indexOf(viewer)
            if index < 0:
                return False
            self.tabs.setTabText(index, text)
            viewer.tab_state = state
            self.tabs.setTabIcon(index, icon(state, ALERT if state == "warning" else "") if state else QIcon())
            return True

        def unlock_all():
            viewer = tab.widget
            if getattr(viewer, "unlocked", None) is not None:
                viewer.set_unlocked(None)
            if getattr(viewer, "resume_at", None) and self.tabs.currentWidget() is viewer:   # its page was still locked (ISS-0055)
                self._resume(viewer)

        def refresh():
            if self.tabs.currentWidget() is tab.widget:
                self._refresh_ai()

        def progress(job):
            viewer = tab.widget
            if getattr(viewer, "run", None) is not run:
                return
            if job.state == "paused":
                retitle(name, "pause")
                viewer.ai_note = "Document processing is paused. Resume it from Job status to use the AI tutor."
            else:
                retitle(f"{int(job.progress * 100)}% {name}", "wait")
                viewer.ai_note = f"Document is being processed: {int(job.progress * 100)}%" + (f"\n{job.stage}" if job.stage else "")
            refresh()

        def ready(doc_id: str):
            if retitle(name):
                viewer = tab.widget
                viewer.set_doc_id(str(doc_id))
                if "pages" in first_pages and hasattr(viewer, "set_unlocked"):
                    done, total = getattr(self.window_manager, "pages_of", lambda _d: (0, 0))(str(doc_id))
                    if mode == "interactive":
                        viewer.set_unlocked(done if 0 < done < total else None)
                viewer.ai_note = ""
                self.signals.document_opened.emit(str(doc_id), path)
                refresh()
                if viewer.resume_at and self.tabs.currentWidget() is viewer:     # its page was still locked
                    self._resume(viewer)
                if self.tabs.currentWidget() is viewer:
                    self._show_contents()
                    self.window_manager.show_document(str(doc_id))

        def failed(message: str):
            if retitle(name, "warning"):
                unlock_all()
                tab.widget.ai_note = f"Document could not be processed, so the AI tutor is not available: {message}"
                refresh()
                if not quiet:
                    QMessageBox.warning(self, "Could not process the document", message)

        def cancelled():
            if retitle(name, "cancelled"):
                unlock_all()
                tab.widget.ai_note = "Document processing was cancelled, so the AI tutor is not available for it. Open the document again to retry."
                refresh()

        self.window_manager.register_document_async(path, on_done=ready, on_error=failed, on_progress=progress,
                                                    on_cancelled=cancelled, build_graph=build_graph, **first_pages)

    def _close_tab(self, index: int):
        """Close tab at given index"""
        widget = self.tabs.widget(index)
        if widget:
            doc_id = getattr(widget, 'doc_id', None)

            self.tabs.removeTab(index)
            self.lifecycle.close(widget)

            # Emit signal to notify document closed
            if doc_id:
                self.signals.document_closed.emit(doc_id)
            self.remember_tabs()

    def _on_tutor_visibility(self, _visible: bool):
        shown = not self.dock.isHidden()
        self.toolbar.toggle_sidebar_action.setChecked(shown)
        self.signals.sidebar_toggled.emit(shown)

    def _toggle_theme(self):
        self.theme_manager.toggle_theme()
        self._keep_theme()

    def _fill_theme_menu(self):
        menu = self.toolbar.theme_menu
        menu.clear()
        for name in self.theme_manager.get_theme_names():
            action = menu.addAction(swatch(name), LABELS.get(name, name), lambda n=name: self._choose_theme(n))
            action.setCheckable(True)
            action.setChecked(name == self.theme_manager.current_theme)

    def _choose_theme(self, name: str):
        self.theme_manager.set_theme(name)
        self._keep_theme()

    def _keep_theme(self):
        """Keep the choice for the next start. (Not saved on every change: Settings previews themes.)"""
        self.config.theme.name = self.theme_manager.current_theme
        try:
            self.config.save()
        except OSError as e:
            self.statusBar().showMessage(f"The theme is not kept for the next start: {e}", 8000)

    # ------------------------------------------------------------------ the tour
    def tour_at_first_start(self) -> None:
        if not self.config.startup.tour_seen:
            self.start_tour()

    def start_tour(self) -> None:
        if self.tour is None:
            self.tour = Tour(self, tour_steps(self))
            self.tour.finished.connect(self._tour_seen)
            self.tour.start()

    def _tour_seen(self) -> None:
        """Finished or skipped: it does not come by itself again."""
        self.tour = None
        if self.config.startup.tour_seen:
            return
        self.config.startup.tour_seen = True
        try:
            self.config.save()
        except OSError as e:
            self.statusBar().showMessage(f"The tour will appear again at the next start, the settings could not be saved: {e}", 8000)

    def _on_text_selected(self, doc_id: str, text: str, page: int, position: int):
        """Handle text selection from any viewer"""
        # This would trigger explanation based on the selected text
        # For now, just log it
        print(f"Text selected: {text[:50]}...")

    def closeEvent(self, event):
        """Handle window close event"""
        self.remember_tabs()
        self._keep_tabs = False                             # closing the app is not closing the documents
        self.tabs.blockSignals(True)                        # the next tab need not wake up to be closed
        while self.tabs.count():
            self._close_tab(0)

        event.accept()
