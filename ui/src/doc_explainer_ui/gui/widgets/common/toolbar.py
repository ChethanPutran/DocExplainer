from PySide6.QtWidgets import QMenu, QSizePolicy, QToolBar, QToolButton, QWidget
from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QAction, QActionGroup

from ...styles.icons import icon, numbered


class PlacesRail(QToolBar):
    """The left edge of the window, always there: where the reader can go."""

    def __init__(self, parent=None):
        super().__init__("Places", parent)
        self.setObjectName("rail")
        self.setOrientation(Qt.Orientation.Vertical)
        self.setMovable(False)
        self.setIconSize(QSize(20, 20))
        self.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextUnderIcon)
        self._places = QActionGroup(self)

        self.read_action = QAction(icon("mode"), "Read", self)
        self.read_action.setStatusTip("Back to your documents")
        self.addAction(self.read_action)
        # Library
        self.library_action = QAction(icon("library"), "Library", self)
        self.library_action.setStatusTip("All documents on the server: open or delete them")
        self.addAction(self.library_action)

        self.search_action = QAction(icon("search"), "Search", self)
        self.search_action.setStatusTip("Find words in all your documents, notes, highlights and conversations (Ctrl+K)")
        self.search_action.setShortcut("Ctrl+K")
        self.addAction(self.search_action)

        # The reader's papers
        self.research_action = QAction(icon("research"), "Research", self)
        self.research_action.setStatusTip("Your papers: what to read next, collections and progress (Ctrl+R)")
        self.research_action.setShortcut("Ctrl+R")
        self.addAction(self.research_action)

        # What happened in the field; the number of issues that were not read is the only notification there is
        self.news_action = QAction(icon("bell"), "News", self)
        self.news_action.setStatusTip("What happened in your field: once or twice a week, a page of two minutes")
        self.addAction(self.news_action)

        # The daily review; the number of questions for today is the only reminder there is
        self.review_action = QAction(icon("review"), "Review", self)
        self.review_action.setStatusTip("A few questions on what you are about to forget, from all your documents")
        self.addAction(self.review_action)

        gap = QWidget()
        gap.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Expanding)
        gap.setStyleSheet("background: transparent;")
        self.addWidget(gap)

        # Job status
        self.jobs_action = QAction(icon("jobs"), "Jobs", self)
        self.jobs_action.setStatusTip("Show what the server is doing with your documents")
        self.addAction(self.jobs_action)

        self.settings_action = QAction(icon("settings"), "Settings", self)
        self.settings_action.setStatusTip("Indexing mode, knowledge graph, voice and server (Ctrl+,)")
        self.settings_action.setShortcut("Ctrl+,")
        self.addAction(self.settings_action)

        # Theme toggle
        self.theme_action = QAction(icon("theme"), "Theme", self)
        self.theme_menu = QMenu(self)                 # filled by the window each time it opens
        self.theme_action.setMenu(self.theme_menu)
        self.theme_action.setStatusTip("Change between day and night, or choose a theme from the menu")
        self.addAction(self.theme_action)

        self._names = {"read": self.read_action, "library": self.library_action, "research": self.research_action,
                       "review": self.review_action, "news": self.news_action, "jobs": self.jobs_action, "settings": self.settings_action}
        for action in self._names.values():
            action.setCheckable(True)
            self._places.addAction(action)
        self.show_place("read")

    def show_place(self, name: str) -> None:
        self._names[name].setChecked(True)

    def set_news_count(self, count: int) -> None:
        self.news_action.setIcon(numbered("bell", count))
        self.news_action.setText(f"News ({count})" if count else "News")
        self.news_action.setToolTip(f"{count} new issue{'s' * (count != 1)}" if count else "What happened in your field")

    def set_review_count(self, count: int) -> None:
        self.review_action.setIcon(numbered("review", count))
        self.review_action.setText(f"Review ({count})" if count else "Review")
        self.review_action.setToolTip(f"{count} question{'s' * (count != 1)} for today" if count else "Review: nothing is due today")


class MainToolbar(QToolBar):
    """What concerns the document in front, above it. The places of the app are in ``rail``."""
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMovable(False)
        self.setIconSize(QSize(20, 20))
        self.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextUnderIcon)
        self.rail = PlacesRail()
        for name, action in vars(self.rail).items():            # one address for every button of the window
            if name.endswith("_action"):
                setattr(self, name, action)
        self.theme_menu, self.set_news_count, self.set_review_count = self.rail.theme_menu, self.rail.set_news_count, self.rail.set_review_count
        self._setup_actions()
        self.toolButtonStyleChanged.connect(self.open_button.setToolButtonStyle)   # an added widget does not follow
        self._labelled_width = 0                    # what the toolbar needs with every name shown

    def resizeEvent(self, event) -> None:
        """A narrow window drops the names (they stay as tooltips) rather than hiding the last buttons."""
        super().resizeEvent(event)
        if self.toolButtonStyle() == Qt.ToolButtonStyle.ToolButtonTextUnderIcon:
            self._labelled_width = self.sizeHint().width()
        wanted = (Qt.ToolButtonStyle.ToolButtonTextUnderIcon if event.size().width() >= self._labelled_width
                  else Qt.ToolButtonStyle.ToolButtonIconOnly)
        if wanted != self.toolButtonStyle():
            self.setToolButtonStyle(wanted)
            # without names, the icons also move closer together so that the last one still fits
            self.setStyleSheet("QToolBar { spacing: 0px; } QToolBar QToolButton { padding: 6px 3px; }"
                               "QToolBar::separator { margin: 5px 3px; }"
                               if wanted == Qt.ToolButtonStyle.ToolButtonIconOnly else "")
    
    def _setup_actions(self):
        """Setup toolbar actions"""
        # Open: a click opens a file, its menu has the rest
        self.open_action = QAction(icon("open"), "Open", self)
        self.open_action.setStatusTip("Open a document (Ctrl+O)")
        self.open_link_action = QAction(icon("link"), "Open link...", self)
        self.open_link_action.setStatusTip("Open a document from a web link or an arXiv id (Ctrl+L)")
        self.open_link_action.setShortcut("Ctrl+L")
        self.open_menu = QMenu(self)
        self.open_menu.addAction(self.open_link_action)
        self.recent_menu = self.open_menu.addMenu(icon("recent"), "Recent")         # filled by the window each time it opens
        self.recent_button = self.open_button = QToolButton(self)
        self.open_button.setDefaultAction(self.open_action)
        self.open_button.setMenu(self.open_menu)
        self.open_button.setPopupMode(QToolButton.ToolButtonPopupMode.MenuButtonPopup)
        self.open_button.setToolButtonStyle(self.toolButtonStyle())
        self.addWidget(self.open_button)

        # Pages and table of contents (left of the document, like the button that shows them)
        self.contents_action = QAction(icon("contents"), "Contents", self)
        self.contents_action.setStatusTip("Show the pages and the table of contents (F9)")
        self.contents_action.setShortcut("F9")
        self.contents_action.setCheckable(True)
        self.contents_action.setChecked(True)
        self.addAction(self.contents_action)
        self.addSeparator()

        # Cut a rectangle out of the page and ask about it
        self.snip_action = QAction(icon("snip"), "Snip", self)
        self.snip_action.setStatusTip("Drag a rectangle over a figure, table or equation and ask about it (Ctrl+Shift+S)")
        self.snip_action.setShortcut("Ctrl+Shift+S")
        self.addAction(self.snip_action)

        self.addSeparator()
        
        # View actions
        self.zoom_in_action = QAction(icon("zoom_in"), "Larger", self)
        self.zoom_out_action = QAction(icon("zoom_out"), "Smaller", self)
        self.addAction(self.zoom_in_action)
        self.addAction(self.zoom_out_action)
        
        self.addSeparator()
        
        self.mode_action = QAction(icon("mode"), "Reading mode", self)
        self.mode_action.setStatusTip("Choose how this document is read: interactive, as you go, or all at once")
        self.addAction(self.mode_action)

        # Process more of a long document
        self.index_action = QAction(icon("pages"), "Process pages", self)
        self.index_action.setStatusTip("Choose how many pages from the start to process for the AI tutor")
        self.addAction(self.index_action)

        # Quiz
        self.quiz_action = QAction(icon("quiz"), "Quiz me", self)
        self.quiz_action.setStatusTip("Check your level or practise with a quiz on this document")
        self.addAction(self.quiz_action)

        # Progress dashboard
        self.progress_action = QAction(icon("progress"), "Progress", self)
        self.progress_action.setStatusTip("Your mastery over time and what to review")
        self.addAction(self.progress_action)

        # Export the conversation
        self.export_action = QAction(icon("export"), "Export chat", self)
        self.export_action.setStatusTip("Save this conversation and its notes as Markdown or PDF")
        self.addAction(self.export_action)

        # The AI tutor, at the right end: above the panel it opens and closes
        gap = QWidget()
        gap.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        gap.setStyleSheet("background: transparent;")
        self.addWidget(gap)
        self.toggle_sidebar_action = QAction(icon("sidebar"), "AI Tutor", self)
        self.toggle_sidebar_action.setStatusTip("Show or close the AI tutor (Ctrl+B)")
        self.toggle_sidebar_action.setShortcut("Ctrl+B")
        self.toggle_sidebar_action.setCheckable(True)
        self.toggle_sidebar_action.setChecked(True)
        self.addAction(self.toggle_sidebar_action)

    def widgetForAction(self, action):
        """The button of an action, wherever it is."""
        if action in (self.open_action, self.open_link_action):
            return self.open_button
        return super().widgetForAction(action) or self.rail.widgetForAction(action)
