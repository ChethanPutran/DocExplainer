"""What the tour says, which parts of the main window it points at, and which buttons it presses (docs/design/d24-tour.md).

Pressing must cost nothing: no file is opened, no model is asked, nothing is saved.
"""
from __future__ import annotations

from typing import Callable, List, Optional

from ..widgets.common.tour import TourStep
from .mode_dialog import ModeDialog

CARD_ROOM = 250                     # px below the reading modes, so that the card does not hide them


class _Panel:
    """Opens a panel (and a tab of it) for a step, and puts back what was there."""

    def __init__(self, action, tabs=None, page=None):
        self._action, self._tabs, self._page = action, tabs, page

    def show(self) -> None:
        self._open, self._tab = self._action.isChecked(), self._tabs.currentIndex() if self._tabs else 0
        self._action.setChecked(True)
        if self._tabs:
            self._tabs.setCurrentWidget(self._page)

    def undo(self) -> None:
        if self._tabs:
            self._tabs.setCurrentIndex(self._tab)
        self._action.setChecked(self._open)


class _OtherTheme:
    def __init__(self, themes):
        self._themes = themes

    def show(self) -> None:
        self._before = self._themes.current_theme
        self._themes.toggle_theme()                     # not the window's own way, which keeps the choice

    def undo(self) -> None:
        self._themes.set_theme(self._before)


def tour_steps(window) -> List[TourStep]:
    """The first and the last are screens of their own. The others follow the reader's way: open, read, ask, remember, find, organise."""
    bar, wm, tutor = window.toolbar, window.window_manager, window.sidebar
    ready = bool(window._current_doc_id())              # a document the tutor can work with

    def button(action):
        return bar.widgetForAction(action)

    def opens(action, title: str, text: str, inside: str, opened: Callable, press: Optional[Callable] = None) -> List[TourStep]:
        """The button, then the window it opens."""
        def show():
            (press or action.trigger)()
            return opened()
        return [TourStep(title, text, [button(action)], press=True), TourStep(title, inside, show=show)]

    def opens_panel(action, title: str, text: str, inside: str, dock, panel: _Panel) -> List[TourStep]:
        return [TourStep(title, text, [button(action)], press=True),
                TourStep(title, inside, [dock], show=panel.show, undo=panel.undo)]

    def mode_question():
        window._tour_mode = ModeDialog("your document", True, window.config.indexing.pages_step, window)
        window._tour_mode.layout().addSpacing(CARD_ROOM)
        window._tour_mode.show()
        return window._tour_mode

    themes = _OtherTheme(window.theme_manager)
    progress = ("Progress", "Shows how well you know the ideas of the document in front, how that changed over time, and what to review.")
    return [
        TourStep("Welcome to Doc Explainer",
                 "Read a document here, and ask about anything in it that is not clear.\n\n"
                 "This tour goes through the buttons one by one and shows what they open. It takes about five minutes; "
                 "you can skip it at any time and take it again from the Help menu."),
        # ---- open and read
        TourStep("Open", "Opens a file from your computer: PDF, EPUB, Word, PowerPoint, web page or text (Ctrl+O). "
                 "You can also drag a file into the window.", [button(bar.open_action)]),
        TourStep("Open link", "In the menu of Open. Opens a web page or a PDF from its address, or a paper from its arXiv id (Ctrl+L). "
                 "It asks for the link, and suggests the one you copied.", [button(bar.open_link_action)]),
        TourStep("Recent", "The menu of Open has the files you opened last. The start page, shown while no document is open, has them too.", [bar.recent_button]),
        TourStep("The document", "Each document opens in a tab here. Select text and right-click it to have it explained or summarized, "
                 "to ask about it, to highlight it, or to write a note. Ctrl+F finds words.", [window.tabs if window.tabs.count() else window.welcome.drop]),
        TourStep("Read", "Leads back to your documents from the places below it.", [button(bar.read_action)]),
        *opens_panel(bar.contents_action, "Contents", "Opens and closes the panel on the left (F9).",
                     "The pages, the table of contents, and your notes and highlights. Click one to go there.",
                     window.contents_dock, _Panel(bar.contents_action)),
        TourStep("Zoom", "Makes the document larger or smaller. Ctrl with the mouse wheel does the same, and Ctrl+0 goes back to the normal size.",
                 [button(bar.zoom_in_action), button(bar.zoom_out_action)]),
        *opens(bar.mode_action, "Reading mode", "Chooses how a PDF or a slide deck is prepared for the tutor.",
               "Page by page, a few pages ahead of you, or everything at once. You are asked this when you open a long document, "
               "and the button changes it later.", lambda: window._tour_mode, mode_question),
        TourStep("Process pages", "Prepares more pages of a long document for the tutor: you say up to which page. "
                 "It works once a document is open and its first pages are ready.", [button(bar.index_action)]),
        # ---- ask
        *opens_panel(bar.toggle_sidebar_action, "AI Tutor", "Opens and closes the tutor (Ctrl+B).",
                     "Type or speak a question, and follow the links in the answer to the passages it is based on. Below the question you choose the level, "
                     "and with the three dots the language of the answers. Further tabs suggest resources and turn a paper into a model. The tutor is ready when the document "
                     "has been processed; you can read in the meantime.",
                     window.dock, _Panel(bar.toggle_sidebar_action, tutor.tab_widget, tutor.chat_panel)),
        TourStep("Snip", "Drag a rectangle over a figure, a table or an equation (Ctrl+Shift+S). The picture goes along with your next question.",
                 [button(bar.snip_action)]),
        TourStep("Export chat", "Saves the conversation about the document in front, with its notes, as Markdown or PDF.", [button(bar.export_action)]),
        # ---- remember
        *opens_panel(bar.quiz_action, "Quiz me", "Asks questions about the document in front.",
                     "The tab \u201cLearn\u201d appears here when the document is ready. Check your level, or practise what you just read. "
                     "The tutor uses the results to match its answers to what you know.",
                     window.dock, _Panel(bar.toggle_sidebar_action, tutor.tab_widget, tutor.learn_panel)),
        *opens(bar.review_action, "Review", "Brings back what you are about to forget. The number on it is the number of questions for today.",
               "A few questions a day, from all your documents. \u201cShow me where\u201d takes you to the passage, and the questions can be exported for Anki.",
               lambda: wm.review_window),
        *(opens(bar.progress_action, *progress, "Your knowledge over time, and each idea with what you showed about it.", lambda: wm.progress_window) if ready
          else [TourStep(progress[0], progress[1] + " It opens once a document is ready.", [button(bar.progress_action)])]),
        # ---- find
        *opens(bar.library_action, "Library", "All documents you have opened, with what was prepared for each.",
               "Open or delete a document, build its knowledge graph (quizzes and progress need it), or ask one question to all documents with "
               "\u201cAsk my library\u201d (Ctrl+Shift+K).", lambda: wm.library_window),
        *opens(bar.search_action, "Search", "Finds words anywhere (Ctrl+K).",
               "Looks through your documents, notes, highlights and conversations. A click on a result takes you to its place.", lambda: wm.search_window),
        # ---- organise
        *opens(bar.research_action, "Research", "For papers: what to read, in which order, and how they belong together (Ctrl+R).",
               "The tabs hold your reading queue, all papers, collections, a map and your progress. From here you can also look through papers with "
               "a quick pass, compare them in a table, and draft a literature review.", lambda: wm.research_window),
        *opens(bar.news_action, "News", "Tells you what happened in your field, once or twice a week.",
               "Each issue is a page of about two minutes: what grew, what was discussed, and what is close to your papers. "
               "You choose how often in the settings, or turn it off.", lambda: wm.news.window, lambda: wm.show_news(make=False)),
        *opens(bar.jobs_action, "Job status", "Shows what is being done with your documents.",
               "Each document that is processed has a line here. You can pause, resume or cancel the work.", lambda: wm.jobs_window),
        # ---- set up
        *opens(bar.settings_action, "Settings", "How the app looks, speaks and works (Ctrl+,).",
               "The tabs hold the language of the answers, the voice, how documents are processed, the language model and what it costs.",
               lambda: wm.settings_window),
        TourStep("Theme", "Changes between light and dark colours.", [button(bar.theme_action)], press=True),
        TourStep("Theme", "This is the other one. Your own colours come back with the next step.", [button(bar.theme_action)],
                 show=themes.show, undo=themes.undo),
        TourStep("Help", "\u201cTake the tour\u201d is in this menu, whenever you want to see it again.", [window.menuBar()]),
        TourStep("You are ready", "Press Open to choose your first document, or drag one into the window."),
    ]
