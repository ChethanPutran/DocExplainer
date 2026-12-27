from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QLabel, QPushButton, QTabWidget, QVBoxLayout

from ..base.base_widget import BaseWidget
from .chat_panel import LEVEL_NAMES, ChatPanel
from .feedback_bar import FeedbackBar
from .lab_panel import LabPanel
from .learn_panel import LearnPanel
from .recommendations_panel import RecommendationsPanel
from ..common.buttons import plain


class Sidebar(BaseWidget):
    """The AI tutor: a conversation (with its sessions and notes), suggested resources, and learning/quizzes."""

    details_requested = Signal()         # "show me the job status"
    feedback_given = Signal(str, list)   # verdict, concept ids the answer was about
    again_requested = Signal(str)        # "explain that again", in words for the tutor
    check_requested = Signal()           # test what the reader knows

    def __init__(self, parent=None, signals=None, speaker=None):
        self._speaker = speaker
        super().__init__(parent, signals)
        self._concept_ids = []
        self._answer_level, self._again = "", ""

    def _setup_ui(self):
        layout = QVBoxLayout()
        layout.setContentsMargins(0, 0, 0, 0)
        self.tab_widget = QTabWidget()
        self.chat_panel = ChatPanel(speaker=self._speaker)
        self.recommendations_panel = RecommendationsPanel()
        self.learn_panel = LearnPanel()
        self.lab_panel = LabPanel()
        self.feedback_bar = FeedbackBar(self.chat_panel)            # goes under the newest answer (``_offer_feedback``)
        self.tab_widget.addTab(self.chat_panel, "Ask")
        self.tab_widget.addTab(self.recommendations_panel, "Resources")
        self.tab_widget.addTab(self.learn_panel, "Learn")
        self.tab_widget.addTab(self.lab_panel, "Model")
        layout.addWidget(self.tab_widget)

        # Shown INSTEAD of the tabs until the document is ready on the server: no AI feature is offered before that.
        self.unavailable_label = QLabel()
        self.unavailable_label.setWordWrap(True)
        self.unavailable_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.unavailable_label.setProperty("muted", True)
        self.unavailable_label.setStyleSheet("padding: 24px;")
        layout.addWidget(self.unavailable_label)
        self.details_button = QPushButton("View job status and details")
        plain(self.details_button)
        self.details_button.clicked.connect(self.details_requested.emit)
        layout.addWidget(self.details_button)
        self.setLayout(layout)
        self.set_unavailable("Open a document to use the AI tutor.")

    def _connect_signals(self):
        self.feedback_bar.verdict_given.connect(self._on_verdict)
        self.feedback_bar.again_requested.connect(lambda: self.again_requested.emit(self._again))
        self.feedback_bar.check_requested.connect(self.check_requested.emit)

    # ------------------------------------------------------------------ what a finished answer changes elsewhere
    def on_reply_done(self, result: dict) -> None:
        """The answer is complete: its resources go to the Resources tab, and feedback can now be given about it."""
        explanation = result.get("explanation") or {}
        self._concept_ids = list((explanation.get("context_used") or {}).get("concept_ids", []))
        self._answer_level = (explanation.get("style") or {}).get("level", "")
        self._offer_feedback(True)
        self.recommendations_panel.set_resources(explanation.get("resources") or [])

    def on_history(self, messages: list) -> None:
        """A stored conversation is on screen: its last answer can be rated too."""
        last = messages[-1] if messages and messages[-1]["role"] == "assistant" else None
        meta = (last or {}).get("meta") or {}
        self._concept_ids, self._answer_level = list(meta.get("concept_ids") or []), meta.get("level", "")
        self._offer_feedback(last is not None)

    def _offer_feedback(self, on: bool) -> None:
        if on:
            self.chat_panel.show_rating(self.feedback_bar)
        self.feedback_bar.reset(on)

    def _on_verdict(self, verdict: str) -> None:
        """Too hard / too easy: the next answers are one level down / up from the one this answer was given at."""
        levels, panel = list(LEVEL_NAMES), self.chat_panel
        given = self._answer_level or panel.level() or "intermediate"
        i = levels.index(given) + {"too_hard": -1, "too_easy": 1}.get(verdict, 0)
        new = levels[min(max(i, 0), len(levels) - 1)]
        if verdict == "just_right":
            message = "Good. The next answers stay like this."
        elif new == given:
            message = f"{LEVEL_NAMES[new]} is already the {'simplest' if verdict == 'too_hard' else 'highest'} level."
        else:
            message = f"The next answers are for the level {LEVEL_NAMES[new]}."
        if verdict != "just_right":
            panel.choose_level(new)
            self._again = "Explain that again, " + ("more simply." if verdict == "too_hard" else "in more depth.")
        self.feedback_bar.show_result(message, again=verdict != "just_right", check=bool(self._concept_ids))
        self.feedback_given.emit(verdict, list(self._concept_ids))

    def show_lab_tab(self):
        self.tab_widget.setCurrentWidget(self.lab_panel)

    def show_learn_tab(self):
        self.tab_widget.setCurrentWidget(self.learn_panel)

    def set_unavailable(self, message: str):
        """Hide every AI feature and say why."""
        self.tab_widget.hide()
        self.unavailable_label.setText(message)
        self.unavailable_label.show()
        self.details_button.show()

    def set_available(self):
        self.unavailable_label.hide()
        self.details_button.hide()
        self.tab_widget.show()

    @property
    def available(self) -> bool:
        return not self.unavailable_label.isVisibleTo(self)

    def clear(self):
        """Forget what belongs to the document that was on screen."""
        self.chat_panel.clear()
        self.recommendations_panel.clear()
        self.learn_panel.clear()
        self.lab_panel.clear()
        self._concept_ids = []
        self.feedback_bar.reset(False)
