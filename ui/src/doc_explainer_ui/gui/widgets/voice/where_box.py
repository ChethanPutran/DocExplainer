"""The two Settings rows "on this computer or online" for speech (D27 section 1). Choosing online asks first: what is sent, to whom, at what
price, and that it needs a network. Cancelled, nothing changes. Nothing is switched to online without that answer."""
from __future__ import annotations

from typing import Callable, Optional

from PySide6.QtWidgets import QComboBox, QMessageBox
from shiboken6 import isValid

from ...utils.background import Background

LOCAL, ONLINE = "local", "online"
JOBS = {
    "input": ("Speech to text", "transcription_model", "the recorded sound of each question you speak",
              lambda info: f"about {info.price_per_hour:.2f} $ for an hour of speech" if info.price_per_hour is not None else ""),
    "output": ("Reading answers aloud", "speech_model", "the text of every answer read aloud",
               lambda info: (f"about {info.price_per_million_characters / 1000:.3f} $ for a thousand characters (a long answer has about 2000)"
                             if info.price_per_million_characters is not None else "")),
}


def asking(job: str, info) -> str:
    """What the dialog says before ``job`` (input | output) goes online; "" when the provider does not offer it."""
    title, field, sent, cost = JOBS[job]
    model = getattr(info, field)
    if not model:
        return ""
    price = cost(info) or "a price the provider does not list"
    return (f"{title} online sends {sent} to {info.provider} ({model}), through your service, with the service's key.\n\n"
            f"It costs {price}; Settings > Usage counts it. It works only with a network, and when it fails nothing on this computer "
            f"takes over: you are told, and can switch back here.\n\nUse {info.provider} for {title.lower()}?")


def embedding_question(target: str, info) -> str:
    """What is asked before searching switches (``info``: the service's ``EmbeddingsInfo``); "" = the provider offers no embeddings."""
    count = f"{info.documents} document{'s' if info.documents != 1 else ''}"
    if target == LOCAL:
        return (f"Searching goes back to the model on this computer. The {count} you have are embedded again here: it costs nothing and "
                f"takes some minutes; a document asked meanwhile is done first.\n\nSwitch back to this computer?")
    if not info.model:
        return ""
    cost = f"about {info.estimate:.4f} $" if info.estimate is not None else "a price the provider does not list"
    return (f"Searching online sends every processed text, every question, the sentences of each answer, concept names and paper titles "
            f"to {info.provider} ({info.model}), through your service, with the service's key.\n\n"
            f"The {count} you have ({info.characters:,} characters) are embedded again now: {cost}. New documents cost more as they come. "
            f"Searching then works only with a network, and when it fails nothing on this computer takes over.\n\n"
            f"This applies to the whole service, at once. Use {info.provider} for searching?")


def ocr_question(target: str, info) -> str:
    """What is asked before scanned pages are read another way (``info``: the service's ``OcrInfo``); "" = no vision model."""
    if target == LOCAL:
        return "Scanned pages will be read on this computer (RapidOCR): nothing is sent. Switch?"
    if not info.vision_model:
        return ""
    cost = f"about {info.price_per_page:.4f} $ a page" if info.price_per_page is not None else "a price the provider does not list"
    return (f"Reading scanned pages online sends the picture of every scanned page to {info.provider} ({info.vision_model}), through your "
            f"service: one request a page, {cost}. Before a document with scanned pages is processed, you are told how many it has and "
            f"asked.\n\nIt works only with a network, and when it fails nothing on this computer takes over. This applies to the whole "
            f"service, at once. Use {info.provider} for scanned pages?")


class WhereBox(QComboBox):
    """"On this computer" or "Online". Going online always asks first; nothing changes when the reader says no.

    For speech (``job`` input | output) the choice is the app's and is saved with Settings. For a server-wide choice (embeddings) pass
    ``question(target, info)`` (what to ask before switching to ``target``; "" = the provider offers nothing) and ``apply(target)``, which
    switches on the service at once after a yes, and is asked for both directions.
    """

    def __init__(self, job: str, current: str, local_label: str, info: Optional[Callable[[], object]], parent=None,
                 ask: Optional[Callable[[str, str], bool]] = None, tell: Optional[Callable[[str, str], None]] = None,
                 title: str = "", question: Optional[Callable[[str, object], str]] = None,
                 apply: Optional[Callable[[str], object]] = None):
        """``info``: what the service says about the job (``client.speech_info``; None = not connected); ``ask``/``tell`` show a question
        or a message (QMessageBox; replaced in tests)."""
        super().__init__(parent)
        self.job, self._info, self._bg, self._apply = job, info, Background(), apply
        self.title = title or JOBS[job][0]
        self._question = question or (lambda target, about: asking(job, about))
        self._ask = ask or (lambda title, text: QMessageBox.question(self, title, text) == QMessageBox.StandardButton.Yes)
        self._tell = tell or (lambda title, text: QMessageBox.information(self, title, text))
        self.addItem(local_label, LOCAL)
        self.addItem("Online, through the chat model's provider", ONLINE)
        self.setCurrentIndex(self.findData(current) if self.findData(current) >= 0 else 0)
        self._settled = self.currentData()
        self.activated.connect(self._chosen)
        self.applied = None                                # the service's answer to the last switch (``apply``)

    def where(self) -> str:
        return self._settled

    def _chosen(self, _index: int) -> None:
        target = self.currentData()
        if target == self._settled:
            return
        if target == LOCAL and self._apply is None:        # back to this computer: nothing is sent, nothing to ask
            self._settled = LOCAL
            return
        self._back()                                       # stays as it was until the reader says yes
        if self._info is None:
            self._tell(self.title, "The service is not connected, so it cannot be asked what its provider offers.")
            return
        self.setEnabled(False)

        def done(info) -> None:
            if not isValid(self):                          # Settings was closed meanwhile
                return
            self.setEnabled(True)
            text = self._question(target, info)
            if not text:
                self._tell(self.title, f"{info.provider} offers no {self.title.lower()} here. Choose another provider in Settings > Model, "
                                       "or keep the model on this computer.")
            elif self._ask(self.title, text):
                self._switch(target)

        self._bg.run(lambda emit, cancel: self._info(), on_done=done, on_error=self._failed)

    def _switch(self, target: str) -> None:
        if self._apply is None:
            self._settle(target)
            return
        self.setEnabled(False)

        def done(answer) -> None:
            if not isValid(self):
                return
            self.setEnabled(True)
            self.applied = answer
            self._settle(target)

        self._bg.run(lambda emit, cancel: self._apply(target), on_done=done, on_error=self._failed)

    def _settle(self, target: str) -> None:
        self._settled = target
        self.setCurrentIndex(self.findData(target))

    def _failed(self, error) -> None:
        if not isValid(self):
            return
        self.setEnabled(True)
        self._tell(self.title, f"The service did not answer: {getattr(error, 'message', None) or error}")

    def _back(self) -> None:
        self.setCurrentIndex(self.findData(self._settled))
