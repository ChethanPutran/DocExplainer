"""The two Settings rows "on this computer or online" for speech (D27 section 1). Choosing online asks first: what is sent, to whom, at what
price, and that it needs a network. Cancelled, nothing changes. Nothing is switched to online without that answer."""
from __future__ import annotations

from typing import Callable, Optional

from PySide6.QtWidgets import QComboBox, QMessageBox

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


class WhereBox(QComboBox):
    def __init__(self, job: str, current: str, local_label: str, speech_info: Optional[Callable[[], object]], parent=None,
                 ask: Optional[Callable[[str, str], bool]] = None, tell: Optional[Callable[[str, str], None]] = None):
        """``speech_info``: the service's ``client.speech_info`` (None = not connected); ``ask``/``tell`` show a question or a message
        (QMessageBox; replaced in tests)."""
        super().__init__(parent)
        self.job, self._info, self._bg = job, speech_info, Background()
        self._ask = ask or (lambda title, text: QMessageBox.question(self, title, text) == QMessageBox.StandardButton.Yes)
        self._tell = tell or (lambda title, text: QMessageBox.information(self, title, text))
        self.addItem(local_label, LOCAL)
        self.addItem("Online, through the chat model's provider", ONLINE)
        self.setCurrentIndex(self.findData(current) if self.findData(current) >= 0 else 0)
        self._settled = self.currentData()
        self.activated.connect(self._chosen)

    def where(self) -> str:
        return self._settled

    def _chosen(self, _index: int) -> None:
        if self.currentData() == self._settled:
            return
        if self.currentData() == LOCAL:
            self._settled = LOCAL
            return
        self._back()                                       # stays local until the reader says yes
        title = JOBS[self.job][0]
        if self._info is None:
            self._tell(title, "The service is not connected, so it cannot be asked what its provider offers.")
            return
        self.setEnabled(False)

        def done(info) -> None:
            self.setEnabled(True)
            text = asking(self.job, info)
            if not text:
                self._tell(title, f"{info.provider} offers no {title.lower()} here. Choose another provider in Settings > Model, "
                                  "or keep the model on this computer.")
            elif self._ask(title, text):
                self._settled = ONLINE
                self.setCurrentIndex(self.findData(ONLINE))

        def failed(error) -> None:
            self.setEnabled(True)
            self._tell(title, f"The service did not answer: {getattr(error, 'message', None) or error}")

        self._bg.run(lambda emit, cancel: self._info(), on_done=done, on_error=failed)

    def _back(self) -> None:
        self.setCurrentIndex(self.findData(self._settled))
