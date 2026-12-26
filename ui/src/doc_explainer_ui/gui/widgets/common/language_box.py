"""The language in which the tutor writes: one of a list, or typed."""
from __future__ import annotations

from PySide6.QtCore import QRegularExpression, Qt, Signal
from PySide6.QtGui import QRegularExpressionValidator, QValidator
from PySide6.QtWidgets import QComboBox, QCompleter

DOCUMENT = "document"                       # in the settings: the language of the document
_AS_DOCUMENT = "As the document"
# With the code at the beginning of the names of Piper's voices
LANGUAGES = {"English": "en", "Hindi": "hi", "Arabic": "ar", "Bengali": "bn", "Chinese": "zh", "Dutch": "nl", "French": "fr", "German": "de", "Gujarati": "gu",
             "Indonesian": "id", "Italian": "it", "Japanese": "ja", "Kannada": "kn", "Korean": "ko", "Malayalam": "ml", "Marathi": "mr", "Nepali": "ne",
             "Persian": "fa", "Polish": "pl", "Portuguese": "pt", "Punjabi": "pa", "Russian": "ru", "Spanish": "es", "Tamil": "ta", "Telugu": "te",
             "Turkish": "tr", "Ukrainian": "uk", "Urdu": "ur", "Vietnamese": "vi"}


class LanguageBox(QComboBox):
    chosen = Signal(str)                    # by the reader: "document" or the name of a language

    def __init__(self, parent=None):
        super().__init__(parent)
        self._setting = DOCUMENT
        self.setAccessibleName("Language of the answers")
        self.setToolTip("The language in which the tutor writes: choose one, or type its name. The document is not translated.")
        self.addItem(_AS_DOCUMENT)
        self.addItems(list(LANGUAGES))
        self.setEditable(True)
        self.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.setMinimumContentsLength(10)
        self.completer().setCompletionMode(QCompleter.CompletionMode.PopupCompletion)
        self.completer().setCaseSensitivity(Qt.CaseSensitivity.CaseInsensitive)
        # letters with their vowel signs, single spaces and hyphens: the name goes into the prompt, and the service refuses anything else
        self.setValidator(QRegularExpressionValidator(QRegularExpression(r"[\p{L}\p{M}]+([ -][\p{L}\p{M}]+)*"), self))
        self.lineEdit().setMaxLength(40)
        self.activated.connect(lambda _: self._take())
        self.lineEdit().editingFinished.connect(self._take)

    def setting(self) -> str:
        return self._setting

    def language(self) -> str:
        """For a request: "" = that of the document."""
        return "" if self._setting == DOCUMENT else self._setting

    def set_language(self, setting: str) -> None:
        self._setting = " ".join(setting.split()) or DOCUMENT
        if self._setting.casefold() == DOCUMENT:
            self._setting = DOCUMENT
        self.setEditText(_AS_DOCUMENT if self._setting == DOCUMENT else self._setting)
        self.lineEdit().setCursorPosition(0)

    def _take(self) -> None:
        typed = " ".join(self.currentText().split())
        if typed and self.validator().validate(typed, 0)[0] != QValidator.State.Acceptable:
            self.set_language(self._setting)                # as it was
            return
        listed = {name.casefold(): name for name in LANGUAGES}
        before = self._setting
        self.set_language(DOCUMENT if typed.casefold() in ("", _AS_DOCUMENT.casefold()) else listed.get(typed.casefold(), typed))
        if self._setting != before:
            self.chosen.emit(self._setting)
