"""Settings dialog. It edits the UI's own settings and writes them to ``ui_config.yaml``: the one source (with
the packaged defaults and ``DOC_EXPLAINER_UI_*`` environment variables) that is read at start-up. The language
model and the knowledge graph belong to the server (``llm_config.yaml`` / ``backend_config.yaml``)."""
from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Optional

from PySide6.QtWidgets import (QCheckBox, QComboBox, QCompleter, QDialog, QDoubleSpinBox, QFormLayout, QHBoxLayout, QLabel, QLineEdit, QMessageBox, QPushButton, QScrollArea, QSpinBox, QTabWidget, QVBoxLayout, QWidget)
from PySide6.QtCore import QSize, Qt
from shiboken6 import isValid

from ..styles.icons import swatch
from ..styles.theme import LABELS
from ..utils import clock
from ..utils.background import Background
from ..utils.keys_file import KeyNotSaved, save_key
from ..widgets.common.model_table import ModelTable, price
from ..widgets.voice.audio_devices import microphones
from ..widgets.common.language_box import LanguageBox
from ..widgets.voice.piper_engine import kokoro_speed, sample_speaker
from ..widgets.voice.speech_model import MOONSHINE_SIZES
from ..widgets.voice.voice_picker import VoicePicker
from ..widgets.voice.where_box import WhereBox, embedding_question, ocr_question
from ..utils.local_server import can_start
from .usage_page import UsagePage
from doc_explainer_ui.config import UIConfig
from ..widgets.common.buttons import plain
from ..widgets.common.page import page as lay_out

LEVELS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")


def _page(*rows) -> QWidget:
    page, form = QWidget(), QFormLayout()
    page.setLayout(form)
    for label, widget in rows:
        form.addRow(label, widget)
    return page


def _spin(lo, hi, value, cls=QSpinBox, **kw):
    w = cls()
    w.setRange(lo, hi)
    for k, v in kw.items():
        getattr(w, k)(v)
    w.setValue(value)
    return w


class ModelPage(QWidget):
    """The server's language model. Applied at once by its own button (the server tries it first), not by Save.

    ``local``: the service runs on this computer, so the key can be given here (D29): written to the file the service names, which it
    then reads again. For a service elsewhere the key is never sent: it is set there."""

    def __init__(self, client, parent=None, local: bool = False):
        super().__init__(parent)
        self.client, self._bg, self._providers, self._chosen = client, Background(), {}, ("", "")
        self.local, self.keys_file = local, ""
        self.provider = QComboBox()
        self.model = QComboBox()
        self.model.setEditable(True)
        self.model.setMinimumContentsLength(28)
        self.vision = QComboBox()
        self.vision.setEditable(True)
        self.vision.setMinimumContentsLength(28)
        self.vision.setToolTip("Answers questions about a picture cut out with Snip. It must be able to read images.")
        self.reasoning = QComboBox()
        self.reasoning.setToolTip("How long the model thinks before it answers. More thinking costs more output tokens and time.")
        self.key = QLabel()
        self.key.setWordWrap(True)
        self.key_input = QLineEdit()
        self.key_input.setEchoMode(QLineEdit.EchoMode.Password)
        self.key_input.setPlaceholderText("Paste your API key")
        self.key_save = QPushButton("Save key")
        self.key_remove = QPushButton("Remove")
        plain(self.key_remove)
        key_row = QHBoxLayout()
        key_row.setContentsMargins(0, 0, 0, 0)
        for w in (self.key_input, self.key_save, self.key_remove):
            key_row.addWidget(w)
        self.key_editor = QWidget()
        self.key_editor.setLayout(key_row)
        self.key_editor.hide()
        self.key_save.clicked.connect(lambda: self._save_key(self.key_input.text()))
        self.key_input.returnPressed.connect(lambda: self._save_key(self.key_input.text()))
        self.key_remove.clicked.connect(lambda: self._save_key(None))
        self.status = QLabel("Asking the server...")
        self.status.setWordWrap(True)
        self.load_button = QPushButton("Reload model list")
        self.apply_button = QPushButton("Test and apply")
        plain(self.load_button)
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(self.load_button)
        row.addWidget(self.apply_button)
        row.addStretch()
        buttons = QWidget()
        buttons.setLayout(row)
        self.note = QLabel()
        self.note.setObjectName("connectNote")
        self.note.setWordWrap(True)
        self.note.hide()
        choices = _page(("", self.note), ("Provider", self.provider), ("Model", self.model), ("Reasoning", self.reasoning),
                        ("Model for pictures", self.vision), ("API key", self.key), ("", self.key_editor),
                        ("", buttons), ("", self.status))
        QVBoxLayout(self).addWidget(choices)
        self.table = ModelTable()
        self.table.text_model_chosen.connect(self.model.setEditText)
        self.table.vision_model_chosen.connect(self.vision.setEditText)
        self.layout().addWidget(self.table, 1)
        self._prices = {}
        self.apply_button.setEnabled(False)
        self.load_button.setEnabled(False)
        self.provider.currentTextChanged.connect(self._on_provider)
        self.model.currentTextChanged.connect(lambda _: self._offer_levels())
        self.load_button.clicked.connect(self._reload)
        self.apply_button.clicked.connect(self._apply)
        self._reload()

    def _reload(self) -> None:
        if self._providers:
            self._load_models()
        else:                                            # the server has not been asked successfully yet
            self.status.setText("Asking the server...")
            self.load_button.setEnabled(False)
            self._run(lambda: self.client.get_llm(), self._show)

    def _run(self, call, done) -> None:
        def failed(error):
            self.status.setText(getattr(error, "message", None) or str(error))
            self.apply_button.setEnabled(bool(self._providers))
            self.load_button.setEnabled(True)
            if not self._providers:
                self.status.setText(f"The providers come from the server, which did not answer. Start the "
                                    f"backend service, then press Reload.\n{self.status.text()}")

        self._bg.run(lambda emit, cancel: call(), on_done=done, on_error=failed)

    def _show(self, info) -> None:
        self.keys_file = getattr(info, "keys_file", "")
        self._providers = {p.name: p for p in info.providers}
        self.provider.blockSignals(True)
        self.provider.clear()
        self.provider.addItems(list(self._providers))
        self.provider.setCurrentText(info.provider)
        self.provider.blockSignals(False)
        self._chosen = (info.provider, info.model)
        self._on_provider(info.provider)
        self.model.setEditText(info.model)
        self._offer_levels(getattr(info, "reasoning_level", None))
        p = self._providers.get(info.provider)
        seeing = getattr(info, "vision_model", "")
        if seeing and seeing not in (info.model, getattr(p, "default_vision_model", "")):
            self.vision.setEditText(seeing)
        note = f"In use: {info.provider} / {info.model}"
        if info.env_override:
            note += f"\n{', '.join(info.env_override)} is set on the server and wins again after it restarts."
        self.status.setText(note)

    def _on_provider(self, name: str) -> None:
        p = self._providers.get(name)
        if p is None:
            return
        self.model.clear()
        self.model.addItem(p.default_model)
        self.table.set_models([])
        self.vision.clear()
        self.vision.addItem("")
        self.vision.lineEdit().setPlaceholderText(
            f"Default: {getattr(p, 'default_vision_model', '') or 'the model above'}")
        self._show_key(p)
        self.apply_button.setEnabled(p.key_set)
        self.load_button.setEnabled(True)
        if p.key_set:
            self._load_models()                      # fill the dropdown without being asked

    def set_note(self, text: str) -> None:
        self.note.setText(text)
        self.note.setVisible(bool(text))
        if text and self.key_editor.isVisible():
            self.key_input.setFocus()

    def _show_key(self, p) -> None:
        """What the row says of the provider's key, and whether it can be given here."""
        source = getattr(p, "key_source", "")
        if not p.key_env:
            text = "Not needed"
        elif not self.local:
            text = f"{p.key_env} is set on the server" if p.key_set else f"Missing: {p.key_env} must be set on the server's computer"
        elif source == "environment":
            text = f"{p.key_env} is set in the environment, which wins over a key saved here"
        elif source == "app":
            text = f"Saved in {self.keys_file}. Paste another to replace it."
        elif p.key_set:
            text = f"{p.key_env} comes from a .env file. A key saved here is used instead."
        else:
            text = f"Missing. Paste your {p.name} key: it is kept on this computer only, in {self.keys_file or 'your .env'}."
        self.key.setText(text)
        editable = bool(self.local and p.key_env and self.keys_file and source != "environment")
        self.key_editor.setVisible(editable)
        self.key_remove.setVisible(source == "app")

    def _save_key(self, value: Optional[str]) -> None:
        """Write the key into the service's keys file (never through the service), then have the service read it again."""
        p = self._providers.get(self.provider.currentText())
        if p is None or not p.key_env or not self.keys_file:
            return
        if value is not None and not value.strip():
            self.status.setText("Paste the key first.")
            return
        try:
            save_key(Path(self.keys_file), p.key_env, value)
        except (KeyNotSaved, OSError) as e:
            self.status.setText(f"The key was not saved: {e}")
            return
        self.key_input.clear()
        self.status.setText("Saved. The server is taking it...")
        name = p.name

        def done(info):
            self._show(info)
            self.provider.setCurrentText(name)
            now = self._providers.get(name)
            if value is None:
                self.status.setText("The key was removed.")
            elif now is not None and now.key_set:
                self.status.setText("The key is saved. Test and apply sends one very short request to check that it works.")
            else:
                self.status.setText(f"The key is saved, but the server does not see it (is {p.key_env} set to something else there?).")

        self._run(lambda: self.client.reload_keys(), done)

    def _offer_levels(self, chosen: Optional[str] = None) -> None:
        """The reasoning levels the chosen model takes, keeping the choice if it is one of them."""
        chosen = chosen or self.reasoning.currentData()
        listed = self._prices.get(self.provider.currentText(), {}).get(self.model.currentText().strip())
        levels = getattr(listed, "reasoning_levels", None)
        if levels is None:                               # not known: offer them all; "Test and apply" finds out
            levels = LEVELS
        self.reasoning.clear()
        self.reasoning.addItem("The model's own way" if levels else "This model does not reason", None)
        for level in levels:
            self.reasoning.addItem(level.capitalize(), level)
        if listed is None and chosen and chosen not in levels:
            self.reasoning.addItem(chosen.capitalize(), chosen)
        self.reasoning.setCurrentIndex(max(0, self.reasoning.findData(chosen)))
        self.reasoning.setEnabled(bool(levels))

    def _cost(self, provider: str, model: str) -> str:
        m = self._prices.get(provider, {}).get(model)
        if m is None or m.input_price is None or m.output_price is None:
            return ""
        return f"  ({price(m.input_price)} in, {price(m.output_price)} out for a million tokens)"

    def _load_models(self) -> None:
        name = self.provider.currentText()
        self.status.setText("Getting the list of models...")

        def done(models):
            if name != self.provider.currentText():          # another provider was picked meanwhile
                return
            self.table.set_models(models)
            self._prices[name] = {m.id: m for m in models}
            if not models:
                self.status.setText("This provider has no list to fetch. Type the model name.")
                return
            current, level = self.model.currentText(), self.reasoning.currentData()
            if self._chosen[0] == name:
                current = self._chosen[1]
            self.model.clear()
            self.model.addItems([m.id for m in models])
            self.model.setEditText(current)
            self._offer_levels(level)
            seeing = self.vision.currentText()
            self.vision.clear()
            self.vision.addItems(["", *(m.id for m in models if m.vision is not False)])
            self.vision.setEditText(seeing)
            self.status.setText(f"In use: {' / '.join(self._chosen)}{self._cost(*self._chosen)}\n"
                                f"{len(models)} models listed. Pick one, then Test and apply.")

        self._run(lambda: self.client.llm_models(name), done)

    def _apply(self) -> None:
        name, model = self.provider.currentText(), self.model.currentText().strip()
        seeing = self.vision.currentText().strip()
        extra = {"vision_model": seeing} if seeing else {}
        if self.reasoning.currentData():
            extra["reasoning_level"] = self.reasoning.currentData()
        self.status.setText("Testing the model...")
        self.apply_button.setEnabled(False)

        def done(info):
            self._show(info)
            self.status.setText("The model answered. " + self.status.text())

        self._run(lambda: self.client.set_llm(name, model or None, **extra), done)


class SettingsWindow(QDialog):
    def __init__(self, config: UIConfig, theme_manager, parent=None, client=None):
        super().__init__(parent)
        self.config, self.theme_manager = config, theme_manager
        self.setWindowTitle("Settings")
        self.setMinimumSize(520, 420)
        self.resize(900, 720)
        c = config

        self.theme = QComboBox()
        self.theme.setIconSize(QSize(28, 20))
        names = theme_manager.get_theme_names()
        for name in [*names, *({c.theme.name} - set(names))]:
            self.theme.addItem(swatch(name), LABELS.get(name, name), name)
        self.theme.setCurrentIndex(self.theme.findData(c.theme.name))
        self._look_before = c.theme.name, c.theme.font_size
        self.font_size = _spin(6, 32, c.theme.font_size)
        self.sidebar_visible = QCheckBox("Show the tutor sidebar at start-up")
        self.sidebar_visible.setChecked(c.sidebar.visible)
        self.default_zoom = _spin(0.25, 5.0, c.documents.default_zoom, QDoubleSpinBox, setSingleStep=0.1)
        self.max_recent = _spin(0, 100, c.documents.max_recent_files)
        self.live_viewers = _spin(1, 20, c.documents.live_viewers)
        self.live_viewers.setToolTip("Other open documents are put away to save memory, and open again where you were")
        self.hover = QCheckBox("Show definitions when the pointer rests on a term")
        self.hover.setToolTip("For documents with a knowledge graph. Hold Alt to see which terms on the page have one.")
        self.hover.setChecked(c.reading.hover_definitions)
        self.open_last = QCheckBox("Reopen the documents that were open")
        self.open_last.setChecked(c.startup.open_last_docs)

        self.news = QComboBox()
        for name, every in (("Once a week", "week"), ("Twice a week", "half"), ("Off", "off")):
            self.news.addItem(name, every)
        self.news.setCurrentIndex(max(0, self.news.findData(c.news.every)) if c.news.every else self.news.findData("off"))      # (YAML reads off as no)
        self.news.setToolTip("A short page behind the bell. For it, the days are sent to Hugging Face and the search words of your areas to arXiv;\n"
                             "the summary is one request to the language model.")

        self.language = LanguageBox()
        self.language.set_language(c.explanation.language)

        self.time_zone = QComboBox()
        self.time_zone.addItem(f"The computer's ({clock.computer_zone()})", clock.AUTO)
        for name in clock.zones():
            self.time_zone.addItem(f"{name.replace('_', ' ')} ({clock.offset(name)})", name)
        if self.time_zone.findData(c.time.zone) < 0 and clock.is_zone(c.time.zone):
            self.time_zone.addItem(c.time.zone, c.time.zone)
        self.time_zone.setCurrentIndex(max(0, self.time_zone.findData(c.time.zone)))
        self.time_zone.setEditable(True)                 # hundreds of them: type a part of the name
        self.time_zone.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self.time_zone.completer().setFilterMode(Qt.MatchFlag.MatchContains)
        self.time_zone.completer().setCompletionMode(QCompleter.CompletionMode.PopupCompletion)
        self.time_zone.lineEdit().editingFinished.connect(
            lambda: self.time_zone.setEditText(self.time_zone.itemText(self.time_zone.currentIndex())))      # never half a name
        self.time_zone.setToolTip("Every time in the app is shown in this time zone. Type a city to find it.")

        self.voice_enabled = QCheckBox("Enable voice input")
        self.voice_enabled.setChecked(c.voice.enabled)
        self.microphone = QComboBox()
        self.microphone.addItem("Automatic (follows a Bluetooth headset)", "auto")
        self.microphone.addItem("The system's choice", "default")
        for device in microphones():
            self.microphone.addItem(device.name, device.id)
        if self.microphone.findData(c.voice.input_device) < 0:
            self.microphone.addItem("The one chosen before (not connected)", c.voice.input_device)
        self.microphone.setCurrentIndex(self.microphone.findData(c.voice.input_device))
        info = (lambda: client.speech_info()) if client is not None else None
        self.stt_where = WhereBox("input", c.voice.input_where, "On this computer (Whisper)", info)
        self.tts_where = WhereBox("output", c.voice.output_where, "On this computer (the voice chosen below)", info)
        self.whisper = QComboBox()
        self.whisper.addItems(sorted({"tiny", "base", "small", "medium", c.voice.whisper_model}))
        self.whisper.setCurrentText(c.voice.whisper_model)
        self.moonshine_pack = self._pack_offer("moonshine", "moonshine_voice")    # the program without Python (D28); takes packs up
        self.kokoro_pack = self._pack_offer("kokoro", "kokoro_onnx")
        self.stt_engine = QComboBox()                    # Moonshine hears only English; the model names are each engine's own sizes
        self.stt_engine.addItem("Whisper (any language)", "whisper")
        if importlib.util.find_spec("moonshine_voice") is not None or c.voice.input_engine == "moonshine":
            for size in MOONSHINE_SIZES:
                self.stt_engine.addItem(f"Moonshine {size} (English only, less work; Whisper for other languages)", f"moonshine:{size}")
        chosen = f"moonshine:{c.voice.moonshine_model}" if c.voice.input_engine == "moonshine" else "whisper"
        self.stt_engine.setCurrentIndex(max(0, self.stt_engine.findData(chosen)))
        self.whisper_pack = self._pack_offer("whisper", "faster_whisper")      # the program without Python (D26 X8)
        self.preload = QCheckBox("Load the speech model at start-up")
        self.preload.setChecked(c.voice.preload_model)
        self.idle_unload = _spin(0, 86400, int(c.voice.model_idle_unload_s))
        self.idle_unload.setSuffix(" s  (0 = keep it)")
        self.tts_enabled = QCheckBox("Read answers aloud")
        self.tts_enabled.setChecked(c.voice.output_enabled)
        self.tts_rate = _spin(50, 400, c.voice.output_rate)
        self.tts_volume = _spin(0.0, 1.0, c.voice.output_volume, QDoubleSpinBox, setSingleStep=0.1)
        chosen = {"system": "system:", "kokoro": f"kokoro:{c.voice.kokoro_voice}"}.get(c.voice.output_engine, f"piper:{c.voice.piper_voice}")
        self.tts_voice = VoicePicker(c.voice.piper_voices_dir, chosen,
                                     speak=sample_speaker(c.voice.piper_voices_dir, self.tts_rate.value, self.tts_volume.value),
                                     measure=kokoro_speed(c.voice.piper_voices_dir))
        self.tts_voice.setToolTip(f"Voices are kept in {c.voice.piper_voices_dir}; other Piper voices put there by hand appear too")

        self.graph_mode = QComboBox()
        for value, text in (("always", "Always build it"), ("ask", "Ask me for each new file"), ("never", "Never build it")):
            self.graph_mode.addItem(text, value)
        self.graph_mode.setCurrentIndex(max(0, self.graph_mode.findData(c.knowledge.build_graph)))
        self.index_mode = QComboBox()
        for value, text in (("ask", "Ask me for each new document"), ("as_read", "A few pages at a time, as I read"),
                            ("interactive", "Interactive: unlock a PDF page by page"), ("all", "The whole document at once")):
            self.index_mode.addItem(text, value)
        self.index_mode.setCurrentIndex(max(0, self.index_mode.findData(c.indexing.mode)))
        self.search_where = WhereBox("search", "local", "On this computer (all-MiniLM-L6-v2)",
                                     (lambda: client.embeddings()) if client is not None else None,
                                     title="Searching documents", question=embedding_question,
                                     apply=(lambda target: client.set_embeddings(target)) if client is not None else None)
        if client is not None:                             # the service knows what it uses now
            self.search_where.setEnabled(False)

            row = self.search_where

            def known(info) -> None:
                if isValid(row):                           # the window may be gone by now
                    row._settle(info.where)
                    row.setEnabled(True)

            row._bg.run(lambda emit, cancel: client.embeddings(), on_done=known,
                        on_error=lambda e: isValid(row) and row.setEnabled(True))
        self.ocr_pack = QWidget()                        # the offer of the local OCR pack, in the program without Python (D26 X8)
        QVBoxLayout(self.ocr_pack).setContentsMargins(0, 0, 0, 0)
        self.ocr_pack.hide()
        self.ocr_where = WhereBox("ocr", "local", "On this computer (RapidOCR)",
                                  (lambda: client.ocr()) if client is not None else None,
                                  title="Text of scanned pages", question=ocr_question,
                                  apply=(lambda target: client.set_ocr(target)) if client is not None else None)
        if client is not None:
            known_ocr = self.ocr_where
            known_ocr.setEnabled(False)
            known_ocr._bg.run(lambda emit, cancel: client.ocr(),
                              on_done=lambda info: isValid(known_ocr) and (known_ocr._settle(info.where), known_ocr.setEnabled(True),
                                                                           self._offer_ocr_pack(info)),
                              on_error=lambda e: isValid(known_ocr) and known_ocr.setEnabled(True))
        self.pages_step = QSpinBox()
        self.pages_step.setRange(1, 500)
        self.pages_step.setValue(c.indexing.pages_step)
        note = QLabel("The knowledge graph maps the concepts in a document. It powers explanations pitched to what you know,\n"
                      "quizzes, and tracking of what you have learned. Without it you can still read the document and ask\n"
                      "questions. Building takes minutes and uses the language model.\n\n"
                      "A single file can be changed too: choose \"Ask\" to decide per file when you open it, or use\n"
                      "Library > Build knowledge graph to add one later. (The server can also switch graphs off for\n"
                      "everyone: knowledge_graph.enabled in backend_config.yaml.)")
        note.setWordWrap(True)

        self.server_url = QLineEdit(c.server.url)
        self.protocol = QComboBox()
        self.protocol.addItems(["rest", "rpc"])
        self.protocol.setCurrentText(c.server.protocol)
        self.timeout = _spin(1, 3600, int(c.server.timeout_s))
        self.user_id = QLineEdit(c.server.user_id)
        self.user_id.setPlaceholderText("empty = the server's default user")

        tabs = self.tabs = QTabWidget()
        self.model_page: Optional[ModelPage] = None
        tabs.addTab(_page(("Theme", self.theme), ("Font size", self.font_size), ("Language of the answers", self.language), ("Time zone", self.time_zone), ("News of my field", self.news), ("", self.sidebar_visible),
                          ("Default zoom", self.default_zoom), ("Recent files", self.max_recent), ("Documents kept in memory", self.live_viewers), ("", self.open_last)), "General")
        tabs.addTab(_page(("", self.voice_enabled), ("Microphone", self.microphone), ("Speech to text", self.stt_where),
                          ("Listening engine", self.stt_engine), ("", self.moonshine_pack), ("Whisper model", self.whisper), ("", self.whisper_pack), ("", self.preload),
                          ("Unload when idle", self.idle_unload), ("", self.tts_enabled), ("Reading aloud", self.tts_where),
                          ("Speaking voice", self.tts_voice), ("", self.kokoro_pack), ("Speech rate", self.tts_rate), ("Volume", self.tts_volume)), "Voice")
        tabs.addTab(_page(("Process PDFs and slides", self.index_mode), ("Pages at a time", self.pages_step),
                          ("Knowledge graph", self.graph_mode), ("Searching documents", self.search_where),
                          ("Text of scanned pages", self.ocr_where), ("", self.ocr_pack), ("", note)), "Learning")
        tabs.addTab(_page(("Server URL", self.server_url), ("Protocol", self.protocol), ("Timeout (s)", self.timeout),
                          ("User id", self.user_id),
                          ("", QLabel("The language model is under the Model tab. Other server settings are in\n"
                                      "backend_config.yaml or DOC_EXPLAINER_* variables.\n"
                                      "Server changes apply after restarting the UI."))), "Server")
        if client is not None:
            self.model_page = ModelPage(client, local=can_start(c.server.url))
            for page, name in ((self.model_page, "Model"), (UsagePage(client), "Usage")):
                scroll = QScrollArea()                   # a low window scrolls; it must not squeeze the buttons flat
                scroll.setWidgetResizable(True)
                scroll.setWidget(page)
                for w in (scroll.viewport(), scroll.widget()):
                    w.setAutoFillBackground(False)       # (or it is grey on every theme)
                tabs.addTab(scroll, name)
                if page is self.model_page:
                    self._model_tab = scroll
        buttons = QHBoxLayout()
        buttons.addStretch()
        for text, slot in (("Reset to defaults", self._reset), ("Cancel", self.reject), ("Save", self._save)):
            b = QPushButton(text)
            if slot != self._save:
                plain(b)
            b.clicked.connect(slot)
            buttons.addWidget(b)
        lay_out(self, "Settings", [(tabs, 1), buttons])            # the band's Close is Cancel
        self.theme.currentIndexChanged.connect(lambda _: self.theme_manager.set_theme(self.theme.currentData()))       # live preview
        self.font_size.editingFinished.connect(lambda: self._show_font_size(self.font_size.value()))
        self.accepted.connect(lambda: self._show_font_size(self.config.theme.font_size))
        self.rejected.connect(self._look_as_before)

    def _show_font_size(self, points: int) -> None:
        change = getattr(self.theme_manager, "set_font_size", None)
        if change:
            change(points)

    def _look_as_before(self) -> None:
        """Cancel: the theme and the font size were only tried."""
        name, points = self._look_before
        self.theme_manager.set_theme(name)
        self._show_font_size(points)

    def _collect(self) -> None:
        c = self.config
        c.theme.name, c.theme.font_size = self.theme.currentData(), self.font_size.value()
        c.sidebar.visible = self.sidebar_visible.isChecked()
        c.documents.default_zoom, c.documents.max_recent_files = self.default_zoom.value(), self.max_recent.value()
        c.documents.live_viewers = self.live_viewers.value()
        c.time.zone = self.time_zone.currentData()
        c.explanation.language = self.language.setting()
        c.news.every = self.news.currentData()
        c.reading.hover_definitions = self.hover.isChecked()
        c.startup.open_last_docs = self.open_last.isChecked()
        c.voice.enabled, c.voice.whisper_model = self.voice_enabled.isChecked(), self.whisper.currentText()
        c.voice.preload_model, c.voice.model_idle_unload_s = self.preload.isChecked(), float(self.idle_unload.value())
        c.voice.output_enabled, c.voice.output_rate = self.tts_enabled.isChecked(), self.tts_rate.value()
        c.voice.output_volume = self.tts_volume.value()
        c.voice.input_device = self.microphone.currentData()
        engine = self.stt_engine.currentData() or "whisper"
        c.voice.input_engine = engine.split(":")[0]
        if engine.startswith("moonshine:"):
            c.voice.moonshine_model = engine.split(":", 1)[1]
        c.voice.input_where, c.voice.output_where = self.stt_where.where(), self.tts_where.where()
        voice = self.tts_voice.chosen()
        if voice.engine in ("system", "kokoro") or c.voice.output_engine in ("system", "kokoro"):   # ("auto" in the file stays)
            c.voice.output_engine = voice.engine
        if voice.engine == "piper":
            c.voice.piper_voice = voice.name
        elif voice.engine == "kokoro":
            c.voice.kokoro_voice = voice.name
        c.knowledge.build_graph = self.graph_mode.currentData()
        c.indexing.mode, c.indexing.pages_step = self.index_mode.currentData(), self.pages_step.value()
        c.server.url, c.server.protocol = self.server_url.text().strip(), self.protocol.currentText()
        c.server.timeout_s, c.server.user_id = float(self.timeout.value()), self.user_id.text().strip()

    def _pack_offer(self, name: str, package: str) -> QWidget:
        """The download of a pack this process needs, when the program was built with it and it is not here yet; hidden otherwise."""
        from ..utils import web_pack
        from ..widgets.common.web_pack_bar import WebPackBar
        holder = QWidget()
        QVBoxLayout(holder).setContentsMargins(0, 0, 0, 0)
        pack = web_pack.packs().get(name)
        web_pack.take_up()
        if pack is not None and importlib.util.find_spec(package) is None:
            holder.layout().addWidget(WebPackBar(pack, holder, addons=self.config.addons.location))
        else:
            holder.hide()
        return holder

    def _offer_ocr_pack(self, info) -> None:
        from ..utils import web_pack
        from ..widgets.common.web_pack_bar import WebPackBar
        pack = web_pack.packs().get("ocr")
        if pack is None or getattr(info, "local_ready", True) or not isValid(self.ocr_pack) or self.ocr_pack.layout().count():
            return
        self.ocr_pack.layout().addWidget(WebPackBar(pack, self.ocr_pack, addons=self.config.addons.location))
        self.ocr_pack.show()

    def done(self, result: int) -> None:
        """However the window closes, a voice still downloading stops and leaves nothing behind."""
        self.tts_voice.close_down()
        super().done(result)

    def show_model(self, note: str = "") -> None:
        """Open the Model tab, with ``note`` above the providers (what is missing, D29)."""
        if self.model_page is None:
            return
        self.tabs.setCurrentWidget(self._model_tab)
        self.model_page.set_note(note)

    def _save(self) -> None:
        self._collect()
        try:
            self.config.save()
        except OSError as e:
            QMessageBox.warning(self, "Settings", f"Could not save the settings: {e}")
            return
        self.accept()

    def _reset(self) -> None:
        if QMessageBox.question(self, "Reset settings", "Reset all UI settings to their defaults?") != QMessageBox.StandardButton.Yes:
            return
        fresh = UIConfig()
        for name in UIConfig.__dataclass_fields__:
            setattr(self.config, name, getattr(fresh, name))
        try:
            self.config.save()
        except OSError:
            pass
        self.accept()
