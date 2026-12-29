
import logging
import queue
import tempfile
import threading

import speech_recognition as sr
from PySide6.QtWidgets import QPushButton, QVBoxLayout, QLabel
from PySide6.QtCore import Signal, QThread, Qt, QTimer

from ..base.base_widget import BaseWidget
from ...utils.audio_noise import silence_audio_library_noise
from .audio_devices import choose_microphone, open_microphone
from .speech_filter import MIN_VOICED, spoken_text, voiced_seconds
from .speech_model import ModelLoadError, download_note, get_model_cache, moonshine_choice, pick_device  # noqa: F401  (pick_device re-exported)
from ...styles.icons import ALERT, icon

logger = logging.getLogger(__name__)

# Must run before PyAudio/PortAudio opens a device: it is what prints the ALSA/JACK noise.
silence_audio_library_noise()


def audio_stats(audio) -> tuple:
    """(seconds, rms, peak) of a speech_recognition AudioData (16-bit samples).

    rms/peak are on a 0..32767 scale: a few dozen means a silent or muted microphone, a few
    hundred to thousands is normal speech.
    """
    seconds = len(audio.frame_data) / (audio.sample_rate * audio.sample_width)
    try:
        import numpy as np
        samples = np.frombuffer(audio.frame_data, dtype=np.int16).astype(np.float64)
        rms, peak = float(np.sqrt(np.mean(samples ** 2))), float(np.max(np.abs(samples)))
    except Exception:
        rms = peak = float("nan")
    return seconds, rms, peak


class ListeningThread(QThread):
    """Listens on the microphone and turns speech into text with the shared Whisper model.

    Capturing and transcribing are separate, so nothing you say is lost:

    * the microphone opens at once, while the model may still be loading (``cache.start_loading``
      returns immediately, and is a no-op when the model is already resident);
    * every phrase goes into a queue; a transcriber thread works through it as soon as the model is
      ready, in order, while the microphone keeps listening;
    * stopping ends the capture within about a second. Phrases already spoken are still
      transcribed and delivered afterwards.
    """

    text_recognized = Signal(str)
    error_occurred = Signal(str)
    listening_started = Signal()   # the microphone is open and audio is being captured
    notice = Signal(str)           # something the user can fix (e.g. the microphone is far too loud)
    no_words = Signal()            # something was loud enough to record, but it was not speech
    model_state = Signal(str)      # "loading" while the model is not yet usable, then "ready"

    NOISY_THRESHOLD = 1200         # calibrated ambient level above this: input gain is too high
    MAX_PENDING = 20               # phrases waiting for the model; the oldest is dropped beyond this

    def __init__(self, model_name="base", cache=None):
        super().__init__()

        self.recognizer = sr.Recognizer()
        self.is_listening = False
        self.model_name = model_name
        self.device = None             # an audio_devices.Device; None = the system's microphone
        self._cache = cache or get_model_cache()

        logger.info("ListeningThread initialized with Whisper model=%s", model_name)

    # ------------------------------------------------------------------ capture (this QThread)
    def run(self):
        """Capture phrases until stopped."""
        self.is_listening = True
        pending: "queue.Queue" = queue.Queue()
        worker = None

        try:
            self._cache.start_loading(self.model_name)  # instant if resident; background otherwise
            self.model_state.emit("ready" if self._cache.is_ready(self.model_name) else "loading")

            with self._cache.session():  # the microphone being on counts as activity: no idle unload
                worker = threading.Thread(target=self._transcribe_loop, args=(pending,),
                                          name="doc-explainer-transcribe", daemon=True)
                worker.start()

                logger.info("Initializing microphone...")
                with open_microphone(self.device) as source:
                    logger.info("Microphone initialized (%s, sample_rate=%s, chunk_size=%s)",
                                self.device.name if self.device else "system default", source.SAMPLE_RATE, source.CHUNK)
                    self.recognizer.adjust_for_ambient_noise(source, duration=0.5)
                    logger.info("Ambient noise calibration complete (energy_threshold=%s)",
                                self.recognizer.energy_threshold)

                    if self.recognizer.energy_threshold > self.NOISY_THRESHOLD:
                        logger.warning("Background level is very high (energy_threshold=%.0f): the microphone input "
                                       "gain is probably too high, so speech is hard to tell from noise",
                                       self.recognizer.energy_threshold)
                        self.notice.emit("Microphone is very loud/noisy: lower the input volume in system sound settings")
                    self.listening_started.emit()
                    logger.info("Voice listening loop started")

                    while self.is_listening:
                        try:
                            audio = self.recognizer.listen(source, timeout=1, phrase_time_limit=5)
                        except sr.WaitTimeoutError:
                            continue
                        seconds, rms, peak = audio_stats(audio)
                        logger.info("Audio captured (duration=%.2fs, level rms=%.0f peak=%.0f)",
                                    seconds, rms, peak)
                        voiced = voiced_seconds(audio.frame_data, audio.sample_rate)
                        if voiced < MIN_VOICED:         # typing, a knock, breathing: never sent to the model
                            logger.info("Ignored a noise (%.2fs of voice in it)", voiced)
                            self.no_words.emit()
                            continue
                        self._enqueue(pending, audio)

        except Exception as e:
            logger.exception("Voice input initialization failed")
            self.error_occurred.emit(f"Microphone error: {e}")

        finally:
            self.is_listening = False
            pending.put(None)  # after the phrases already captured: let the transcriber finish them
            logger.info("ListeningThread stopped capturing")

    def _enqueue(self, pending: "queue.Queue", audio) -> None:
        while pending.qsize() >= self.MAX_PENDING:
            try:
                pending.get_nowait()
                logger.warning("Speech model is still not ready; dropped the oldest waiting phrase")
            except queue.Empty:
                break
        pending.put(audio)

    # ------------------------------------------------------------------ transcription (own thread)
    def _transcribe_loop(self, pending: "queue.Queue") -> None:
        try:
            self._cache.wait_ready(self.model_name)  # capture keeps going meanwhile
        except ModelLoadError as e:
            logger.error("%s", e)
            self.error_occurred.emit(str(e))
            self.is_listening = False
            return
        self.model_state.emit("ready")

        while True:
            audio = pending.get()
            if audio is None:
                return
            try:
                with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as f:
                    f.write(audio.get_wav_data())
                    f.flush()
                    with self._cache.use(self.model_name) as model:
                        result = model.transcribe(f.name, fp16=False, condition_on_previous_text=False)
                text = spoken_text(result)
                if text:
                    logger.info("Speech recognized: %s", text)
                    self.text_recognized.emit(text)
                else:
                    logger.info("Whisper heard no speech in that clip "
                                "(if the level above is very low, check the microphone)")
                    self.no_words.emit()
            except ModelLoadError as e:
                logger.error("%s", e)
                self.error_occurred.emit(str(e))
            except Exception:
                logger.exception("Error during speech recognition")
                self.error_occurred.emit("Speech recognition error")

    def stop(self):
        """Stop capturing. Returns at once; already-captured phrases are still transcribed."""
        logger.info("Stopping ListeningThread")
        self.is_listening = False


class VoiceInput(BaseWidget):
    """Voice input widget."""

    voice_text = Signal(str)
    recording_changed = Signal(bool)     # the microphone was switched on or off (also when it failed)
    status_changed = Signal(str)         # what the microphone is doing, for whoever shows it

    def __init__(self, parent=None, signals=None, voice_config=None, transcribe=None, answer_language=None):
        """``transcribe(wav, language)``: the service's speech to text (``client.transcribe``), used when ``voice.input_where`` is
        online; the Whisper model on this computer is then never loaded. ``answer_language()``: the language answers are asked in
        (Moonshine hears only English)."""
        self._online = transcribe
        self._answer_language = answer_language or (lambda: "document")
        self._note = ""                      # why Whisper listens although Moonshine was chosen
        self._voice_config = voice_config
        self.listening_thread = None
        self.is_recording = False
        self._microphone = None
        self._mic_ready = False
        self._model_ready = False
        self._finishing = []  # stopped threads that are still delivering the last phrases
        super().__init__(parent, signals)

        cache = get_model_cache()
        if voice_config is not None:
            cache.configure(idle_unload_s=voice_config.model_idle_unload_s)
            if voice_config.preload_model and voice_config.input_where != "online":  # load now: even the first use is instant
                cache.start_loading(self._model_name())

        logger.info("VoiceInput widget initialized")

    def _is_online(self) -> bool:
        return bool(self._voice_config and self._voice_config.input_where == "online")

    def _models(self):
        if not self._is_online():
            return None                                  # the shared Whisper cache
        if self._online is None:
            raise RuntimeError("Speech to text online needs the service; it is not connected.")
        from .online_speech import OnlineModels
        return OnlineModels(self._online)

    def _model_name(self) -> str:
        if self._voice_config is None:
            return "base"
        name, self._note = moonshine_choice(self._voice_config, self._answer_language())
        return name

    def _setup_ui(self):
        """Setup voice input UI."""
        layout = QVBoxLayout()
        self.status_label = QLabel("Click to start voice input")
        self.status_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.status_label.setStyleSheet("font-size: 9pt;")
        self.status_label.setProperty("muted", True)
        layout.addWidget(self.status_label)

        self.record_button = QPushButton(icon("mic"), "Start Listening")
        self.record_button.clicked.connect(self.toggle_listening)
        layout.addWidget(self.record_button)
        self.setLayout(layout)

    def _connect_signals(self):
        """Connect signals."""
        if self.signals:
            self.voice_text.connect(self.signals.voice_input_received)

    def toggle_listening(self):
        """Toggle voice input listening."""
        logger.info("Voice input toggle requested (currently_recording=%s)", self.is_recording)
        if not self.is_recording:
            self.start_listening()
        else:
            self.stop_listening()

    # ------------------------------------------------------------------ status
    def _set_status(self, text: str, tone: str = "") -> None:
        self.status_label.setText(text)
        self.status_label.setProperty("muted", not tone)
        self.status_label.setProperty("tone", tone)
        self.status_label.style().unpolish(self.status_label)       # (a changed property is not looked at by itself)
        self.status_label.style().polish(self.status_label)
        self.status_changed.emit(text)

    def _refresh_status(self) -> None:
        """Say "Listening" only once audio is really being captured."""
        if not self.is_recording:
            return
        if not self._mic_ready:
            self._set_status("Starting microphone...", "warn")
        elif not self._model_ready:
            fetching = "" if self._is_online() else download_note(self._model_name())
            self._set_status(f"{self._listening()} ({fetching or 'loading the speech model'}; what you say is kept)", "good")
        else:
            self._set_status(self._listening(), "good")

    def _listening(self) -> str:
        said = f"Listening with {self._microphone.name}..." if self._microphone else "Listening..."
        return f"{said} {self._note}" if self._note else said

    def _on_no_words(self):
        """Say so instead of staying silent: usually it is the wrong microphone."""
        if self.is_recording:
            self._set_status(f"I hear sound but no words. {self._listening()} Another microphone: Settings > Voice", "warn")

    def _on_listening_started(self):
        self._mic_ready = True
        self._refresh_status()

    def _on_model_state(self, state: str):
        self._model_ready = state == "ready"
        self._refresh_status()

    # ------------------------------------------------------------------ start / stop
    def start_listening(self):
        """Start voice input."""
        if self.is_recording:
            logger.warning("start_listening called while already recording")
            return

        logger.info("Starting voice input")
        try:
            models = self._models()
            thread = ListeningThread(self._model_name(), cache=models)
            thread.device = self._microphone = choose_microphone(self._voice_config.input_device if self._voice_config else "auto")
            thread.no_words.connect(self._on_no_words)
            thread.text_recognized.connect(self._on_text_recognized)
            thread.error_occurred.connect(self._on_error)
            thread.listening_started.connect(self._on_listening_started)
            thread.model_state.connect(self._on_model_state)
            thread.notice.connect(lambda text: self._set_status(text, "warn"))
            thread.finished.connect(self._prune_finished)

            self.listening_thread = thread
            self.is_recording = True
            self._mic_ready = False
            self._model_ready = (models or get_model_cache()).is_ready(self._model_name())
            self.record_button.setText("Stop Listening")
            self.record_button.setIcon(icon("stop", ALERT))
            self._refresh_status()  # "Starting microphone..." until the thread says it is capturing
            thread.start()
            self.recording_changed.emit(True)
        except Exception:
            logger.exception("Failed to start voice input")
            self.is_recording = False
            self.listening_thread = None
            self.recording_changed.emit(False)
            self._on_error("Failed to start voice input")

    def stop_listening(self):
        """Stop voice input. Never blocks the UI: the thread ends on its own within about a second."""
        logger.info("Stopping voice input")
        thread, self.listening_thread = self.listening_thread, None
        if thread:
            thread.stop()
            self._finishing.append(thread)  # keep it alive until it has finished

        self.is_recording = False
        self._mic_ready = False
        self.record_button.setText("Start Listening")
        self.record_button.setIcon(icon("mic"))
        self._set_status("Click to start voice input")
        self.recording_changed.emit(False)

    def _prune_finished(self):
        self._finishing = [t for t in self._finishing if not t.isFinished()]

    def _on_text_recognized(self, text: str):
        """Handle recognized text."""
        logger.info("Voice text received: %s", text)
        self._refresh_status()              # no longer "no words"
        self.voice_text.emit(text)
        self.status_label.setText(f"Recognized: {text[:30]}...")

    def _on_error(self, error: str):
        """Handle error."""
        logger.error("Voice input error: %s", error)
        if self.is_recording:
            self.stop_listening()          # a broken microphone: switch it off so the button shows the truth
        self._set_status(f"Error: {error}", "bad")
        QTimer.singleShot(3000, self._reset_status)

    def _reset_status(self):
        """Reset status label."""
        if not self.is_recording:
            self._set_status("Click to start voice input")
