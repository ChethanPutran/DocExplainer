"""The conversation with a collection or the library: what ``WindowManager`` does for one document (docs/design/d11-ask-across-documents.md)."""
from __future__ import annotations

import threading
from typing import Any, Callable, Dict, Optional, Sequence

from PySide6.QtWidgets import QWidget

from ..utils import clock
from ..utils.background import Cancelled
from ..widgets.voice.piper_engine import voice_for
from ..windows.ask_window import AskWindow, CoverageDialog, PassageDialog


class LibraryChat:
    def __init__(self, wm: Any):
        self._wm, self._bg, self.client = wm, wm._bg, wm.client
        parent = wm.main_window if isinstance(wm.main_window, QWidget) else None
        self.window = window = AskWindow(parent, getattr(wm.main_window, "speaker", None))
        self._sessions: Dict[str, str] = {}                 # collection id ("" = library) -> the conversation in use
        self._stop: Optional[threading.Event] = None        # there while an answer is written
        self._load, self._to_show = 0, False                # the newest loading; whether one that puts a conversation on screen is still due
        self._going_to = ""                                 # a message or note to go to once its conversation is on screen
        panel = self.panel = window.panel
        panel.set_level(wm.config.explanation.level)
        window.scope_changed.connect(lambda: self.load())
        window.documents_requested.connect(self._choose_documents)
        window.export_requested.connect(self._export)
        window.finished.connect(lambda _: self._closed())
        panel.send_requested.connect(self.ask)
        panel.stop_requested.connect(self.stop)
        panel.background_changed.connect(wm.save_background)
        panel.set_language(wm.config.explanation.language)
        panel.language_chosen.connect(wm.save_language)
        panel.voice_for = lambda language: voice_for(wm.config.voice, language)
        panel.citation_clicked.connect(self.show_passage)
        panel.coverage_clicked.connect(self._show_coverage)
        panel.session_selected.connect(self._select)
        panel.new_session_requested.connect(self._new_session)
        panel.rename_session_requested.connect(
            lambda sid, title: self._do("Renaming the session", lambda: self.client.rename_library_session(sid, title), lambda _: self.load(False)))
        panel.delete_session_requested.connect(self._delete_session)
        panel.note_add_requested.connect(lambda text: self._note("Saving the note", lambda sid: self.client.add_library_note(sid, text)))
        panel.note_edit_requested.connect(lambda i, text: self._note("Saving the note", lambda sid: self.client.edit_library_note(sid, i, text)))
        panel.note_delete_requested.connect(lambda i: self._note("Deleting the note", lambda sid: self.client.delete_library_note(sid, i)))
        panel.summarize_requested.connect(self._summarize)

    @property
    def busy(self) -> bool:
        return self._stop is not None

    # ------------------------------------------------------------------ the window
    def show(self, collection_id: Optional[str] = None, name: str = "", session_id: str = "", item_id: str = "", words: str = "") -> None:
        """``collection_id``: "" = the library, None = as it was. ``session_id`` and ``item_id``: go there. ``words``: put into the question box."""
        window = self.window
        self.panel.set_background(self._wm.config.explanation.background or "")
        self.panel.set_language(self._wm.config.explanation.language)
        window.show()
        window.raise_()
        window.activateWindow()
        if words:
            self.panel.prepare(words)
        self._bg.run(lambda emit, cancel: self.client.list_collections(), on_done=lambda found: window.set_collections([c.model_dump() for c in found]),
                     on_error=lambda e: None)               # loading the conversations says that the service does not answer
        if self.busy:
            if session_id or collection_id not in (None, window.collection_id()):
                self.panel.set_status("Wait for this answer, or stop it, before you change to another conversation.")
            return
        if collection_id is not None:
            window.scope_box.blockSignals(True)
            window.ask_about(collection_id, name)
            window.scope_box.blockSignals(False)
            window._show_ticked()
        if session_id:
            self._sessions[window.collection_id()], self._going_to = session_id, item_id
        self.load()

    def _closed(self) -> None:
        """The answer goes on; the microphone and the voice do not."""
        self.panel.interrupt_voice()
        self.panel.mic_button.setChecked(False)

    # ------------------------------------------------------------------ a question
    def ask(self, text: str) -> None:
        panel, scope = self.panel, self.window.collection_id()
        if self.busy:
            return
        if self._wm._chatting:
            panel.prepare(text)
            panel.set_status("The tutor is still answering in the main window. Stop it there, or wait a moment.")
            return
        main = getattr(getattr(self._wm.main_window, "sidebar", None), "chat_panel", None)
        if main is not None:
            main.interrupt_voice()                          # there is one voice
        stop = self._stop = threading.Event()
        self._load, self._to_show = self._load + 1, False   # what is on its way was asked for before this question
        panel.add_user_message(text)
        panel.begin_reply()
        panel.set_status("Looking through your documents")
        self.window.set_busy(True)
        how = dict(collection_id=scope or None, doc_ids=self.window.doc_ids(), only_read=self.window.only_read.isChecked(),
                   session_id=self._sessions.get(scope) or None, level=panel.level(), background=panel.background(), visualize=panel.visualize_enabled(), language=panel.language())

        def work(emit, cancel):
            events = self.client.ask_library_stream(text, **how)
            try:
                for ev in events:
                    if stop.is_set() or cancel.is_set():
                        raise Cancelled()
                    emit(ev)
            finally:
                events.close()                              # drops the connection if we stopped early

        def progress(ev):
            if stop.is_set():
                return                                      # what is still in flight after Stop
            if ev.type == "session":
                self._sessions[scope] = ev.data["id"]
            elif ev.type == "status":
                panel.set_status(ev.data.get("text", ""))
            elif ev.type == "delta":
                panel.append_delta(ev.text)
            elif ev.type == "done":
                panel.finish_reply(ev.data)

        def done(_):
            if not stop.is_set():
                self._finished()
                self.load(False)

        def failed(e):
            if not stop.is_set():
                self._finished()
                panel.fail_reply(getattr(e, "message", None) or str(e))
        self._bg.run(work, on_done=done, on_error=failed, on_progress=progress)

    def _finished(self) -> None:
        self._stop = None
        self.window.set_busy(False)

    def stop(self) -> None:
        """Keep what has been written so far."""
        if self._stop is not None:
            self._stop.set()
            self._finished()
        self.panel.stop_reply()

    # ------------------------------------------------------------------ sources
    def show_passage(self, citation: dict) -> None:
        doc_id = citation.get("doc_id", "")
        if self._wm.main_window.viewer_for(doc_id) is not None or self._wm.recents.path_for(doc_id):
            self._wm.show_source(doc_id, citation, self.window)
        else:
            PassageDialog(citation, "The document is not open, and its file was not found on this computer: it was moved or deleted. "
                                    "This is the passage as it was when the answer was written.", self.window).exec()

    def _show_coverage(self, coverage: list) -> None:
        dialog = CoverageDialog(coverage, self.window)
        dialog.open_requested.connect(self._open)
        dialog.all_pages_requested.connect(self.process_all)
        dialog.exec()

    def process_all(self, doc_ids: Sequence[str]) -> None:
        """Make every page of these searchable. A document with a knowledge graph is left out: more pages of it cost model requests."""
        say = self.panel.set_status

        def work(emit, cancel):
            documents = [d for d in self.client.list_documents() if d.doc_id in doc_ids]
            free, failed, finished = [d for d in documents if d.knowledge == "none"], [], []
            for n, d in enumerate(free, 1):
                emit(f"Making all pages searchable, {n} of {len(free)}: {d.title}")
                try:
                    finished.append(self._wm._wait_for(self.client.index_pages(d.doc_id, d.pages), lambda job: None, cancel))
                except Cancelled:
                    raise
                except Exception as e:  # noqa: BLE001 (one that fails does not stop the others)
                    failed.append(f"{d.title}: {getattr(e, 'message', None) or e}")
            return finished, failed, [d.title for d in documents if d.knowledge != "none"]

        def done(result):
            finished, failed, left = result
            for d in finished:
                self._wm._structures.pop(d.doc_id, None)
                self._wm._remember_pages(d)
            text = f"All pages of {len(finished)} document{'s' * (len(finished) != 1)} can be searched now. Ask again." if finished else ""
            text += f" Not done: {'; '.join(failed)}" if failed else ""
            text += f" Left out, because more pages cost model requests: {'; '.join(left)}. Open it and use \"Process pages\"." if left else ""
            say(text.strip())
        say("Making all pages searchable")
        self._bg.run(work, on_done=done, on_error=self._problem("Making the pages searchable"), on_progress=say)

    def _open(self, c: dict) -> None:
        if c.get("doc_id") and c["state"] != "not_ready":
            self._wm.open_from_library(c["doc_id"])
            return

        def done(papers):
            paper = next((p for p in papers if p.id == c.get("paper_id")), None)
            if paper is not None:
                self._wm.open_paper({**paper.model_dump(mode="json"), "doc_id": ""})
        self._bg.run(lambda emit, cancel: self.client.research_papers(), on_done=done, on_error=self._problem("Opening the paper"))

    def _choose_documents(self) -> None:
        scope = self.window.collection_id()

        def work(emit, cancel):
            documents = self.client.list_documents()
            inside = {p.doc_id for p in self.client.research_papers(scope)} if scope else None
            return [d.model_dump(mode="json") for d in documents if inside is None or d.doc_id in inside]
        self._bg.run(work, on_done=self.window.choose_documents, on_error=self._problem("Loading the documents"))

    # ------------------------------------------------------------------ conversations and notes
    def load(self, show: bool = True) -> None:
        """The conversations of this scope; ``show`` also puts the one in use on screen."""
        scope = self.window.collection_id()
        self._load += 1
        number, show = self._load, show or self._to_show
        self._to_show = show

        def work(emit, cancel):
            sessions, chosen = self.client.list_library_sessions(scope or None), self._sessions.get(scope, "")
            if not any(s.id == chosen for s in sessions):
                chosen = sessions[0].id if sessions else ""
            return sessions, chosen, self.client.get_library_session(chosen) if show and chosen else None

        def done(result):
            sessions, chosen, detail = result
            if number != self._load:
                return                                      # the reader did something else meanwhile
            self._to_show = False
            self._sessions[scope] = chosen
            self.panel.set_sessions([s.model_dump() for s in sessions], chosen)
            if show:
                self.panel.show_history([m.model_dump() for m in detail.messages] if detail else [], [n.model_dump() for n in detail.notes] if detail else [])
                going, self._going_to = self._going_to, ""
                if going:
                    self.panel.show_item(going)
        self._bg.run(work, on_done=done, on_error=self._problem("Loading conversations"))

    def _problem(self, what: str) -> Callable:
        return lambda e: self.panel.set_status(f"{what} failed: {getattr(e, 'message', None) or e}")

    def _do(self, what: str, call: Callable, then: Callable) -> None:
        self._bg.run(lambda emit, cancel: call(), on_done=then, on_error=self._problem(what))

    def _select(self, session_id: str) -> None:
        self._sessions[self.window.collection_id()] = session_id
        self.load()

    def _new_session(self) -> None:
        scope = self.window.collection_id()

        def then(s):
            self._sessions[scope] = s.id
            self.load()
        self._do("Creating a session", lambda: self.client.create_library_session(collection_id=scope or None), then)

    def _delete_session(self, session_id: str) -> None:
        self._do("Deleting the session", lambda: self.client.delete_library_session(session_id), lambda _: self.load())

    def _note(self, what: str, call: Callable[[str], Any]) -> None:
        """Notes go to the conversation in use, else to a new one."""
        scope = self.window.collection_id()

        def work():
            sid = self._sessions.get(scope) or self.client.create_library_session(collection_id=scope or None).id
            call(sid)
            return sid

        def then(sid):
            self._load += 1                                 # one that began without this conversation would put another in its place
            self._sessions[scope] = sid
            self._refresh_notes(sid)
        self._do(what, work, then)

    def _refresh_notes(self, session_id: str) -> None:
        def then(detail):
            if self._sessions.get(self.window.collection_id()) == session_id:
                self.panel.set_notes([n.model_dump() for n in detail.notes])
                self.load(False)
        self._do("Loading notes", lambda: self.client.get_library_session(session_id), then)

    def _summarize(self) -> None:
        sid = self._sessions.get(self.window.collection_id())
        if not sid:
            self.panel.set_status("Ask something first: there is no conversation to summarize yet.")
            return
        self.panel.set_status("Writing a summary of this session...")
        self._do("Summarizing the session", lambda: self.client.summarize_library_session(sid, **self._wm._in_language()),
                 lambda _: (self.panel.set_status(""), self._refresh_notes(sid)))

    def _export(self) -> None:
        sid = self._sessions.get(self.window.collection_id())
        if not sid:
            self.panel.set_status("There is no conversation to export yet.")
            return
        self._do("Exporting the conversation", lambda: self.client.export_library_session(sid, clock.zone_name()),
                 lambda export: self._wm.save_export(export, self.window))
