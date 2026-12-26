"""Keeps the search index (``core/search``) in step with what it is a copy of: the texts of the documents and the conversations.

Both stores tell it about each change. What is deleted goes from the index FIRST: if that fails, the original is still there and the
reader is told, instead of a copy staying behind. Whatever was missed (the service was killed, the index is new or was damaged) is found and
made good at the next start."""
from __future__ import annotations

import logging
import threading
from typing import Callable, List, Sequence

from ..core.chat import Said, SqliteChatStore
from ..core.common.structure import DocumentStructure, NodeKind
from ..core.indexing import JsonContentStore
from ..core.search import DamagedIndex, Entry, SqliteSearchStore

logger = logging.getLogger(__name__)
TEXT, NOTE, QUESTION, ANSWER = "text", "note", "question", "answer"
_KINDS = (NodeKind.PARAGRAPH, NodeKind.TABLE, NodeKind.FIGURE, NodeKind.EQUATION, NodeKind.CODE)


def entries_of(structure: DocumentStructure) -> List[Entry]:
    """One for each paragraph, table, caption and heading."""
    out, heading = [], ""
    for n in structure.nodes:
        if n.kind is NodeKind.SECTION:
            heading = n.title
        elif n.kind not in _KINDS:
            continue
        text = (n.title if n.kind is NodeKind.SECTION else n.text).strip()
        if text:
            out.append(Entry(structure.doc_id, TEXT, f"{structure.doc_id}/{n.id}", text, page=n.page_start or None, section=heading))
    return out


class SearchFeeder:
    """The watcher of both stores."""

    def __init__(self, index: SqliteSearchStore):
        self.index = index
        self.contents: JsonContentStore = None                      # set by ``watch``
        self.chats: SqliteChatStore = None
        self.busy = False                                           # still adding what was there before
        self._lock = threading.RLock()                              # a document is not deleted between reading and adding its text

    def watch(self, contents: JsonContentStore, chats: SqliteChatStore) -> None:
        self.contents, self.chats = contents, chats
        contents.watcher = chats.watcher = self
        self.catch_up()

    # ------------------------------------------------------------------ what the stores tell
    def saved(self, structure: DocumentStructure) -> None:
        self._try(lambda: self._add_document(structure))

    def deleting(self, doc_id: str) -> None:
        self._must(lambda: self.index.delete_text(doc_id))

    def said(self, items: Sequence[Said]) -> None:
        self._try(lambda: self.index.put([self._entry(i) for i in items]))

    def deleting_note(self, note_id: str) -> None:
        self._must(lambda: self.index.delete(NOTE, [note_id]))

    def deleting_session(self, session_id: str) -> None:
        self._must(lambda: self.index.delete_parent(session_id))

    def _add_document(self, structure: DocumentStructure) -> None:
        self.index.put_document(structure.doc_id, self.contents.states().get(self.contents.key(structure.doc_id), ""), entries_of(structure))

    @staticmethod
    def _entry(i: Said) -> Entry:
        kind = NOTE if i.kind == "note" else QUESTION if i.role == "user" else ANSWER
        return Entry(i.doc_id, kind, i.id, i.text, user_id=i.user_id, parent=i.session_id, at=i.at)

    def _try(self, write: Callable[[], None]) -> None:
        """An addition that fails must not take the reader's note or document with it: it is made good at the next start."""
        with self._lock:
            try:
                write()
            except DamagedIndex as e:
                self._again(e)
            except Exception as e:  # noqa: BLE001
                logger.warning("Something could not be added to the search index: %s", type(e).__name__)

    def _must(self, delete: Callable[[], None]) -> None:
        with self._lock:
            try:
                delete()
            except DamagedIndex as e:                               # then there is no copy of it any more; what is deleted now is not added again
                self.index.start_again()
                logger.warning("The search index was damaged and is made again at the next start: %s", e)

    def search(self, *args):
        try:
            return self.index.search(*args)
        except DamagedIndex as e:
            with self._lock:
                self._again(e)
            return [], False

    def _again(self, why: Exception) -> None:
        logger.warning("The search index is damaged and is made again: %s", why)
        self.index.start_again()
        self.catch_up()

    # ------------------------------------------------------------------ at the start
    def catch_up(self) -> None:
        """Remove what has no original any more, now; add what is missing, in the background."""
        if self.busy:
            return
        with self._lock:
            there, known = self.contents.states(), {self.contents.key(d): (d, stamp) for d, stamp in self.index.stamps().items()}
            for key, (doc_id, _) in known.items():
                if key not in there:
                    self.index.delete_text(doc_id)
            missing = [key for key, state in there.items() if known.get(key, ("", None))[1] != state]
            said, indexed = self.chats.ids(), self.index.refs()
            for kind, ref in indexed:
                if (NOTE if kind == NOTE else "message", ref) not in said:
                    self.index.delete(kind, [ref])
            quiet = {(NOTE if kind == NOTE else "message", ref) for kind, ref in indexed}
            unsaid = sorted(said - quiet)
        if missing or unsaid:
            self.busy = True
            threading.Thread(target=self._add_missing, args=(missing, unsaid), name="search-index", daemon=True).start()

    def _add_missing(self, documents: Sequence[str], said: Sequence[tuple]) -> None:
        try:
            for i in range(0, len(said), 500):
                with self._lock:
                    self.index.put([self._entry(s) for s in self.chats.said(said[i:i + 500])])
            for key in documents:
                with self._lock:
                    if self.contents.exists(key):
                        self._add_document(self.contents.load(key))
        except Exception as e:  # noqa: BLE001 - the next start tries again
            logger.warning("The search index is not complete: %s", type(e).__name__)
        finally:
            self.busy = False
