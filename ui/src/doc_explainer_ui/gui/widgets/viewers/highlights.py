"""Coloured highlights: kept per file (by its content, so a moved or renamed file keeps them) and written into PDFs.

The reader's file is never modified: "Save highlighted PDF" writes a copy.

A highlight can hold a note of the reader (``note``). What somebody wrote must not get lost: no action here drops a note without
asking or offering to undo it, and a file that cannot be read is never written over. See docs/design/d20-notes-on-the-page.md.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import tempfile
import time
import uuid
from pathlib import Path
from typing import List, Sequence

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QColor, QPageSize, QPdfWriter, QTextCharFormat, QTextCursor
from PySide6.QtWidgets import QFileDialog, QMessageBox, QTextEdit

from ..common.undo_bar import UndoBar
from .passage import find_passage

logger = logging.getLogger(__name__)

COLOURS = {"yellow": "#ffeb3b", "green": "#8ee07a", "blue": "#7fc8ff", "pink": "#ff9ecb", "orange": "#ffb74d"}
ALPHA = 120
CITED, CITED_ALPHA = "#7c4dff", (40, 85)         # the source of an answer: its paragraph and its sentence. Not a colour of the reader
CITED_MS = 10_000                                # how long it is marked


def qcolour(name: str) -> QColor:
    colour = QColor(COLOURS.get(name, COLOURS["yellow"]))
    colour.setAlpha(ALPHA)
    return colour


def cited_colour(strong: bool) -> QColor:
    colour = QColor(CITED)
    colour.setAlpha(CITED_ALPHA[strong])
    return colour


class HighlightStore:
    folder = Path.home() / ".doc_explainer" / "highlights"

    def __init__(self, document: str):
        with open(document, "rb") as f:
            self.file = self.folder / (hashlib.sha256(f.read()).hexdigest()[:32] + ".json")
        self.set_aside: Path | None = None      # where a damaged file was moved to by ``load``

    def load(self) -> List[dict]:
        """Raises ``OSError`` if there is a file but it cannot be read or moved: then nothing may be saved over it."""
        try:
            items = json.loads(self.file.read_bytes().decode("utf-8"))
            if not isinstance(items, list) or not all(isinstance(i, dict) for i in items):
                raise ValueError("not a list of highlights")
            return items
        except FileNotFoundError:
            return []
        except ValueError as e:
            logger.warning("The highlights in %s are damaged: %s", self.file, e)
            aside, n = self.file.with_suffix(".corrupt"), 1
            while aside.exists():
                n += 1
                aside = self.file.with_suffix(f".corrupt{n}")
            os.replace(self.file, aside)
            self.set_aside = aside
            return []

    def save(self, items: List[dict]) -> None:
        """All or nothing: on an ``OSError`` the file is as it was before."""
        if not items:
            self.file.unlink(missing_ok=True)
            return
        self.file.parent.mkdir(parents=True, exist_ok=True)
        fd, new = tempfile.mkstemp(dir=self.file.parent, suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(items, f)
            os.replace(new, self.file)
        except BaseException:
            Path(new).unlink(missing_ok=True)
            raise


class Highlights:
    """What every viewer that can highlight shares. A viewer adds ``highlight_selection``, ``highlight_at``,
    ``_repaint_highlights`` and ``export_highlighted``."""

    _highlights: list
    _store = None
    _cited: list = []            # the source of an answer, marked for a while; never saved
    _cited_timer = None
    _undo_bar = None

    def _mark_cited(self, marks: list) -> None:
        if self._cited_timer is None:
            self._cited_timer = QTimer(self)
            self._cited_timer.setSingleShot(True)
            self._cited_timer.timeout.connect(self.clear_cited)
        self._cited = marks
        self._repaint_highlights()
        self._cited_timer.start(CITED_MS)

    def clear_cited(self) -> None:
        if self._cited:
            self._cited = []
            self._repaint_highlights()

    def _load_highlights(self, path: str) -> None:
        try:
            self._store = HighlightStore(path)
            self._highlights = self._store.load()
            if self._store.set_aside:
                self._tell("The highlights and notes of this document could not be read, because their file is damaged. It was kept "
                           f"as {self._store.set_aside}. New highlights are saved as usual.")
        except OSError as e:
            logger.warning("No highlights for this document: %s", e)
            self._store, self._highlights = None, []
            self._tell(f"The highlights and notes of this document cannot be read, so new ones will not be saved: {e}")

    def _changed(self) -> bool:
        """Save and draw. False if it could not be saved: the reader is told, and what is on the screen stays."""
        saved = True
        if self._store is not None:
            try:
                self._store.save(self._highlights)
            except OSError as e:
                logger.warning("Could not save the highlights: %s", e)
                saved = False
                self._tell(f"The highlights and notes of this document could not be saved: {e}\n\nThey stay on the screen, and "
                           "saving is tried again with the next change.")
        self._repaint_highlights()
        return saved

    def _tell(self, message: str) -> None:
        """Without waiting for an answer: tabs are opened at the start, one after the other."""
        box = QMessageBox(QMessageBox.Icon.Warning, "Highlights and notes", message, QMessageBox.StandardButton.Ok, self)
        box.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        box.open()

    @staticmethod
    def _made(item: dict, replaced: Sequence[dict] = ()) -> dict:
        """``item`` as a new highlight. It takes over the notes of those it replaces."""
        noted = [h for h in replaced if h.get("note")]
        now = time.time()
        if not noted:
            return {**item, "id": uuid.uuid4().hex, "created_at": now}
        return {**item, "id": noted[0].get("id") or uuid.uuid4().hex, "created_at": noted[0].get("created_at", now), "changed_at": now,
                "note": "\n\n".join(h["note"] for h in noted)}

    def highlights(self) -> list:
        return list(getattr(self, "_highlights", []))

    def notes(self) -> list:
        return [h for h in self.highlights() if h.get("note")]

    def set_note(self, index: int, text: str) -> bool:
        """Write (or with an empty text, take away) the note of a highlight. False if it could not be saved."""
        item = {k: v for k, v in self._highlights[index].items() if k != "note"}
        self._highlights[index] = {**item, **({"note": text} if text.strip() else {}), "changed_at": time.time()}
        return self._changed()

    def remove_highlight(self, index: int) -> None:
        if not 0 <= index < len(self._highlights):
            return
        item, store = self._highlights[index], self._store
        self._highlights = self._highlights[:index] + self._highlights[index + 1:]
        self._changed()
        if item.get("note"):
            def back():
                if self._store is store:                    # (not on another page that was opened meanwhile)
                    self._highlights = self._highlights[:index] + [item] + self._highlights[index:]
                    self._changed()
            if self._undo_bar is None:
                self._undo_bar = UndoBar(self)
            self._undo_bar.offer("Note deleted.", back)

    def clear_highlights(self) -> None:
        """All colours. Highlights that hold a note stay."""
        self._highlights = self.notes()
        self._changed()

    def ask_clear(self) -> None:
        notes = len(self.notes())
        count = len(self.highlights()) - notes
        stay = f" {notes} with a note {'stays' if notes == 1 else 'stay'}." if notes else ""
        if self._sure("Clear highlights", f"Remove {count} highlight{'' if count == 1 else 's'} from this document?{stay}"):
            self.clear_highlights()

    def ask_delete_notes(self) -> None:
        count = len(self.notes())
        if self._sure("Delete all notes", f"Delete {count} note{'' if count == 1 else 's'} of this document, with what you wrote? "
                                          "This cannot be undone."):
            self._highlights = [h for h in self._highlights if not h.get("note")]
            self._changed()

    def _sure(self, title: str, question: str) -> bool:
        return QMessageBox.question(self, title, question, QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
                                    QMessageBox.StandardButton.Cancel) == QMessageBox.StandardButton.Yes

    def ask_export(self) -> None:
        stem = os.path.splitext(self.current_path)[0]
        path, _ = QFileDialog.getSaveFileName(self, "Save highlighted PDF", f"{stem}-highlighted.pdf", "PDF (*.pdf)")
        if not path:
            return
        try:
            self.export_highlighted(path)
        except Exception as e:  # noqa: BLE001 - shown to the reader
            QMessageBox.warning(self, "Save highlighted PDF", f"Could not save: {e}")


class TextHighlights(Highlights):
    """For viewers that show their text in a ``QTextEdit``/``QTextBrowser`` (``_text_widget``)."""

    def _text_widget(self) -> QTextEdit:
        raise NotImplementedError

    def highlight_selection(self, colour: str = "yellow") -> None:
        cursor = self._text_widget().textCursor()
        if not cursor.hasSelection():
            return
        start, end = cursor.selectionStart(), cursor.selectionEnd()
        keep = [h for h in self.highlights() if h["end"] <= start or h["start"] >= end]      # repainting replaces
        replaced = [h for h in self.highlights() if h not in keep]
        self._highlights = keep + [self._made({"start": start, "end": end, "color": colour, "text": cursor.selectedText()}, replaced)]
        self._changed()

    def highlight_at(self, pos) -> int:
        """Index of the highlight under a point of the text widget's viewport, else -1."""
        at = self._text_widget().cursorForPosition(pos).position()
        return next((i for i, h in enumerate(self.highlights()) if h["start"] <= at <= h["end"]), -1)

    def _cursor_for(self, document, item: dict) -> QTextCursor:
        last = max(0, document.characterCount() - 1)
        cursor = QTextCursor(document)
        cursor.setPosition(min(item["start"], last))
        cursor.setPosition(min(item["end"], last), QTextCursor.MoveMode.KeepAnchor)
        return cursor

    def _repaint_highlights(self) -> None:
        widget, extras = self._text_widget(), []
        for item in self.highlights():
            extra = QTextEdit.ExtraSelection()
            extra.cursor = self._cursor_for(widget.document(), item)
            extra.format.setBackground(qcolour(item["color"]))
            extras.append(extra)
        for item in self._cited:
            extra = QTextEdit.ExtraSelection()
            extra.cursor = self._cursor_for(widget.document(), item)
            extra.format.setBackground(cited_colour(item["strong"]))
            extras.append(extra)
        widget.setExtraSelections(extras)

    def show_passage(self, page: int, passage: str, sentence: str, found) -> None:
        widget = self._text_widget()
        text = widget.toPlainText()
        there = find_passage(text, passage, sentence)
        if there is None:
            found(False)
            return

        def units(at: int) -> int:
            """Qt counts UTF-16 units: a letter like \U0001d465 is two."""
            return len(text[:at].encode("utf-16-le")) // 2

        self._mark_cited([{"start": units(r[0]), "end": units(r[1]), "strong": bool(strong)}
                          for strong, r in enumerate(there[:2]) if r is not None])
        view, bar = widget.viewport().height(), widget.verticalScrollBar()
        start = QTextCursor(widget.document())
        start.setPosition(self._cited[-1]["start"])
        bar.setValue(bar.value() + widget.cursorRect(start).top() - view // 3)         # (the reader's own cursor stays)
        found(True)

    def export_highlighted(self, path: str) -> None:
        document = self._text_widget().document().clone()
        for item in self.highlights():
            colour = QTextCharFormat()
            colour.setBackground(QColor(COLOURS.get(item["color"], COLOURS["yellow"])))
            self._cursor_for(document, item).mergeCharFormat(colour)
        writer = QPdfWriter(path)
        writer.setPageSize(QPageSize(QPageSize.PageSizeId.A4))
        document.print_(writer)
