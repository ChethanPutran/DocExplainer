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
import re
import tempfile
import time
import uuid
from pathlib import Path
from typing import List, Optional, Sequence

from PySide6.QtCore import QEvent, QPoint, QRect, Qt, QTimer
from PySide6.QtGui import QColor, QCursor, QFont, QPageSize, QPdfWriter, QTextBlockFormat, QTextCharFormat, QTextCursor, QTextDocument, QTextFormat
from PySide6.QtWidgets import QFileDialog, QMessageBox, QTextEdit, QToolTip

from ..common.undo_bar import UndoBar
from ..sidebar.math_render import note_text
from .note_window import NoteWindow
from .notes_text import marked, when
from .passage import find_passage
from .section_locator import section_at_position
from ...utils.terms import AROUND

logger = logging.getLogger(__name__)

COLOURS = {"yellow": "#ffeb3b", "green": "#8ee07a", "blue": "#7fc8ff", "pink": "#ff9ecb", "orange": "#ffb74d"}
ALPHA = 120
CITED, CITED_ALPHA = "#7c4dff", (40, 85)         # the source of an answer: its paragraph and its sentence. Not a colour of the reader
CITED_MS = 10_000                                # how long it is marked
BOOKMARK_CHARS = 120                             # of the text at a bookmark, to know it by in the list
TIP_CHARS = 800                                  # of a note shown while the pointer rests on it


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
    ``_repaint_highlights`` and ``export_highlighted``; for notes also ``_replaced``, ``_new_place`` and ``_note_place``."""

    can_note = True
    last_colour = "yellow"       # of all documents: what the reader took last (kept on this class)
    _note_window: Optional[NoteWindow] = None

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
        self.close_note()                                   # it belongs to the document that was shown before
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
        self.highlights_changed.emit()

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
        self.highlights_changed.emit()
        return saved

    # ------------------------------------------------------------------ the list in the panel on the left
    def _order(self, item: dict) -> tuple:
        """Sorts highlights in reading order."""
        return (item.get("start", 0),)

    def notes_in_order(self) -> list:
        return sorted(self.highlights(), key=self._order)

    def go_to_highlight(self, item: dict) -> None:
        """Scroll to it and mark it for a while."""
        self.show_passage(item.get("page", 0) + 1, item.get("text", ""), item.get("text", ""), lambda there: None)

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

    def colours(self) -> list:
        """What "Clear highlights" takes away: neither notes nor bookmarks."""
        return [h for h in self.highlights() if not h.get("note") and not h.get("bookmark")]

    def set_note(self, index: int, text: str) -> bool:
        """Write (or with an empty text, take away) the note of a highlight. False if it could not be saved."""
        item = {k: v for k, v in self._highlights[index].items() if k != "note"}
        self._highlights[index] = {**item, **({"note": text} if text.strip() else {}), "changed_at": time.time()}
        return self._changed()

    # ------------------------------------------------------------------ writing and reading notes
    def _replaced(self, item: dict) -> list:
        """The highlights that ``item`` takes the place of."""
        raise NotImplementedError

    def _new_place(self, pos: Optional[QPoint]) -> Optional[dict]:
        """Where a new note goes: the selection, else what is under ``pos`` (in the viewport). None if there is no such place."""
        raise NotImplementedError

    def _note_place(self, item: dict) -> QRect:
        """Where ``item`` is shown now, in this widget. The window opens next to it."""
        raise NotImplementedError

    def _add(self, item: dict) -> None:
        replaced = self._replaced(item)
        self._highlights = [h for h in self._highlights if h not in replaced] + [self._made(item, replaced)]

    def _can_keep(self) -> bool:
        """Whether there is a file to write to. What somebody types must not go nowhere, so without one no note is begun."""
        if self._store is None:
            self._tell("Notes cannot be saved for this document now. If it is a web page that was just opened, try again in a moment.")
        return self._store is not None

    # ------------------------------------------------------------------ bookmarks: a place in the list, without words of the reader
    def _bookmark_place(self, pos: Optional[QPoint]) -> Optional[dict]:
        return self._new_place(pos)

    def add_bookmark(self, pos: Optional[QPoint] = None) -> bool:
        place = self._bookmark_place(pos) if self._can_keep() else None
        if place is not None:
            self._keep_bookmark(place)
        return place is not None

    def _keep_bookmark(self, place: dict) -> None:
        if any(h.get("bookmark") and all(h.get(k) == v for k, v in place.items()) for h in self._highlights):
            return                                                  # it is there already
        self._highlights = self._highlights + [self._made({**place, "bookmark": True})]
        self._changed()

    def place_lost(self, item: dict) -> bool:
        """The document changed, and the words are not there any more (a web page)."""
        return False

    @staticmethod
    def _first(found: Sequence[tuple]) -> int:
        """Of the (index, highlight) at one place: a bookmark only if there is nothing else."""
        return next((i for i, h in found if not h.get("bookmark")), next((i for i, _ in found), -1))

    def _index_of(self, item: dict) -> int:
        return next((i for i, h in enumerate(self._highlights) if h.get("id") and h["id"] == item.get("id")), -1)

    def _note_surface(self):
        """The widget whose coordinates ``highlight_at`` takes."""
        raise NotImplementedError

    def add_note(self, pos: Optional[QPoint] = None) -> bool:
        """Open the window for a new note, or for the one that is there. False if there is no place for it."""
        if not self._can_keep():
            return True
        if pos is None and not self.get_selected_text():            # by the keys: where the pointer is
            pos = self._note_surface().mapFromGlobal(QCursor.pos())
            if not self._note_surface().rect().contains(pos):
                return False
        if not self.get_selected_text() and pos is not None:
            at = self.highlight_at(pos)
            if at >= 0:
                return self.open_note(at)
        place = self._new_place(pos)
        if place is None:
            return False
        if "id" in place:                                           # a highlight that is there already
            return self.open_note(self._index_of(place))
        self._begin_note(place)
        return True

    def _begin_note(self, place: dict) -> None:
        replaced = self._replaced(place)
        colour = replaced[0].get("color") if replaced else Highlights.last_colour
        self._show_note(self._made(place if place.get("point") else {**place, "color": colour}, replaced))

    def open_note(self, index: int) -> bool:
        if not 0 <= index < len(self._highlights) or not self._can_keep():
            return False
        self._highlights[index].setdefault("id", uuid.uuid4().hex)  # highlights from before notes have none
        self._show_note(self._highlights[index])
        return True

    def _show_note(self, item: dict) -> None:
        if self._note_window is not None and self._note_window.item.get("id") == item["id"]:
            self._note_window.edit.setFocus()
            return
        if not self.close_note():
            return
        title = " \u00b7 ".join(x for x in (f"Page {item['page'] + 1}" if "page" in item else "", when(item) if item.get("note") else "") if x)
        store = self._store                                         # never into the file of another document
        window = NoteWindow(self, item, title or "Note", lambda i, text: self._store is store and self._keep_note(i, text), self._delete_note)
        self._note_window = window
        window.closed.connect(self._note_closed)
        window.open_at(self._note_place(item))

    def _note_closed(self) -> None:
        self._note_window = None

    def close_note(self) -> bool:
        """Save the note that is open and close its window. False if it could not be saved: then it stays open."""
        window, self._note_window = self._note_window, None
        if window is None or window.finish():
            return True
        self._note_window = window
        return False

    def closeEvent(self, event) -> None:
        self.close_note()                                           # the tab or the app is closed, or the viewer is put away
        super().closeEvent(event)

    def _keep_note(self, item: dict, text: str) -> bool:
        index = self._index_of(item)
        if index >= 0:
            if text.strip() or not item.get("point") or item.get("bookmark"):
                return self.set_note(index, text)
            self._highlights = [h for h in self._highlights if h.get("id") != item["id"]]       # nothing is left of it
            return self._changed()
        if not text.strip():                                        # a new note left empty is not kept
            return True
        gone = self._replaced(item)
        self._highlights = [h for h in self._highlights if h not in gone] + [{**item, "note": text, "changed_at": time.time()}]
        return self._changed()

    def _delete_note(self, item: dict) -> None:
        index = self._index_of(item)
        if index >= 0:
            if item.get("note", "").strip():
                self._highlights[index] = {**self._highlights[index], "note": item["note"]}     # so that Undo brings back all of it
            self.remove_highlight(index)

    def note_tip(self, item: dict) -> str:
        """What is shown while the pointer rests on a note."""
        text = item.get("note", "")
        if not text:
            return ""
        colour = self.palette().windowText().color().name()          # of the theme, as the tip itself
        return f"<div>{note_text(text if len(text) <= TIP_CHARS else text[:TIP_CHARS] + '...', 10.0, colour)}</div>"

    def remove_highlight(self, index: int) -> None:
        if not 0 <= index < len(self._highlights):
            return
        item, store = self._highlights[index], self._store
        self._highlights = self._highlights[:index] + self._highlights[index + 1:]
        self._changed()
        if item.get("note") or item.get("bookmark"):
            def back():
                if self._store is store:                    # (not on another page that was opened meanwhile)
                    self._highlights = self._highlights[:index] + [item] + self._highlights[index:]
                    self._changed()
            if self._undo_bar is None:
                self._undo_bar = UndoBar(self)
            self._undo_bar.offer("Note deleted." if item.get("note") else "Bookmark removed.", back)

    def clear_highlights(self) -> None:
        """All colours. Highlights that hold a note stay."""
        gone = self.colours()
        self._highlights = [h for h in self._highlights if h not in gone]
        self._changed()

    def ask_clear(self) -> None:
        notes, count = len(self.notes()), len(self.colours())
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


def _units(text: str, at: int) -> int:
    """Qt counts UTF-16 units: a letter like \U0001d465 is two."""
    return len(text[:at].encode("utf-16-le")) // 2


class TextHighlights(Highlights):
    """For viewers that show their text in a ``QTextEdit``/``QTextBrowser`` (``_text_widget``)."""

    def _text_widget(self) -> QTextEdit:
        raise NotImplementedError

    def highlight_selection(self, colour: str = "yellow") -> None:
        place = self._selected_place()
        if place is None:
            return
        Highlights.last_colour = colour
        self._add({**place, "color": colour})
        self._changed()

    def _selected_place(self) -> Optional[dict]:
        cursor = self._text_widget().textCursor()
        if not cursor.hasSelection():
            return None
        return {"start": cursor.selectionStart(), "end": cursor.selectionEnd(), "text": cursor.selectedText()}

    def _replaced(self, item: dict) -> list:
        return [h for h in self.highlights() if h["start"] < item["end"] and h["end"] > item["start"] and not h.get("bookmark")]

    def _new_place(self, pos) -> Optional[dict]:
        place = self._selected_place()
        if place is None:
            return None
        for h in self._highlights:                          # words in a highlight: the note is for that highlight, which stays as it is
            if h["start"] <= place["start"] and place["end"] <= h["end"] and not h.get("bookmark"):
                h.setdefault("id", uuid.uuid4().hex)
                return h
        return place

    def _bookmark_place(self, pos) -> Optional[dict]:
        """The selection, else the beginning of the paragraph under ``pos``."""
        place = self._selected_place()
        if place is not None or pos is None:
            return place
        block = self._text_widget().cursorForPosition(pos).block()
        while block.isValid() and not block.text().strip():
            block = block.next()
        if not block.isValid():
            return None
        text = block.text()[:BOOKMARK_CHARS]
        return {"start": block.position(), "end": block.position() + len(text.encode("utf-16-le")) // 2, "text": text}

    def _note_surface(self):
        return self._text_widget().viewport()

    def _note_place(self, item: dict) -> QRect:
        widget = self._text_widget()
        end = QTextCursor(widget.document())
        end.setPosition(min(item["end"], max(0, widget.document().characterCount() - 1)))
        there = widget.cursorRect(end)
        return QRect(widget.viewport().mapTo(self, there.topLeft()), there.size())

    def _note_at(self, pos) -> int:
        """Index of the note whose words are under ``pos``, else -1. (Beside a line is not on it.)"""
        widget = self._text_widget()
        there = widget.cursorRect(widget.cursorForPosition(pos))
        if not there.adjusted(-there.height(), 0, there.height(), 0).contains(pos):
            return -1
        at = widget.cursorForPosition(pos).position()
        return next((i for i, h in enumerate(self._highlights) if h.get("note") and h["start"] <= at <= h["end"]), -1)

    def _attach_notes(self) -> None:
        self._text_widget().viewport().installEventFilter(self)
        self.hover.watch(self._text_widget().viewport())

    # ------------------------------------------------------------------ definitions of terms
    _shown_terms: list = []

    def words_at(self, pos, then) -> None:
        widget = self._text_widget()
        view = widget.viewport()
        at = view.mapFromGlobal(pos)
        if not view.rect().contains(at) or self._note_at(at) >= 0:                      # a note comes first
            then(None)
            return
        cursor = widget.cursorForPosition(at)
        text, start = cursor.block().text(), cursor.block().position()
        for word in re.finditer(r"\S+", text):
            first, last = (start + _units(text, n) for n in word.span())
            if not first <= cursor.position() <= last:
                continue
            ends = []
            for n in (first, last):
                cursor.setPosition(n)
                ends.append(widget.cursorRect(cursor))
            rect = ends[0].united(ends[1])                              # (a word is on one line, unless it is wider than the window)
            if rect.contains(at):
                before, after = text[:word.start()].split()[-AROUND:], text[word.end():].split()[:AROUND]
                then([*before, word.group(), *after], len(before), QRect(view.mapToGlobal(rect.topLeft()), rect.size()))
                return
        then(None)

    def show_terms(self, on: bool) -> None:
        self._shown_terms = []
        widget = self._text_widget()
        if on and self.terms:
            block = widget.cursorForPosition(QPoint(0, 0)).block()
            last = widget.cursorForPosition(widget.viewport().rect().bottomRight()).position()
            while block.isValid() and block.position() <= last:
                text = block.text()
                words = list(re.finditer(r"\S+", text))
                self._shown_terms += [{"start": block.position() + _units(text, words[m.first].start()), "end": block.position() + _units(text, words[m.last].end())}
                                      for m in self.terms.all_in([w.group() for w in words])]
                block = block.next()
        self._repaint_highlights()

    def last_section_in_sight(self, sections):
        widget = self._text_widget()
        return section_at_position(widget.document(), widget.cursorForPosition(widget.viewport().rect().bottomRight()).position(), sections)

    def eventFilter(self, obj, event) -> bool:
        kind = event.type()
        if kind == QEvent.Type.ToolTip:
            at = self._note_at(event.pos())
            if at >= 0:
                QToolTip.showText(event.globalPos(), self.note_tip(self._highlights[at]), obj)
                return True
        elif kind == QEvent.Type.MouseButtonRelease and event.button() == Qt.MouseButton.LeftButton:
            pos, widget = event.position().toPoint(), self._text_widget()
            at = self._note_at(pos)
            if at >= 0 and not widget.textCursor().hasSelection() and not widget.anchorAt(pos):
                self.open_note(at)
        return super().eventFilter(obj, event)

    def highlight_at(self, pos) -> int:
        """Index of the highlight under a point of the text widget's viewport, else -1."""
        at = self._text_widget().cursorForPosition(pos).position()
        return self._first([(i, h) for i, h in enumerate(self.highlights()) if h["start"] <= at <= h["end"]])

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
            if item.get("color"):
                extra.format.setBackground(qcolour(item["color"]))
            if item.get("note") or item.get("bookmark"):
                extra.format.setUnderlineStyle(QTextCharFormat.UnderlineStyle.DotLine)
            extras.append(extra)
        for item in self._shown_terms:
            extra = QTextEdit.ExtraSelection()
            extra.cursor = self._cursor_for(widget.document(), item)
            extra.format.setBackground(QColor(66, 133, 244, 45))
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

        self._show_marks([{"start": _units(text, r[0]), "end": _units(text, r[1]), "strong": bool(strong)}
                          for strong, r in enumerate(there[:2]) if r is not None])
        found(True)

    def go_to_highlight(self, item: dict) -> None:
        self._show_marks([{"start": item["start"], "end": item["end"], "strong": True}])

    def _show_marks(self, marks: list) -> None:
        widget = self._text_widget()
        self._mark_cited(marks)
        view, bar = widget.viewport().height(), widget.verticalScrollBar()
        start = QTextCursor(widget.document())
        start.setPosition(self._cited[-1]["start"])
        bar.setValue(bar.value() + widget.cursorRect(start).top() - view // 3)         # (the reader's own cursor stays)

    def export_highlighted(self, path: str) -> None:
        document = self._text_widget().document().clone()
        for item in (h for h in self.highlights() if h.get("color")):
            colour = QTextCharFormat()
            colour.setBackground(QColor(COLOURS.get(item["color"], COLOURS["yellow"])))
            self._cursor_for(document, item).mergeCharFormat(colour)
        self._append_notes(document)
        writer = QPdfWriter(path)
        writer.setPageSize(QPageSize(QPageSize.PageSizeId.A4))
        document.print_(writer)

    def _append_notes(self, document) -> None:
        """Notes as numbered pages at the end, with the numbers at their places."""
        notes = [h for h in self.notes_in_order() if h.get("note")]
        if not notes:
            return
        number = QTextCharFormat()
        number.setVerticalAlignment(QTextCharFormat.VerticalAlignment.AlignSuperScript)
        number.setForeground(QColor("#c0392b"))
        for n, item in sorted(enumerate(notes, 1), key=lambda x: x[1]["end"], reverse=True):       # from the end: the places before stay right
            place = self._cursor_for(document, item)
            place.setPosition(place.selectionEnd())
            place.insertText(f"[{n}]", number)
        write_notes(document, notes)


def write_notes(document: QTextDocument, notes: Sequence[dict]) -> None:
    """The numbered notes, on a new page at the end of ``document``."""
    end = QTextCursor(document)
    end.movePosition(QTextCursor.MoveOperation.End)
    new_page, plain, title = QTextBlockFormat(), QTextBlockFormat(), QTextCharFormat()
    new_page.setPageBreakPolicy(QTextFormat.PageBreakFlag.PageBreak_AlwaysBefore)
    plain.setTopMargin(10)
    title.setFontWeight(QFont.Weight.Bold)
    if document.isEmpty():
        end.setCharFormat(title)
    else:
        end.insertBlock(new_page, title)
    end.insertText("Notes", title)
    for n, item in enumerate(notes, 1):
        end.insertBlock(plain, QTextCharFormat())
        note = item["note"].strip().replace("\n", "\u2028")                # line breaks, not new paragraphs
        end.insertText(f"[{n}] ", title)
        end.insertText(f"\u201c{marked(item)}\u201d\u2028{note}", QTextCharFormat())
