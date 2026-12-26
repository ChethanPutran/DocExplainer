"""The table of contents of documents shown as text: their headings, and where each one starts."""
from __future__ import annotations

import re
from typing import List

from PySide6.QtCore import QPoint
from PySide6.QtGui import QTextCursor

from ..base.base_viewer import OutlineItem

_MARKDOWN = re.compile(r"(#{1,6})\s+(.+?)\s*#*$")


class TextOutline:
    """For viewers around a QTextEdit (``_text_widget``). A place is ``(character position,)``."""

    def outline(self) -> List[OutlineItem]:
        markdown = self.current_path.lower().endswith((".md", ".markdown"))
        items, code = [], False
        block = self._text_widget().document().begin()
        while block.isValid():
            text, level = block.text().strip(), block.blockFormat().headingLevel()
            if markdown:                                # shown as written, so the headings are the lines with a #
                code ^= text.startswith(("```", "~~~"))
                found = None if code else _MARKDOWN.match(text)
                text, level = (found[2], len(found[1])) if found else ("", 0)
            if level and text:
                items.append(OutlineItem(" ".join(text.split()), level, (block.position(),)))
            block = block.next()
        return items

    def place(self) -> tuple:
        view = self._text_widget()
        return (view.cursorForPosition(QPoint(12, view.viewport().height() // 4)).position(),)

    def go_to_place(self, place: tuple) -> bool:
        view = self._text_widget()
        cursor = QTextCursor(view.document())
        cursor.setPosition(min(max(0, int(place[0])), max(0, view.document().characterCount() - 1)))
        view.setTextCursor(cursor)
        bar = view.verticalScrollBar()
        bar.setValue(bar.value() + view.cursorRect(cursor).center().y() - view.viewport().height() // 4)
        return True

    def go_to_outline(self, item: OutlineItem) -> bool:
        view = self._text_widget()
        block = view.document().findBlock(item.place[0])
        cursor = QTextCursor(block)                     # questions are about the section the cursor is in, so it goes
        cursor.movePosition(QTextCursor.MoveOperation.EndOfBlock)       # after the heading, not in front of it
        view.setTextCursor(cursor)
        view.verticalScrollBar().setValue(int(view.document().documentLayout().blockBoundingRect(block).y()))
        return True
