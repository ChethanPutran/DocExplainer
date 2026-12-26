"""The panel left of the document: small pictures of its pages, its table of contents, or the notes in it. The first two follow the reader."""
from __future__ import annotations

from typing import Optional

from PySide6.QtCore import QSize, Qt, QTimer
from PySide6.QtGui import QColor, QIcon, QPainter, QPixmap
from PySide6.QtWidgets import (QAbstractItemView, QButtonGroup, QHBoxLayout, QHeaderView, QLabel, QListView, QListWidget,
                               QListWidgetItem, QStackedWidget, QToolButton, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget)

from ...styles.icons import icon
from .notes_list import NotesList

PAGES, LIST, NOTES = 0, 1, 2
_ITEM = Qt.ItemDataRole.UserRole


class ContentsPanel(QWidget):
    THUMB = QSize(120, 156)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.viewer = None
        self._wanted = LIST                             # what the reader chose; a document without pages shows the list
        self._clicked = None                            # (tree item, place it led to)
        self._drawn = set()

        self.pages = QListWidget()
        self.pages.setViewMode(QListView.ViewMode.IconMode)
        self.pages.setResizeMode(QListView.ResizeMode.Adjust)
        self.pages.setMovement(QListView.Movement.Static)
        self.pages.setUniformItemSizes(True)
        self.pages.setIconSize(self.THUMB)
        self.pages.setSpacing(6)
        self.pages.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)

        self.tree = QTreeWidget()
        self.tree.setColumnCount(2)
        self.tree.setHeaderHidden(True)
        self.tree.setIndentation(16)
        self.tree.setTextElideMode(Qt.TextElideMode.ElideRight)
        self.tree.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.tree.setExpandsOnDoubleClick(False)
        header = self.tree.header()
        header.setStretchLastSection(False)
        header.setMinimumSectionSize(10)
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)

        self.note = QLabel()
        self.note.setWordWrap(True)
        self.note.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.note.setMargin(16)
        self.stack = QStackedWidget()
        self.notes = NotesList()
        for w in (self.pages, self.tree, self.note, self.notes):
            self.stack.addWidget(w)

        self.pages_button, self.list_button, self.notes_button = QToolButton(), QToolButton(), QToolButton()
        group, row = QButtonGroup(self), QHBoxLayout()
        row.setContentsMargins(8, 6, 8, 6)
        for view, button, name, tip in ((PAGES, self.pages_button, "grid", "Pages"),
                                        (LIST, self.list_button, "outline", "Table of contents"),
                                        (NOTES, self.notes_button, "note", "Notes and highlights")):
            button.setIcon(icon(name))
            button.setIconSize(QSize(20, 20))
            button.setToolTip(tip)
            button.setAccessibleName(tip)
            button.setCheckable(True)
            button.clicked.connect(lambda _=False, v=view: self.show_view(v))
            group.addButton(button)
            row.addWidget(button)
        row.addStretch()

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        root.addWidget(self.stack, 1)
        root.addLayout(row)

        self._draw_timer = QTimer(self)                 # one page at a time, so a long document never holds up the window
        self._draw_timer.setSingleShot(True)
        self._draw_timer.timeout.connect(self._draw_next)
        self.pages.verticalScrollBar().valueChanged.connect(lambda _: self._draw_timer.start())
        # clicks and Enter only: following the reader also changes the current item, and must not move the document
        self.pages.itemClicked.connect(self._open_page)
        self.pages.itemActivated.connect(self._open_page)
        self.tree.itemClicked.connect(self._open_item)
        self.tree.itemActivated.connect(self._open_item)
        self.set_viewer(None)

    # ------------------------------------------------------------------ what is shown
    def set_viewer(self, viewer) -> None:
        if self.viewer is not None and self.viewer is not viewer:
            try:
                self.viewer.moved.disconnect(self._follow)
                self.viewer.pages_changed.disconnect(self.refresh)
                self.viewer.highlights_changed.disconnect(self.notes.refresh)
            except (RuntimeError, TypeError):           # its tab was closed
                pass
        if viewer is not None and viewer is not self.viewer:
            viewer.moved.connect(self._follow)
            viewer.pages_changed.connect(self.refresh)
            viewer.highlights_changed.connect(self.notes.refresh)
        self.viewer = viewer
        self.refresh()

    def refresh(self) -> None:
        """Read the document's pages and contents again (it changed, or pages were unlocked)."""
        self._clicked, self._drawn = None, set()
        self._fill_pages()
        self._fill_tree()
        self.notes.set_viewer(self.viewer)
        self._choose()
        self._follow()

    def show_view(self, view: int) -> None:
        self._wanted = view
        self._choose()
        self._follow()

    def _choose(self) -> None:
        has_pages = self.pages.count() > 0
        self.pages_button.setEnabled(has_pages)
        self.list_button.setEnabled(self.viewer is not None)
        self.notes_button.setEnabled(self.viewer is not None)
        view = LIST if self._wanted == PAGES and not has_pages else self._wanted
        (self.pages_button, self.list_button, self.notes_button)[view].setChecked(True)
        self.note.setText("Open a document to see its contents." if self.viewer is None
                          else "This document has no table of contents.")
        self.stack.setCurrentWidget(self.pages if view == PAGES else self.notes if view == NOTES else
                                    self.tree if self.tree.topLevelItemCount() else self.note)
        self._draw_timer.start()

    def _fill_pages(self) -> None:
        self.pages.clear()
        blank = QPixmap(self.THUMB)
        blank.fill(QColor("#e4e4e4"))
        for i in range(self.viewer.page_count() if self.viewer else 0):
            item = QListWidgetItem(QIcon(blank), str(i + 1))
            item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            if not self.viewer.is_open_page(i + 1):
                item.setIcon(icon("lock"))
                item.setToolTip("Locked until you finish the pages before it")
                item.setFlags(Qt.ItemFlag.NoItemFlags)
                self._drawn.add(i)
            self.pages.addItem(item)

    def _fill_tree(self) -> None:
        self.tree.clear()
        above = []                                      # (depth, item) from the top level down to the last one added
        for entry in self.viewer.outline() if self.viewer else []:
            while above and above[-1][0] >= entry.depth:
                above.pop()
            item = QTreeWidgetItem(above[-1][1] if above else self.tree,
                                   [entry.title, str(entry.page) if entry.page else ""])
            item.setData(0, _ITEM, entry)
            item.setToolTip(0, entry.title)
            item.setTextAlignment(1, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            if entry.page and not self.viewer.is_open_page(entry.page):
                item.setDisabled(True)
                item.setToolTip(0, f"{entry.title}\nLocked until you finish the pages before it")
            above.append((entry.depth, item))
        self.tree.expandAll()

    # ------------------------------------------------------------------ the pictures of the pages
    def _draw_next(self) -> None:
        """Draw the first page in sight that has no picture yet."""
        if self.viewer is None or not self.pages.isVisible():
            return
        sight = self.pages.viewport().rect()
        for i in range(self.pages.count()):
            item = self.pages.item(i)
            if i in self._drawn or not self.pages.visualItemRect(item).intersects(sight):
                continue
            self._drawn.add(i)
            picture = self.viewer.page_picture(i + 1, self.THUMB, self.devicePixelRatioF())
            if picture is not None:
                painter = QPainter(picture)
                painter.setPen(QColor("#9aa0a6"))
                size = picture.deviceIndependentSize().toSize()
                painter.drawRect(0, 0, size.width() - 1, size.height() - 1)
                painter.end()
                shown = QIcon(picture)
                shown.addPixmap(picture, QIcon.Mode.Selected)       # or Qt tints the current page
                item.setIcon(shown)
            self._draw_timer.start()
            return

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._draw_timer.start()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self._follow()
        self._draw_timer.start()

    # ------------------------------------------------------------------ moving
    def _open_page(self, item: QListWidgetItem) -> None:
        self.viewer.go_to_page(self.pages.row(item) + 1)

    def _open_item(self, item: QTreeWidgetItem, _column: int = 0) -> None:
        entry = item.data(0, _ITEM)
        if entry.place is None or item.isDisabled():
            return
        self.viewer.go_to_outline(entry)
        self._clicked = (item, self.viewer.place())     # near the end the document cannot scroll that far: keep the choice
        self._mark(item)

    def _follow(self) -> None:
        """Mark the page and the heading the reader is at."""
        if self.viewer is None or not self.isVisible():
            return
        if self.stack.currentWidget() is self.pages:
            item = self.pages.item(self.viewer.get_current_page() - 1)
            if item is not None and item is not self.pages.currentItem():
                self.pages.setCurrentItem(item)
        elif self.stack.currentWidget() is self.tree:
            here = self.viewer.place()
            if self._clicked and self._clicked[1] == here:
                self._mark(self._clicked[0])
                return
            self._clicked = None
            self._mark(self._item_at(here))

    def _item_at(self, here: tuple) -> Optional[QTreeWidgetItem]:
        found, todo = None, [self.tree.topLevelItem(i) for i in reversed(range(self.tree.topLevelItemCount()))]
        while todo:
            item = todo.pop()
            place = item.data(0, _ITEM).place
            if place is not None and place <= here and (found is None or place >= found.data(0, _ITEM).place):
                found = item
            todo += [item.child(i) for i in reversed(range(item.childCount()))]
        return found

    def _mark(self, item: Optional[QTreeWidgetItem]) -> None:
        shown, up = item, item.parent() if item else None
        while up is not None:                           # inside a closed part, mark the part instead of opening it
            if not up.isExpanded():
                shown = up
            up = up.parent()
        if shown is None:
            self.tree.setCurrentItem(None)
        elif shown is not self.tree.currentItem() or not shown.isSelected():
            self.tree.setCurrentItem(shown)
