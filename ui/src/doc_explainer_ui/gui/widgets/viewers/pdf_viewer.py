import math
import os
import time
from typing import Optional

import pymupdf as fitz
from PySide6.QtWidgets import QApplication, QHBoxLayout, QVBoxLayout, QScrollArea, QLabel, QPushButton, QToolTip, QWidget
from PySide6.QtCore import QEvent, QPoint, QPointF, Qt, QRect, QRectF, QSize, QSizeF, QTimer, Signal
from PySide6.QtGui import QKeySequence, QPixmap, QImage, QPainter, QPen, QColor, QShortcut

from .document_viewer import DocumentViewer
from ..base.base_viewer import OutlineItem
from ..common.ribbon import RibbonRail
from .highlights import COLOURS, Highlights, cited_colour, qcolour
from .passage import find_passage
from ...base.exceptions import ViewerError
from ...styles.icons import icon, inline, pixmap
from ...utils.epub_book import about
from ...utils.layouts import clear_layout
from ...utils.terms import AROUND


class PDFViewer(Highlights, DocumentViewer):
    """PDF document viewer"""

    NOTE_ICON = 18                       # pixels, at every zoom
    POINT = 6                            # points around the place of a note that is on no words

    page_memory_mb = 0                   # for pages out of sight (documents.page_memory_mb)
    REGIONS_RETRY = 30.0                 # seconds until a page is asked for again when nothing came
    regions_wanted = Signal(int)         # the equations and figures of this page (from 1) are not known yet
    page_finished = Signal(int)          # the reader says they are done with the last unlocked page
    
    def __init__(self, parent=None, signals=None):
        super().__init__(parent, signals)
        self.doc = None
        self.current_page_index = 0
        self.current_zoom = 1.0
        self.zoom = self._points_to_pixels(1.0)     # logical pixels per PDF point
        self._ratio = 0.0                           # device pixels per logical one, when last drawn
        self._find_key, self._hits, self._find_index = None, [], -1
        self.unlocked: Optional[int] = None          # pages 1..unlocked are shown; None = all of them
        self._unlocking = False
        self._words = {}                             # page index -> words in reading order
        self._clean = {}                             # page index -> the page as drawn, without marks; the last seen at the end
        self._rects = []                             # the size of each page, in points
        self._marked = set()                         # pages that show marks now
        self._selection = None                       # (page index, first word, last word)
        self._anchor = None
        self._pointed = None                         # (page index, rects) of the highlight chosen in the list, for a while
        self._shown_terms = {}                       # page index -> rects, while the reader wants to see where terms are
        self._regions, self._regions_asked = {}, {}  # page index -> equations, figures and tables; -> when they were asked for
        self._framed = None                          # (page index, region) under the pointer
        self._sections = []                          # contents found by the server, for a PDF that has none
    
    def _setup_ui(self):
        """Setup PDF viewer UI"""
        self._draw_timer = QTimer(self)             # one page at a time, so scrolling through a long document stays smooth
        self._draw_timer.setSingleShot(True)
        self._draw_timer.timeout.connect(self._draw_next)
        layout = QVBoxLayout()
        layout.setContentsMargins(0, 0, 0, 0)
        
        # Scroll area for pages
        self.scroll_area = QScrollArea()
        self.scroll_area.setWidgetResizable(True)
        
        # Container for pages
        self.pages_container = QWidget()
        self.pages_layout = QVBoxLayout(self.pages_container)
        self.pages_layout.setAlignment(Qt.AlignTop)
        
        self.scroll_area.setWidget(self.pages_container)
        self.scroll_area.verticalScrollBar().valueChanged.connect(self._on_scrolled)
        self.scroll_area.verticalScrollBar().rangeChanged.connect(self._on_range)          # the pages got their size
        self.rail = RibbonRail()
        self.rail.page_chosen.connect(self.go_to_page)
        beside = QHBoxLayout()
        beside.setSpacing(0)
        beside.addWidget(self.rail)
        beside.addWidget(self.scroll_area, 1)
        layout.addLayout(beside)
        
        self.setLayout(layout)
        self._attach_context_menu(self.scroll_area)
        self._attach_zoom(self.scroll_area)
        QShortcut(QKeySequence.StandardKey.Copy, self, self._copy, context=Qt.ShortcutContext.WidgetWithChildrenShortcut)
        self.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
    
    def _on_scrolled(self, value: int) -> None:
        """The current page is the one a third of the way down the view."""
        line = value + self.scroll_area.viewport().height() // 3
        for i in range(self.pages_layout.count()):
            container = self.pages_layout.itemAt(i).widget()
            if container is not None and container.y() <= line:
                self.current_page = i + 1
            else:
                break
        self._draw_timer.start()
        self.show_ribbon(self.rail.mark)
        self.moved.emit()

    def _on_range(self, *_) -> None:
        self._draw_timer.start()
        self.moved.emit()

    def load(self, path: str) -> bool:
        """Load PDF document"""
        try:
            self.doc = fitz.open(path)
            self._words, self._selection, self._sections = {}, None, []
            self._regions, self._regions_asked, self._framed = {}, {}, None
            self._rects = [self.doc.load_page(i).rect for i in range(len(self.doc))]
            self.current_path = path
            self._render_pages()
            self._load_highlights(path)
            self._repaint_highlights()
            self.document_loaded.emit(self.doc_id)
            return True
        except Exception as e:
            raise ViewerError(f"Failed to load PDF: {e}") from e
    
    def find(self, text: str, forward: bool = True, case_sensitive: bool = False) -> bool:
        """Search every page; matches are painted on the pages and the view jumps to the current one."""
        if not self.doc:
            return False
        key = (text, case_sensitive)
        if key != getattr(self, "_find_key", None):
            self._find_key, self._find_index = key, -1
            hits = []
            for i in range(self._shown_pages()):
                page = self.doc.load_page(i)
                found = page.search_for(text)
                if found and case_sensitive:
                    source = page.get_text()
                    found = found if text in source else []
                hits += [(i, r) for r in found]
            self._hits = hits
        if not self._hits:
            self.clear_find()
            return False
        step = 1 if forward else -1
        self._find_index = (self._find_index + step) % len(self._hits)
        self._paint_hits()
        page_index, rect = self._hits[self._find_index]
        container = self.pages_layout.itemAt(page_index).widget()
        self.scroll_area.verticalScrollBar().setValue(max(0, container.y() + int(rect.y0 * self.zoom) - 80))
        self.current_page = page_index + 1
        return True

    def _marks(self) -> dict:
        """page index -> what is marked on it: highlights, find matches and the selected text."""
        by_page = {}
        for item in self.highlights():
            if item.get("note") or item.get("bookmark"):
                by_page.setdefault(item["page"], [])                    # its icon is drawn, also without a colour
            if not item.get("color"):
                continue
            for rect in item["rects"]:
                by_page.setdefault(item["page"], []).append((fitz.Rect(rect), qcolour(item["color"])))
        for n, (i, r) in enumerate(self._hits):
            by_page.setdefault(i, []).append((r, QColor(255, 140, 0, 120) if n == self._find_index else QColor(255, 235, 0, 110)))
        if self._selection:
            page, first, last = self._selection
            for word in self._page_words(page)[first:last + 1]:
                by_page.setdefault(page, []).append((fitz.Rect(word[:4]), QColor(66, 133, 244, 90)))
        for page, first, last, strong in self._cited:
            by_page.setdefault(page, []).extend((rect, cited_colour(strong)) for rect in self._line_rects(page, first, last))
        for page, rects in self._shown_terms.items():
            by_page.setdefault(page, []).extend((rect, QColor(66, 133, 244, 45)) for rect in rects)
        if self._framed:
            by_page.setdefault(self._framed[0], [])
        if self._pointed:
            page, rects = self._pointed
            by_page.setdefault(page, []).extend((fitz.Rect(r), cited_colour(True)) for r in rects)
        return by_page

    def _paint_hits(self):
        """Show the marks. Only drawn pages whose marks appear or disappear are touched, on a copy of the drawn page:
        rendering the PDF again for every mouse movement made selecting text crawl."""
        by_page = self._marks()
        for i in set(by_page) | self._marked:
            if i in self._clean:
                self._paint(i, by_page.get(i, ()))
        self._marked = set(by_page)

    def _paint(self, i: int, marks) -> None:
        pix = QPixmap(self._clean[i])
        icons = self._note_icons(i)
        frame = self._framed[1]["bbox"] if self._framed and self._framed[0] == i else None
        if marks or icons or frame:
            painter = QPainter(pix)
            for r, colour in marks:
                painter.fillRect(int(r.x0 * self.zoom), int(r.y0 * self.zoom), int((r.x1 - r.x0) * self.zoom),
                                 int((r.y1 - r.y0) * self.zoom), colour)
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            if frame:
                x0, y0, x1, y1 = (v * self.zoom for v in frame)
                painter.setPen(QPen(QColor(66, 133, 244, 170), 1.5))
                painter.drawRoundedRect(QRectF(x0 - 4, y0 - 4, x1 - x0 + 8, y1 - y0 + 8), 4, 4)
            for at, box in icons:
                painter.setBrush(QColor(COLOURS.get(self._highlights[at].get("color"), COLOURS["yellow"])))
                painter.setPen(QPen(QColor("#5a6b8c"), 1))
                painter.drawRoundedRect(box, 3, 3)
                painter.drawPixmap(box.adjusted(2, 2, -2, -2), pixmap("note" if self._highlights[at].get("note") else "bookmark", 48, "#333333"), QRectF(0, 0, 48, 48))
            painter.end()
        self._label(i).setPixmap(pix)

    def _note_icons(self, page: int) -> list:
        """[(index of the highlight, where its icon is on the drawn page)]: at the right end of its first line."""
        icons, sheet, side = [], self._size(page), self.NOTE_ICON
        for at, item in enumerate(self.highlights()):
            if item["page"] != page or not (item.get("note") or item.get("bookmark")):
                continue
            x0, y0, x1, _ = item["rects"][0]
            x, y = (x0 * self.zoom, y0 * self.zoom) if item.get("point") else (x1 * self.zoom + 2, y0 * self.zoom)
            box = QRectF(max(0.0, min(x, sheet.width() - side)), max(0.0, min(y, sheet.height() - side)), side, side)
            while any(box.intersects(other) for _, other in icons) and box.bottom() + side <= sheet.height():
                box.translate(0, side)                                  # two notes at the same place: one below the other
            icons.append((at, box))
        return icons

    def _note_at(self, page: int, pos) -> int:
        """Index of the note whose icon is under a point of the page's label, else -1."""
        label, sheet = self._label(page), self._size(page)
        point = QPointF(pos) - QPointF((label.width() - sheet.width()) / 2, (label.height() - sheet.height()) / 2)
        return next((at for at, box in self._note_icons(page) if box.contains(point)), -1)

    # ------------------------------------------------------------------ which pages are drawn
    def _size(self, index: int) -> QSizeF:
        """Of a drawn page, in logical pixels."""
        return QSizeF(self._rects[index].width * self.zoom, self._rects[index].height * self.zoom)

    def _in_sight(self) -> list:
        count = min(self.pages_layout.count(), self._shown_pages())
        frames = [self.pages_layout.itemAt(i).widget() for i in range(count)]
        if not count or not self.isVisible() or (count > 1 and frames[-1].y() == 0):        # not laid out yet
            return [min(self.current_page, count) - 1] if count else []
        top = self.scroll_area.verticalScrollBar().value()
        bottom = top + self.scroll_area.viewport().height()
        return [i for i, f in enumerate(frames) if f.y() < bottom and f.y() + f.height() > top]

    def _draw_next(self) -> None:
        """Draw one page that is in sight, or next to it, and drop the ones seen longest ago when they take too much."""
        sight = self._in_sight() if self.doc else []
        if not sight:
            return
        near = [i for i in (sight[-1] + 1, sight[0] - 1) if 0 <= i < min(self.pages_layout.count(), self._shown_pages())]
        for i in sight + near:
            if i not in self._clean:
                self._draw(i)
                self._draw_timer.start()
                break
            self._clean[i] = self._clean.pop(i)                     # seen just now
        else:                                                       # all drawn, so the pages have their places by now
            self._ask_for_regions(sight)
        self._drop_pages(sight + near, self.page_memory_mb * 1024 * 1024)

    # ------------------------------------------------------------------ equations, figures and tables
    def _ask_for_regions(self, pages) -> None:
        now = time.monotonic()
        for i in pages if self.doc_id else ():
            if i not in self._regions and now - self._regions_asked.get(i, -self.REGIONS_RETRY) >= self.REGIONS_RETRY:
                self._regions_asked[i] = now
                self.regions_wanted.emit(i + 1)

    def set_regions(self, page: int, regions: list) -> None:
        self._regions[page - 1] = regions

    def region_at(self, pos) -> Optional[dict]:
        page = self._page_at(pos) - 1
        if not self.doc or not 0 <= page < self._shown_pages():
            return None
        point = self._to_page(page, pos)
        return self._region_under(page, point.x, point.y)

    def _region_under(self, page: int, x: float, y: float) -> Optional[dict]:
        inside = [r for r in self._regions.get(page, ()) if r["bbox"][0] <= x <= r["bbox"][2] and r["bbox"][1] <= y <= r["bbox"][3]]
        return min(inside, key=lambda r: (r["bbox"][2] - r["bbox"][0]) * (r["bbox"][3] - r["bbox"][1]), default=None)

    def _frame(self, page: Optional[int], pos=None) -> None:
        """A thin frame around what the pointer is on."""
        region = None
        if page is not None and self._regions.get(page):
            label, size = self._label(page), self._size(page)
            region = self._region_under(page, (pos.x() - (label.width() - size.width()) / 2) / self.zoom,
                                        (pos.y() - (label.height() - size.height()) / 2) / self.zoom)
        framed = (page, region) if region else None
        if framed != self._framed:
            self._framed = framed
            self._paint_hits()

    def region_picture(self, region: dict) -> Optional[bytes]:
        page = region["page"] - 1
        if not self.doc or not 0 <= page < len(self.doc):
            return None
        x0, y0, x1, y1 = region["bbox"]
        clip = fitz.Rect(x0 - 6, y0 - 6, x1 + 6, y1 + 6) & self.doc[page].rect
        if clip.is_empty:
            return None
        scale = min(4.0, self.SNIP_MAX_SIDE / max(clip.width, clip.height))
        return self.doc[page].get_pixmap(matrix=fitz.Matrix(scale, scale), clip=clip).tobytes("png")

    def _draw(self, index: int) -> None:
        self._clean[index] = self._page_pixmap(index)
        self._paint(index, self._marks().get(index, ()))

    def _drop_pages(self, keep, allowed: int) -> None:
        out_of_sight = [i for i in self._clean if i not in keep]
        size = {i: p.width() * p.height() * p.depth() // 8 for i, p in self._clean.items() if i not in keep}
        used = sum(size.values())
        for i in out_of_sight:                                      # the one seen longest ago first
            if used <= allowed:
                break
            del self._clean[i]
            self._label(i).clear()
            used -= size[i]

    def suspend(self) -> None:
        self._draw_timer.stop()
        self._drop_pages([self.current_page - 1], 0)

    def resume(self) -> None:
        self._draw_timer.start()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._draw_timer.start()

    def _before_restore(self, state) -> None:
        self.unlocked, self._unlocking, self.doc_id, self.current_page = state.unlocked, state.unlocking, state.doc_id, state.page
        self.current_zoom, self.zoom = state.zoom, self._points_to_pixels(state.zoom)

    def clear_find(self) -> None:
        self._find_key, self._hits = None, []
        if self.doc and self.pages_layout.count():
            self._paint_hits()

    def _page_pixmap(self, index: int) -> QPixmap:
        # drawn with as many pixels as the screen really has, or a scaled (HiDPI) screen stretches it into a blur
        self._ratio = self.devicePixelRatioF()
        scale = self.zoom * self._ratio
        pix = self.doc.load_page(index).get_pixmap(matrix=fitz.Matrix(scale, scale), alpha=False)
        out = QPixmap.fromImage(QImage(pix.samples, pix.width, pix.height, pix.stride, QImage.Format_RGB888).copy())
        out.setDevicePixelRatio(self._ratio)
        return out

    def _points_to_pixels(self, zoom: float) -> float:
        """100% = the page at its printed size on this screen (a point is 1/72 inch, a screen pixel usually 1/96)."""
        return zoom * self.logicalDpiX() / 72.0

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self._draw_timer.start()
        if self.doc and self._ratio and abs(self.devicePixelRatioF() - self._ratio) > 0.01:
            self._redraw()

    def _render_pages(self):
        """A frame of the right size for every page, so that places and links work; the pages in it are drawn when they come into sight."""
        # Clear existing pages
        self._clear_pages()
        of_copy = f" of {len(self.doc)} in this copy" if about(self.doc.name) else ""       # (a book in print has other pages)
        
        for page_num in range(len(self.doc)):
            locked = page_num >= self._shown_pages()
            page_label = QLabel()
            page_label.setAlignment(Qt.AlignCenter)
            page_label.setFixedHeight(math.ceil(self._size(page_num).height()))
            page_label.setMinimumWidth(math.ceil(self._size(page_num).width()))
            if locked:                       # same size as the page, so nothing jumps when it unlocks
                page_label.setText(inline("lock", 20) + "&nbsp; Locked. Finish the page before to open this one.")
                page_label.setObjectName("lockedPage")
            else:
                page_label.installEventFilter(self)
                page_label.setCursor(Qt.CursorShape.IBeamCursor)
                self.hover.watch(page_label)                            # (the pointer also changes over the icon of a note)

            # Add page number label
            page_number = QLabel(f"Page {page_num + 1}" + of_copy)
            page_number.setAlignment(Qt.AlignCenter)
            page_number.setProperty("muted", True)

            # Container for page with number
            page_container = QWidget()
            page_container_layout = QVBoxLayout(page_container)
            page_container_layout.addWidget(page_number)
            page_container_layout.addWidget(page_label)
            if self.unlocked is not None and page_num + 1 == self.unlocked < len(self.doc):
                button = QPushButton(f"Processing page {self.unlocked + 1}..." if self._unlocking
                                     else f"I finished page {self.unlocked}: unlock page {self.unlocked + 1}")
                button.setIcon(icon("check"))
                button.setObjectName("finishPage")
                button.setEnabled(bool(self.doc_id) and not self._unlocking)
                button.clicked.connect(lambda _=False, n=self.unlocked: self.page_finished.emit(n))
                page_container_layout.addWidget(button, alignment=Qt.AlignCenter)

            self.pages_layout.addWidget(page_container)
        for i in self._in_sight():
            self._draw(i)
        self._draw_timer.start()

    # ------------------------------------------------------------------ locked pages
    def _shown_pages(self) -> int:
        total = len(self.doc) if self.doc else 0
        return total if self.unlocked is None else max(1, min(self.unlocked, total))

    def set_unlocked(self, pages: Optional[int], busy: bool = False) -> None:
        """Show pages 1..``pages`` (None = all). ``busy`` = the next page is being processed."""
        if self.doc and pages is not None and pages >= len(self.doc):
            pages = None
        self.unlocked, self._unlocking = pages, busy
        self._hits, self._find_key = [], None
        self._redraw()
        self.pages_changed.emit()

    # ------------------------------------------------------------------ pages and contents (the panel on the left)
    def page_count(self) -> int:
        return len(self.doc) if self.doc else 0

    def show_ribbon(self, mark: int) -> None:
        """``mark`` = the page up to which the reader has read (0 = not known)."""
        self.rail.show_place(self.page_count(), mark, self.current_page)

    def is_open_page(self, page: int) -> bool:
        return page <= self._shown_pages()

    def page_picture(self, page: int, size, ratio: float = 1.0) -> Optional[QPixmap]:
        if not self.doc or not 1 <= page <= self._shown_pages():
            return None
        sheet = self.doc.load_page(page - 1)
        scale = min(size.width() / sheet.rect.width, size.height() / sheet.rect.height) * ratio
        pix = sheet.get_pixmap(matrix=fitz.Matrix(scale, scale), alpha=False)
        out = QPixmap.fromImage(QImage(pix.samples, pix.width, pix.height, pix.stride, QImage.Format_RGB888).copy())
        out.setDevicePixelRatio(ratio)
        return out

    def outline(self) -> list:
        items, todo = [], [(self.doc.outline, 1)] if self.doc and self.doc.get_toc() else []
        while todo:                                      # (get_toc() measures some heights from the bottom of the page)
            entry, depth = todo.pop()
            if entry is None:
                continue
            page, y = entry.page + 1, entry.y
            inside = 1 <= page <= len(self.doc)
            place = (page, y if y and y > 0 else 0.0) if inside else None         # (an unknown height is NaN)
            items.append(OutlineItem(" ".join((entry.title or "").split()), depth, place, page if inside else None))
            todo += [(entry.next, depth), (entry.down, depth + 1)]
        return items or self._sections

    def set_sections(self, sections) -> None:
        """The headings the server found, as the contents of a PDF that comes without."""
        self._sections = [OutlineItem(s.title, s.depth, (s.page_start, 0.0), s.page_start, exact=False)
                          for s in sections if s.title.strip()]
        self.pages_changed.emit()

    def place(self) -> tuple:
        bar, view = self.scroll_area.verticalScrollBar(), self.scroll_area.viewport()
        line = bar.value() + view.height() // 4
        for i in reversed(range(self.pages_layout.count())):
            container = self.pages_layout.itemAt(i).widget()
            if container.y() <= line:
                return i + 1, max(0.0, (line - container.y() - self._label(i).y()) / self.zoom)
        return 1, 0.0

    def go_to_place(self, place: tuple) -> bool:
        page, y = int(place[0]), float(place[1])
        if not self.go_to_page(page):
            return False
        line = self.pages_layout.itemAt(page - 1).widget().y() + self._label(page - 1).y() + y * self.zoom
        self.scroll_area.verticalScrollBar().setValue(max(0, round(line) - self.scroll_area.viewport().height() // 4))
        return True

    def go_to_outline(self, item: OutlineItem) -> bool:
        page, y = item.place
        if not item.exact:
            return self.go_to_section(page, item.title)
        if not self.go_to_page(page):
            return False
        if y:
            self._scroll_to(page, y)
        return True

    def _scroll_to(self, page: int, y: float) -> None:
        """Put a height on a page (PDF points from its top) at the top of the view."""
        offset = self.pages_layout.itemAt(page - 1).widget().y() + self._label(page - 1).y() + y * self.zoom
        self.scroll_area.verticalScrollBar().setValue(max(0, int(offset) - 20))

    def set_doc_id(self, doc_id: str):
        super().set_doc_id(doc_id)
        self._regions_asked = {}
        self._draw_timer.start()
        if self.unlocked is not None:        # the button works once the document is ready
            self._redraw()

    def _redraw(self) -> None:
        """Render again, staying where the reader is."""
        if not self.doc:
            return
        bar = self.scroll_area.verticalScrollBar()
        value, page = bar.value(), self.current_page
        self._render_pages()
        self._paint_hits()
        self.pages_container.adjustSize()
        bar.setValue(value)
        self.current_page = page
        QTimer.singleShot(0, lambda: bar.setValue(value))

    def _snip_surface(self):
        return self.scroll_area.viewport()

    # ------------------------------------------------------------------ highlights
    def _repaint_highlights(self) -> None:
        if self.doc and self.pages_layout.count():
            self._paint_hits()

    def highlight_selection(self, colour: str = "yellow") -> None:
        if not self._selection:
            return
        Highlights.last_colour = colour
        self._add({**self._selected_place(), "color": colour})
        self._selection = None
        self._changed()

    def _selected_place(self) -> dict:
        page, first, last = self._selection
        return {"page": page, "rects": [[round(v, 2) for v in r] for r in self._line_rects(page, first, last)],
                "text": self.get_selected_text()}

    def _replaced(self, item: dict) -> list:
        """Only one of exactly the same words. Others lie on top of each other."""
        return [h for h in self.highlights() if h["page"] == item["page"] and h["rects"] == item["rects"] and not h.get("bookmark")]

    def _note_surface(self):
        return self.scroll_area.viewport()

    def _new_place(self, pos) -> Optional[dict]:
        """The selection, else the paragraph under ``pos``, else (on a figure or an empty spot) that point."""
        if self._selection:
            place, self._selection = self._selected_place(), None
            self._paint_hits()
            return place
        page = self._page_at(pos) - 1
        if not 0 <= page < self._shown_pages():
            return None
        at = self._to_page(page, pos)
        if not self._rects[page].contains(at):
            return None
        words = self._page_words(page)
        near = min(range(len(words)), key=lambda n: max(words[n][1] - at.y, 0, at.y - words[n][3]) * 4
                   + max(words[n][0] - at.x, 0, at.x - words[n][2]), default=None)
        if near is not None:
            first = last = near                                         # its block, as far as it is one piece in reading order
            while first > 0 and words[first - 1][5] == words[near][5]:
                first -= 1
            while last + 1 < len(words) and words[last + 1][5] == words[near][5]:
                last += 1
            lines = self._line_rects(page, first, last)
            around = fitz.Rect(lines[0])
            for line in lines[1:]:
                around |= line
            if around.contains(at):
                self._selection = (page, first, last)
                place, self._selection = self._selected_place(), None
                return place
        r = self.POINT
        return {"page": page, "point": True, "text": "", "rects": [[round(v, 2) for v in (at.x - r, at.y - r, at.x + r, at.y + r)]]}

    def _note_place(self, item: dict) -> QRect:
        page = item["page"]
        label, sheet = self._label(page), self._size(page)
        x0, y0, x1, y1 = item["rects"][0]
        corner = QPointF((label.width() - sheet.width()) / 2 + x0 * self.zoom, (label.height() - sheet.height()) / 2 + y0 * self.zoom)
        return QRect(label.mapTo(self, corner.toPoint()), QSizeF((x1 - x0) * self.zoom, (y1 - y0) * self.zoom).toSize())

    def _line_rects(self, page: int, first: int, last: int) -> list:
        """One bar per line, not one box per word."""
        lines = {}
        for w in self._page_words(page)[first:last + 1]:
            rect = fitz.Rect(w[:4])
            lines[w[5:7]] = lines[w[5:7]] | rect if w[5:7] in lines else rect
        return list(lines.values())

    def show_passage(self, page: int, passage: str, sentence: str, found) -> None:
        index, shown = page - 1, self._shown_pages()
        marks = []
        for pages in ([index], [index - 1, index, index + 1]):            # it can go over a page break
            there, complete = self._passage_on([i for i in pages if 0 <= i < shown], passage, sentence)
            marks = there or marks
            if complete:
                break
        if not marks:
            found(False)
            return
        self._mark_cited(marks)
        top = [self._line_rects(p, first, last)[0].y0 for p, first, last, _ in marks]
        place, sentence_at = (marks[0][0], top[0]), next(((m[0], y) for m, y in zip(marks, top) if m[3]), None)
        half = self.scroll_area.viewport().height() / 2
        if sentence_at and (sentence_at[0] != place[0] or (sentence_at[1] - place[1]) * self.zoom > half):
            place = sentence_at                                          # a long paragraph: its beginning would hide the sentence
        self.go_to_place((place[0] + 1, place[1]))
        found(True)

    def _passage_on(self, pages: list, passage: str, sentence: str) -> tuple:
        """([(page index, first word, last word, is it the sentence)] for each page with a part of the passage, is all of it there)."""
        words = [(p, n, w[4]) for p in pages for n, w in enumerate(self._page_words(p))]
        starts, text = [], ""
        for _, _, word in words:
            starts.append(len(text))
            text += word + " "
        there = find_passage(text, passage, sentence)
        marks = []
        for strong, part in enumerate(there[:2] if there else ()):
            if part is None:
                continue
            on = {}
            for (p, n, word), at in zip(words, starts):
                if at < part[1] and at + len(word) > part[0]:
                    on.setdefault(p, []).append(n)
            marks += [(p, numbers[0], numbers[-1], bool(strong)) for p, numbers in on.items()]
        return marks, there is not None and there.complete

    def highlight_at(self, pos) -> int:
        """Index of the highlight under a point of the scroll area's viewport, else -1."""
        page = self._page_at(pos) - 1
        if not 0 <= page < self._shown_pages():
            return -1
        at = self._to_page(page, pos)
        return self._first([(i, item) for i, item in reversed(list(enumerate(self.highlights())))
                            if item["page"] == page and any(fitz.Rect(r).contains(at) for r in item["rects"])])

    def _order(self, item: dict) -> tuple:
        """By words, so that a column is read to its end before the next one."""
        x, y = item["rects"][0][0], (item["rects"][0][1] + item["rects"][0][3]) / 2
        words = self._page_words(item["page"])
        near = min(range(len(words)), key=lambda n: max(words[n][1] - y, 0, y - words[n][3]) * 4 + max(words[n][0] - x, 0, x - words[n][2]),
                   default=0)
        return item["page"], near, y

    def notes_in_order(self) -> list:
        shown = [h for h in self.highlights() if h["page"] < self._shown_pages()]           # not on pages that are still locked
        return sorted(shown, key=self._order)

    def go_to_highlight(self, item: dict) -> None:
        if self.go_to_place((item["page"] + 1, item["rects"][0][1])):
            self._pointed = (item["page"], item["rects"])
            self._mark_cited([])

    def _mark_cited(self, marks: list) -> None:
        if marks:
            self._pointed = None
        super()._mark_cited(marks)

    def clear_cited(self) -> None:
        if self._pointed:
            self._pointed = None
            self._repaint_highlights()
        super().clear_cited()

    def _to_page(self, page: int, pos) -> "fitz.Point":
        """A point of the scroll area's viewport as a point of ``page`` (which may lie outside it)."""
        label, shown = self._label(page), self._size(page)
        point = label.mapFrom(self.scroll_area.viewport(), pos)
        return fitz.Point((point.x() - (label.width() - shown.width()) / 2) / self.zoom,
                          (point.y() - (label.height() - shown.height()) / 2) / self.zoom)

    def capture(self, rect):
        """(PNG, page) of what is in ``rect``. Drawn from the PDF again, so small print stays readable."""
        page = self._page_at(rect.center()) - 1
        if 0 <= page < self._shown_pages():
            clip = fitz.Rect(self._to_page(page, rect.topLeft()), self._to_page(page, rect.bottomRight())) & self.doc[page].rect
            if not clip.is_empty:
                scale = min(4.0, self.SNIP_MAX_SIDE / max(clip.width, clip.height))
                return self.doc[page].get_pixmap(matrix=fitz.Matrix(scale, scale), clip=clip).tobytes("png"), page + 1
        return super().capture(rect)

    def export_highlighted(self, path: str) -> None:
        """A copy of the PDF with the highlights as real annotations, readable by any PDF program."""
        if os.path.abspath(path) == os.path.abspath(self.current_path):
            raise ValueError("Choose another name: your original file is not overwritten.")
        with fitz.open(self.current_path) as copy:
            for item in self.highlights():
                page = copy[item["page"]]
                if not item.get("color"):                # a note on no words, or a bookmark
                    page.add_text_annot(fitz.Point(item["rects"][0][:2]) * page.derotation_matrix, item.get("note") or "Bookmark")
                    continue
                # (rects are in the page as displayed; annotations are stored in its unrotated coordinates)
                annot = page.add_highlight_annot([fitz.Rect(r) * page.derotation_matrix for r in item["rects"]])
                colour = COLOURS.get(item["color"], COLOURS["yellow"])
                annot.set_colors(stroke=[int(colour[i:i + 2], 16) / 255 for i in (1, 3, 5)])
                annot.set_info(content=item.get("note") or item.get("text", ""))
                annot.update()
            copy.save(path)

    # ------------------------------------------------------------------ selecting text (the page is a picture)
    def _label(self, index: int) -> QLabel:
        return self.pages_layout.itemAt(index).widget().layout().itemAt(1).widget()

    def _page_words(self, index: int) -> list:
        """``(x0, y0, x1, y1, word, block, ...)`` in reading order: down the left column, then the right."""
        if index not in self._words:
            page = self.doc.load_page(index)
            mid = page.rect.width / 2
            words = page.get_text("words")
            extent = {}                  # (block, line) -> where the line starts and ends
            for w in words:
                x0, x1 = extent.get(w[5:7], (w[0], w[2]))
                extent[w[5:7]] = (min(x0, w[0]), max(x1, w[2]))
            blocks = {}                      # a block can hold level lines of BOTH columns, so split it by side
            for w in words:
                x0, x1 = extent[w[5:7]]
                column = 0 if x1 <= mid + 8 else 1 if x0 >= mid - 8 else -1
                blocks.setdefault((w[5], column), []).append(w)

            def side(words):
                if max(w[2] for w in words) <= mid + 8:
                    return 0
                return 1 if min(w[0] for w in words) >= mid - 8 else -1

            ordered, band = [], []
            for words in sorted(blocks.values(), key=lambda b: (round(min(w[1] for w in b)), min(w[0] for w in b))) + [None]:
                if words is not None and side(words) >= 0:
                    band.append(words)
                    continue
                ordered += [w for b in sorted(band, key=side) for w in b]
                ordered += words or []
                band = []
            self._words[index] = ordered
        return self._words[index]

    def _word_at(self, index: int, pos) -> Optional[int]:
        """The word under (or nearest to) a point in the page's label."""
        label, words = self._label(index), self._page_words(index)
        shown = self._size(index)
        x = (pos.x() - (label.width() - shown.width()) / 2) / self.zoom
        y = (pos.y() - (label.height() - shown.height()) / 2) / self.zoom
        if not words:
            return None
        return min(range(len(words)), key=lambda n: (max(words[n][1] - y, 0, y - words[n][3]) * 4
                                                     + max(words[n][0] - x, 0, x - words[n][2])))

    def words_at(self, pos, then) -> None:
        inside = self.scroll_area.viewport()
        index = next((i for i in self._in_sight() if self._label(i).rect().contains(self._label(i).mapFromGlobal(pos))), None) \
            if self.doc and inside.rect().contains(inside.mapFromGlobal(pos)) else None
        near = None
        if index is not None and self._note_at(index, self._label(index).mapFromGlobal(pos)) < 0:       # a note comes first
            near = self._word_at(index, self._label(index).mapFromGlobal(pos))
        if near is None:
            then(None)
            return
        words, label, size = self._page_words(index), self._label(index), self._size(index)
        left, top = (label.width() - size.width()) / 2, (label.height() - size.height()) / 2
        x0, y0, x1, y1 = (v * self.zoom for v in words[near][:4])
        rect = QRect(label.mapToGlobal(QPoint(round(left + x0), round(top + y0))), QSize(max(1, round(x1 - x0)), max(1, round(y1 - y0))))
        if not rect.contains(pos):                                      # in the margin, or between the lines
            then(None)
            return
        near_words = [n for n in range(max(0, near - AROUND), min(len(words), near + AROUND + 1)) if words[n][5] == words[near][5]]      # one block
        then([words[n][4] for n in near_words], near_words.index(near), rect)

    def show_terms(self, on: bool) -> None:
        self._shown_terms = {}
        for i in self._in_sight() if on and self.terms and self.doc else ():
            words = self._page_words(i)
            self._shown_terms[i] = [rect for m in self.terms.all_in([w[4] for w in words]) for rect in self._line_rects(i, m.first, m.last)]
        self._paint_hits()

    def select(self, index: int, first: int, last: int) -> None:
        selection = (index, min(first, last), max(first, last))
        if selection != self._selection:                 # the mouse moves far more often than it changes word
            self._selection = selection
            self._paint_hits()

    def clear_selection(self) -> None:
        if self._selection:
            self._selection = None
            self._paint_hits()

    def eventFilter(self, obj, event):
        kinds = (QEvent.Type.MouseButtonPress, QEvent.Type.MouseMove, QEvent.Type.MouseButtonRelease,
                 QEvent.Type.MouseButtonDblClick)
        if self.doc and event.type() == QEvent.Type.ToolTip:
            index = next((i for i in range(self.pages_layout.count()) if self._label(i) is obj), None)
            at = self._note_at(index, event.pos()) if index is not None else -1
            if at >= 0:
                QToolTip.showText(event.globalPos(), self.note_tip(self._highlights[at]), obj)
                return True
        if event.type() == QEvent.Type.Leave and self._framed:
            self._frame(None)
        if self.doc and event.type() in kinds:
            index = next((i for i in range(self.pages_layout.count()) if self._label(i) is obj), None)
            if index is not None:
                left = Qt.MouseButton.LeftButton
                note = self._note_at(index, event.position())
                if event.type() == QEvent.Type.MouseMove and not event.buttons():
                    obj.setCursor(Qt.CursorShape.PointingHandCursor if note >= 0 else Qt.CursorShape.IBeamCursor)
                    self._frame(index if index < self._shown_pages() else None, event.position())
                    return True
                if event.type() == QEvent.Type.MouseButtonPress and event.button() == left and note >= 0:
                    self._anchor = None
                    self.open_note(note)
                    return True
                if event.type() == QEvent.Type.MouseButtonPress and event.button() == left:
                    self.setFocus()
                    self.clear_selection()
                    word = self._word_at(index, event.position())
                    self._anchor = None if word is None else (index, word)
                    self.current_page = index + 1
                    return True
                if event.type() == QEvent.Type.MouseMove and self._anchor and self._anchor[0] == index \
                        and event.buttons() & left:
                    self.select(index, self._anchor[1], self._word_at(index, event.position()))
                    return True
                if event.type() == QEvent.Type.MouseButtonDblClick and event.button() == left:
                    word = self._word_at(index, event.position())        # double click: the whole paragraph
                    if word is not None:
                        words = self._page_words(index)
                        same = [n for n, w in enumerate(words) if w[5] == words[word][5]]
                        self.select(index, same[0], same[-1])
                    return True
        return super().eventFilter(obj, event)

    def _copy(self) -> None:
        if self.get_selected_text():
            QApplication.clipboard().setText(self.get_selected_text())

    def _clear_pages(self):
        """Clear all rendered pages"""
        self._clean, self._marked = {}, set()
        self._anchor = None
        clear_layout(self.pages_layout)
    
    def clear(self) -> bool:
        """Clear document and free resources"""
        self.close_note()
        self._draw_timer.stop()
        if self.doc:
            self.doc.close()
            self.doc = None
        self._words, self._selection, self._hits, self._rects, self._cited, self._pointed = {}, None, [], [], [], None
        self._regions, self._regions_asked, self._framed = {}, {}, None

        self._clear_pages()
        self.current_path = ""
        self._highlights, self._store = [], None
        self.current_page = 1
        self.current_position = 0
        
        return True
    
    def _page_at(self, pos) -> int:
        """1-based page under a right click (``pos`` is in the scroll area's viewport), else the current page."""
        point = self.pages_container.mapFrom(self.scroll_area.viewport(), pos)
        for i in range(self.pages_layout.count()):
            w = self.pages_layout.itemAt(i).widget()
            if w is not None and w.geometry().contains(point):
                return i + 1
        return self.current_page

    def _edit_actions(self, menu) -> None:
        if self.get_selected_text():
            menu.addAction("Copy").triggered.connect(self._copy)

    def _context_target(self, pos):
        """The selected text if there is some, else the text of the page that was clicked (never a locked one)."""
        page = self._page_at(pos)
        if self.get_selected_text():
            self.current_page = self._selection[0] + 1
            return self.get_selected_text(), self.current_page, "selection"
        if page > self._shown_pages():
            return "", self.current_page, "page"
        text = self.doc.load_page(page - 1).get_text().strip() if self.doc and 1 <= page <= len(self.doc) else ""
        self.current_page = page
        return text, page, "page"

    @staticmethod
    def _squash(text: str) -> str:
        """Compare headings ignoring spaces and case: PDF text extraction often loses or adds spaces."""
        return "".join(ch for ch in text.lower() if ch.isalnum())

    def _heading_y(self, page: int, title: str) -> Optional[float]:
        """Vertical position (PDF points, from the top of the page) of the block that starts with the heading."""
        if not self.doc or not 1 <= page <= len(self.doc):
            return None
        wanted = self._squash(title)[:32]
        if len(wanted) < 3:
            return None
        for x0, y0, x1, y1, text, *_ in self.doc.load_page(page - 1).get_text("blocks"):
            if wanted in self._squash(text)[: len(wanted) + 40]:
                return y0
        return None

    def go_to_section(self, page: int, title: str) -> bool:
        """Scroll to the heading itself (several sections can share one page); the page top if it cannot be found."""
        if not self.go_to_page(page):
            return False
        y = self._heading_y(page, title)
        if y is not None:
            self._scroll_to(page, y)
        return True

    def go_to_page(self, page: int) -> bool:
        """Scroll to a 1-based page."""
        item = self.pages_layout.itemAt(page - 1) if 1 <= page <= self._shown_pages() else None
        if item is None or item.widget() is None:
            return False
        self.scroll_area.ensureWidgetVisible(item.widget(), 0, 0)
        self.scroll_area.verticalScrollBar().setValue(item.widget().y())
        self.current_page = page
        return True

    def get_selected_text(self) -> str:
        """The text the reader dragged over."""
        if not self.doc or not self._selection:
            return ""
        page, first, last = self._selection
        out = ""
        for word in self._page_words(page)[first:last + 1]:
            out = out[:-1] + word[4] if out.endswith("-") and word[4][:1].islower() else f"{out} {word[4]}".strip()
        return out
    
    def set_zoom(self, zoom: float):
        """Set zoom level"""
        self.current_zoom = zoom
        self.zoom = self._points_to_pixels(zoom)
        if self.doc:
            bar = self.scroll_area.verticalScrollBar()
            fraction = bar.value() / bar.maximum() if bar.maximum() else 0.0
            self._render_pages()
            self._paint_hits()
            self.pages_container.adjustSize()
            bar.setValue(int(fraction * bar.maximum()))
            QTimer.singleShot(0, lambda: bar.setValue(int(fraction * bar.maximum())))