"""A web page as the browser shows it (Qt WebEngine). The document is the cleaned copy that ``url_download`` saved; this
shows the live page, or that copy without a connection. A link opens in the same tab: ``left_page`` at once, and
``navigated`` when the reader stays on the new page. See docs/design/d05-web-pages.md.

What the app wants to know about the page is asked with small scripts and kept, because their answers come later while
the viewer interface answers at once.
"""
from __future__ import annotations

import json
import logging
import re
from typing import List, Optional

import pymupdf
import shiboken6
from PySide6.QtCore import QBuffer, QByteArray, QEvent, QIODevice, QPoint, QRect, QSize, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QCursor, QDesktopServices, QKeySequence, QPageSize, QPdfWriter, QShortcut, QTextDocument
from PySide6.QtWidgets import QApplication, QHBoxLayout, QLabel, QSizePolicy, QToolButton, QToolTip, QVBoxLayout

from ..base.base_viewer import OutlineItem, _WheelZoom
from .document_viewer import DocumentViewer
from .highlights import BOOKMARK_CHARS, CITED_MS, COLOURS, Highlights, cited_colour, write_notes
from ...styles.icons import icon
from ...utils.terms import words_around
from ...utils.url_download import source_of

logger = logging.getLogger(__name__)
STAY_MS = 1500                      # a page only passed through is not fetched and processed
ASK_MS = 150
CACHE_BYTES = 32 * 1024 * 1024      # in memory; pictures and scripts that several pages of a site share
_profile = None


def available() -> bool:
    """Whether the browser engine works here (it is a large library, so it is loaded only for the first web page)."""
    try:
        from PySide6 import QtWebEngineWidgets  # noqa: F401
        return True
    except ImportError as e:
        logger.warning("Web pages are shown in a simple form, because the browser engine is not available: %s", e)
        return False


# Runs in a world of its own: the page's scripts cannot see it. ``texts`` is the page's text with where each piece is.
_SCRIPT = r"""
(() => {
  if (window.dx) return;
  const clean = t => t.replace(/[\u200b\u00b6]/g, '').replace(/\s+/g, ' ').trim().replace(/\s*#$/, '');
  const top = e => e.getBoundingClientRect().top + scrollY;
  const texts = () => {
    const walk = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT, {acceptNode: n =>
      n.parentElement && n.parentElement.closest('script,style,noscript,template') ? NodeFilter.FILTER_REJECT : NodeFilter.FILTER_ACCEPT});
    const nodes = []; let all = '';
    while (walk.nextNode()) { nodes.push([all.length, walk.currentNode]); all += walk.currentNode.data; }
    return {nodes, all};
  };
  const offset = (t, node, at) => {
    const r = document.createRange(); r.setStart(node, at); r.collapse(true);
    for (const [start, n] of t.nodes) {
      if (n === node) return start + at;
      if (r.comparePoint(n, 0) >= 0) return start;
    }
    return t.all.length;
  };
  const range = (t, from, to) => {
    const r = document.createRange(); let begun = false;
    for (const [start, n] of t.nodes) {
      const end = start + n.data.length;
      if (!begun && from < end) { r.setStart(n, from - start); begun = true; }
      if (begun && to <= end) { r.setEnd(n, to - start); return r; }
    }
    return null;
  };
  const box = r => { const b = r.getBoundingClientRect(); return [b.left, b.top, b.width, b.height]; };
  const locate = (t, h) => {
    let best = -1, score = -1;
    for (let at = t.all.indexOf(h.text); h.text && at >= 0; at = t.all.indexOf(h.text, at + 1)) {
      const before = h.before || ''; let same = 0;
      while (same < before.length && before[before.length - 1 - same] === t.all[at - 1 - same]) same++;
      if (same > score) { best = at; score = same; }
    }
    return best;
  };
  const headings = () => {
    const main = document.querySelector('main, [role=main], article');
    const all = [...document.querySelectorAll('h1,h2,h3,h4')].filter(h => h.getClientRects().length && clean(h.textContent));
    const inside = main ? all.filter(h => main.contains(h)) : all;
    return inside.length ? inside : all;
  };
  const letters = text => {                        // as in passage.py
    let out = ''; const places = [];
    for (let i = 0; i < text.length; ) {
      const ch = String.fromCodePoint(text.codePointAt(i));
      for (const c of ch.normalize('NFKC').toLowerCase()) if (/[\p{L}\p{N}]/u.test(c)) { out += c; for (let k = 0; k < c.length; k++) places.push(i); }
      i += ch.length;
    }
    return {text: out, places};
  };
  const find = (text, wanted) => {
    const anchor = 30;
    if (wanted.length < 12) return null;
    const at = text.indexOf(wanted);
    if (at >= 0) return [at, at + wanted.length];
    if (wanted.length < 2 * anchor) return null;
    const start = text.indexOf(wanted.slice(0, anchor));
    if (start < 0) return null;
    const end = text.indexOf(wanted.slice(-anchor), start);
    return end >= 0 && end + anchor - start <= 1.5 * wanted.length + 200 ? [start, end + anchor]
      : [start, Math.min(text.length, start + wanted.length)];
  };
  window.dx = {
    ranges: [],
    cited(passage, sentence, colours, ms) {
      const t = texts(), all = letters(t.all), part = letters(sentence).text;
      const whole = find(all.text, letters(passage).text);
      let inner = null;
      if (whole) {
        const inside = all.text.slice(whole[0], whole[1]), at = part ? inside.indexOf(part) : -1;
        inner = at >= 0 ? [at, at + part.length] : find(inside, part);
        if (inner) inner = inner.map(n => n + whole[0]);
      } else inner = find(all.text, part);
      const marked = [whole, inner].map(f => f && range(t, all.places[f[0]], all.places[f[1] - 1] + 1));
      return this.mark(marked, colours, ms);
    },
    mark(marked, colours, ms) {
      const first = marked[1] || marked[0];
      if (!first) return false;
      if (!this.citedSheet) {
        this.citedSheet = new CSSStyleSheet();
        this.citedSheet.replaceSync(colours.map((c, i) => `::highlight(dx-cited-${i}) {background-color: ${c};}`).join('\n'));
        document.adoptedStyleSheets = [...document.adoptedStyleSheets, this.citedSheet];
      }
      const clear = () => marked.forEach((_, i) => CSS.highlights.delete('dx-cited-' + i));
      clear(); clearTimeout(this.citedTimer);
      marked.forEach((r, i) => { if (r) { const h = new Highlight(r); h.priority = 10 + i; CSS.highlights.set('dx-cited-' + i, h); } });
      this.citedTimer = setTimeout(clear, ms);
      scrollTo({top: Math.max(0, first.getBoundingClientRect().top + scrollY - innerHeight / 3), behavior: 'instant'});
      return true;
    },
    state() {
      const s = getSelection(), has = s.rangeCount && !s.isCollapsed;
      return JSON.stringify({y: scrollY, height: innerHeight,
        selected: has ? s.getRangeAt(0).getBoundingClientRect().top + scrollY : null});
    },
    contents() {
      return JSON.stringify({headings: headings().map(h => [clean(h.textContent), +h.tagName[1], Math.round(top(h))]),
        text: document.body ? document.body.innerText : ''});
    },
    heading(title, y) {
      const same = headings().filter(h => clean(h.textContent) === title);
      if (!same.length) return false;
      same.sort((a, b) => Math.abs(top(a) - y) - Math.abs(top(b) - y));
      scrollTo({top: Math.max(0, top(same[0]) - 90), behavior: 'instant'});
      return true;
    },
    go(y) { scrollTo({top: Math.max(0, y), behavior: 'instant'}); },
    selection() {
      const s = getSelection(); if (!s.rangeCount || s.isCollapsed) return '';
      const t = texts(), r = s.getRangeAt(0);
      const start = offset(t, r.startContainer, r.startOffset), end = offset(t, r.endContainer, r.endOffset);
      return JSON.stringify({start, end, text: t.all.slice(start, end), before: t.all.slice(Math.max(0, start - 40), start), box: box(r)});
    },
    here(x, y, most) {                             // the beginning of the text under a point, for a bookmark
      const c = document.caretRangeFromPoint(x, y), t = texts();
      if (!c || c.startContainer.nodeType !== Node.TEXT_NODE) return '';
      const from = offset(t, c.startContainer, 0) + c.startContainer.data.search(/\S|$/);
      const text = t.all.slice(from, Math.min(from + most, offset(t, c.startContainer, 0) + c.startContainer.data.length)).trimEnd();
      return text ? JSON.stringify({start: from, end: from + text.length, text, before: t.all.slice(Math.max(0, from - 40), from)}) : '';
    },
    around(x, y) {                                 // the word under a point, with the text of its block before and after it
      const c = document.caretRangeFromPoint(x, y);
      if (!c || c.startContainer.nodeType !== Node.TEXT_NODE) return '';
      const n = c.startContainer, r = document.createRange(); let a = c.startOffset, b = a;
      while (a > 0 && /\S/.test(n.data[a - 1])) a--;
      while (b < n.data.length && /\S/.test(n.data[b])) b++;
      r.setStart(n, a); r.setEnd(n, b);
      if (![...r.getClientRects()].some(q => x >= q.left && x <= q.right && y >= q.top && y <= q.bottom)) return '';
      let block = n.parentElement;
      while (block.parentElement && getComputedStyle(block).display.startsWith('inline')) block = block.parentElement;
      const before = document.createRange(), after = document.createRange();
      before.selectNodeContents(block); before.setEnd(n, a);
      after.selectNodeContents(block); after.setStart(n, b);
      return JSON.stringify({before: before.toString().slice(-200), word: n.data.slice(a, b), after: after.toString().slice(0, 200), box: box(r),
        note: this.at(x, y)});
    },
    terms(phrases) {
      const t = texts(), found = [], letter = c => c !== undefined && /[\p{L}\p{N}]/u.test(c);
      for (const p of phrases) {
        const r = new RegExp(p.split(' ').map(w => w.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')).join('\\s+'), 'g');
        for (let m; (m = r.exec(t.all)) && found.length < 2000;)
          if (!letter(t.all[m.index - 1]) && !letter(t.all[m.index + m[0].length])) found.push(range(t, m.index, m.index + m[0].length));
      }
      if (!this.termSheet) {
        this.termSheet = new CSSStyleSheet();
        this.termSheet.replaceSync('::highlight(dx-terms) {background-color: rgba(66, 133, 244, 0.18);}');
        document.adoptedStyleSheets = [...document.adoptedStyleSheets, this.termSheet];
      }
      if (found.length) CSS.highlights.set('dx-terms', new Highlight(...found.filter(f => f))); else CSS.highlights.delete('dx-terms');
      return found.length;
    },
    box(i) { const f = this.ranges.find(([n]) => n === i); return f ? JSON.stringify(box(f[1])) : ''; },
    show(i, colours, ms) { const f = this.ranges.find(([n]) => n === i); return !!f && this.mark([null, f[1]], colours, ms); },
    paint(items, colours) {
      const t = texts(), groups = {}, words = []; let all = null; this.ranges = [];
      items.forEach((h, i) => {
        const at = locate(t, h);
        let r = at < 0 ? null : range(t, at, at + h.text.length);
        if (!r && t.all) {                         // the page changed: the same letters, or most of them
          all = all || letters(t.all);
          const f = find(all.text, letters(h.text).text);
          r = f && range(t, all.places[f[0]], all.places[f[1] - 1] + 1);
        }
        if (!r) return;
        this.ranges.push([i, r]);
        if (h.color) (groups[h.color] = groups[h.color] || []).push(r);
        if (h.words) words.push(r);
      });
      if (!this.sheet) {
        this.sheet = new CSSStyleSheet();
        this.sheet.replaceSync(Object.entries(colours).map(([n, c]) => `::highlight(dx-${n}) {background-color: ${c}; color: black;}`).join('\n')
          + '\n::highlight(dx-words) {text-decoration: underline dotted 2px;}');
        document.adoptedStyleSheets = [...document.adoptedStyleSheets, this.sheet];
      }
      for (const n of Object.keys(colours)) {
        if (groups[n]) CSS.highlights.set('dx-' + n, new Highlight(...groups[n])); else CSS.highlights.delete('dx-' + n);
      }
      if (words.length) CSS.highlights.set('dx-words', new Highlight(...words)); else CSS.highlights.delete('dx-words');
      return JSON.stringify({text: !!t.all.trim(), found: this.ranges.map(([i]) => i)});
    },
    click(x, y) {                                  // links and buttons keep their click
      const e = document.elementFromPoint(x, y);
      return !getSelection().isCollapsed || (e && e.closest('a,button,input,textarea,select,label,summary,[onclick],[role=button]')) ? -1 : this.at(x, y);
    },
    at(x, y) {
      for (const [i, r] of [...this.ranges].sort((a, b) => (a[1].toString().length - b[1].toString().length)))
        for (const b of r.getClientRects()) if (x >= b.left && x <= b.right && y >= b.top && y <= b.bottom) return i;
      return -1;
    }
  };
})();
"""


def _shared_profile():
    """One private profile for all pages: nothing of it is written to disk."""
    global _profile
    if _profile is None:
        from PySide6.QtWebEngineCore import QWebEngineProfile
        _profile = QWebEngineProfile(QApplication.instance())             # without a name: off the record
        _profile.setHttpCacheMaximumSize(CACHE_BYTES)

        def not_a_page(request):                                          # a PDF, a slide deck, ...: a document of its own
            page = request.page()
            request.cancel()
            if page is not None and hasattr(page, "file_requested"):
                page.file_requested.emit(request.url().toString())

        _profile.downloadRequested.connect(not_a_page)
    return _profile


def _make_page(view):
    from PySide6.QtWebEngineCore import QWebEnginePage

    class Page(QWebEnginePage):
        file_requested = Signal(str)
        followed = False                 # the reader clicked a link here

        def acceptNavigationRequest(self, url, kind, main_frame):
            clicked = kind == QWebEnginePage.NavigationType.NavigationTypeLinkClicked
            if clicked and url.scheme() in ("mailto", "tel"):
                QDesktopServices.openUrl(url)
                return False
            self.followed = self.followed or (clicked and main_frame)
            return not (clicked and main_frame and url.scheme() not in ("http", "https"))

        def javaScriptConsoleMessage(self, *_):
            pass                                                          # the site's own messages are not ours

    page = Page(_shared_profile(), view)
    page.permissionRequested.connect(lambda permission: permission.deny())
    return page


def _with_notes(printed: bytes, notes: List[dict]) -> bytes:
    document, data = QTextDocument(), QByteArray()
    write_notes(document, notes)
    buffer = QBuffer(data)
    buffer.open(QIODevice.OpenModeFlag.WriteOnly)
    writer = QPdfWriter(buffer)
    writer.setPageSize(QPageSize(QPageSize.PageSizeId.A4))
    document.print_(writer)
    buffer.close()
    with pymupdf.open(stream=printed) as out, pymupdf.open(stream=bytes(data)) as last:
        for n, item in enumerate(notes, 1):
            words = " ".join(item["text"].split())
            places = [(page, page.search_for(words)) for page in out]
            places = [(page, found) for page, found in places if found]
            if len(places) == 1:                                           # words that are on several pages: better no number than a wrong one
                page, found = places[0]
                page.insert_text(found[-1].tr + (1, 5), f"[{n}]", fontsize=7, color=(0.75, 0.22, 0.17))
        out.insert_pdf(last)
        return out.tobytes()


def _plain(url: QUrl) -> str:
    """The address of the page itself: "#part" is a place in it."""
    url = QUrl(url)
    url.setFragment(None)
    return url.toString()


def _squash(text: str) -> str:
    return re.sub(r"\W+", "", text).lower()


class WebViewer(Highlights, DocumentViewer):
    left_page = Signal()                 # a link was followed (or Back): the page on screen is another one
    navigated = Signal(str)              # ... and the reader stayed on it: its address
    link_requested = Signal(str)         # a file, or a link meant for a new window

    def __init__(self, parent=None, signals=None):
        self._highlights: List[dict] = []
        self._headings: List[list] = []
        self._text = ""
        self._y, self._height, self._selected_y = 0.0, 0.0, None
        self._url = ""                   # the page on screen
        self._loaded = self._offline = False
        self.saving = ""                 # the address of which the window is fetching the copy
        self._wanted_section, self._wanted_passage = "", None
        self._lost: set = set()          # ids of the highlights whose words are not on the page any more
        self._note_box = QRect()         # where the note that is about to open is on the screen
        self._wanted_url = ""         # the page to show instead of the one that was copied
        super().__init__(parent, signals)

    # ------------------------------------------------------------------ the widget
    def _setup_ui(self) -> None:
        from PySide6.QtWebEngineCore import QWebEngineScript
        from PySide6.QtWebEngineWidgets import QWebEngineView
        self._world = QWebEngineScript.ScriptWorldId.ApplicationWorld.value

        box = QVBoxLayout(self)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(0)
        self.web = QWebEngineView(self)
        self.page = _make_page(self.web)
        self.web.setPage(self.page)
        bar = QHBoxLayout()
        bar.setContentsMargins(4, 2, 4, 2)
        self.back_button = self._button("back", "Back (Alt+Left)", self.web.back)
        self.forward_button = self._button("forward", "Forward (Alt+Right)", self.web.forward)
        self.reload_button = self._button("reload", "Load the page again", self.web.reload)
        self.address = QLabel()
        self.address.setProperty("muted", True)
        self.address.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.address.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        browser = self._button("external", "Open this page in your browser", lambda: QDesktopServices.openUrl(QUrl(self._url)))
        for w in (self.back_button, self.forward_button, self.reload_button):
            bar.addWidget(w)
        bar.addWidget(self.address, 1)
        bar.addWidget(browser)
        box.addLayout(bar)
        box.addWidget(self.web, 1)
        for keys, action in ((QKeySequence.StandardKey.Back, self.web.back), (QKeySequence.StandardKey.Forward, self.web.forward)):
            QShortcut(QKeySequence(keys), self, action, context=Qt.ShortcutContext.WidgetWithChildrenShortcut)
        self._attach_context_menu(self.web)
        self._zoom_filter = _WheelZoom(self)

        self._watch = QTimer(self)                                         # not every site reports a new selection
        self._watch.timeout.connect(lambda: self.isVisible() and self._read_state())
        self._watch.start(1000)
        self._stay = self._timer(STAY_MS, lambda: self.navigated.emit(self._url))
        self._ask_state = self._timer(ASK_MS, self._read_state)
        self._ask_contents = self._timer(500, self._read_contents)
        self.page.urlChanged.connect(self._on_url)
        self.page.loadFinished.connect(self._on_loaded)
        self.page.scrollPositionChanged.connect(lambda _: self._ask_state.isActive() or self._ask_state.start())
        self.page.selectionChanged.connect(self._ask_state.start)
        self.page.contentsSizeChanged.connect(lambda _: self._ask_contents.start())
        self.page.file_requested.connect(self.link_requested)
        self.page.newWindowRequested.connect(lambda request: self.link_requested.emit(request.requestedUrl().toString()))

    def _button(self, name: str, tip: str, action) -> QToolButton:
        button = QToolButton()
        button.setIcon(icon(name))
        button.setToolTip(tip)
        button.setAccessibleName(tip)
        button.setAutoRaise(True)
        button.clicked.connect(lambda _=False: action())
        return button

    def _timer(self, ms: int, action) -> QTimer:
        timer = QTimer(self)
        timer.setSingleShot(True)
        timer.setInterval(ms)
        timer.timeout.connect(action)
        return timer

    # ------------------------------------------------------------------ pages
    def load(self, path: str) -> bool:
        url = source_of(path)
        if not url:
            return False
        wanted, self._wanted_url = self._wanted_url, ""
        if wanted and wanted != _plain(QUrl(url)):
            url = wanted
        self._url = _plain(QUrl(url))
        self.set_copy(path)
        self.page.load(QUrl(url))
        return True

    def set_copy(self, path: str) -> None:
        """The saved copy of the page on screen: from now on that is the document."""
        self.current_path = path
        self._load_highlights(path)
        self._repaint_highlights()

    def address_on_screen(self) -> str:
        return self._url

    def _before_restore(self, state) -> None:
        self._wanted_url = state.url

    def restore(self, state) -> bool:
        if not super().restore(state):
            return False
        if state.run is None and self._url != _plain(QUrl(source_of(state.path))):
            self._highlights, self._store = [], None       # the reader was on another page, of which there is no copy
        return True                                        # (with a ``run`` the site only moved the page: the copy is of this one)

    @property
    def busy(self) -> bool:
        return bool(self.saving) or self._stay.isActive()

    def suspend(self) -> None:
        self._watch.stop()
        if self.page is not None and self._loaded and not self.busy and not self.web.isVisible():
            self.page.setLifecycleState(self.page.LifecycleState.Frozen)      # its scripts stop too

    def resume(self) -> None:
        if self.page is not None:
            self.page.setLifecycleState(self.page.LifecycleState.Active)
            self._watch.start()

    def clear(self) -> bool:
        self.close_note()
        for timer in (self._watch, self._stay, self._ask_state, self._ask_contents):
            timer.stop()
        if self.page is not None:
            page, self.page = self.page, None
            shiboken6.delete(page)               # now, before the shared profile goes (with its signals: the view must hear of it)
        self.current_path, self._headings, self._text = "", [], ""
        return True

    def url(self) -> str:
        return self._url

    def page_title(self) -> str:
        return self.page.title() or self._url

    def _on_url(self, url: QUrl) -> None:
        """Also for sites that change the page with a script instead of loading a new one."""
        if self.page is None:
            return
        self._show_address()
        if url.scheme() not in ("http", "https") or _plain(url) == self._url:
            return
        redirected, self._url = not self._loaded and not self.page.followed, _plain(url)
        self._show_address()
        if redirected:                                                     # the first page only moved to another address
            return
        self._offline = False
        self.close_note()                                                  # it belongs to the page that is left
        self._lost = set()
        self._headings, self._text, self._highlights, self._store = [], "", [], None
        self._y, self._selected_y = 0.0, None
        self.resume_at = None
        self.left_page.emit()
        self.pages_changed.emit()
        self._ask_contents.start()
        self._stay.start()

    def _on_loaded(self, ok: bool) -> None:
        if self.page is None:
            return
        if not ok and not self._loaded and not self._offline:
            self._offline = True
            self.page.load(QUrl.fromLocalFile(self.current_path))           # no connection: what was saved
            return
        self._loaded = True
        surface = self.web.focusProxy()                                    # the widget that gets the wheel; made with the page
        if surface is not None:
            surface.installEventFilter(self._zoom_filter)
            self.hover.watch(surface)
            surface.installEventFilter(self)                               # (a second time changes nothing)
        self.web.setZoomFactor(self.current_zoom)
        self._show_address()
        self._read_contents()
        self._read_state()

    def _show_address(self) -> None:
        self.address.setText(f"Saved copy, the page could not be loaded: {self._url}" if self._offline else self._url)
        self.address.setToolTip(self._url)
        history = self.page.history()
        self.back_button.setEnabled(history.canGoBack())
        self.forward_button.setEnabled(history.canGoForward())

    # ------------------------------------------------------------------ asking the page
    def _run(self, call: str, then=None) -> None:
        if self.page is None:                                              # closed
            return

        def answered(value):
            try:
                if then is not None:
                    then(value)
            except RuntimeError:                                           # the tab was closed meanwhile
                pass
        self.page.runJavaScript(f"{_SCRIPT}\nwindow.dx.{call}", self._world, answered)

    def _read_state(self) -> None:
        def got(value):
            if not value:
                return
            state = json.loads(value)
            before, self._y, self._height, self._selected_y = self.place(), state["y"], state["height"], state["selected"]
            if self.place() != before:
                self.moved.emit()
        self._run("state()", got)

    def _read_contents(self) -> None:
        address = self._url

        def got(value):
            if not value or address != self._url:
                return
            found = json.loads(value)
            changed, self._headings, self._text = found["headings"] != self._headings, found["headings"], found["text"]
            if self._highlights:
                self._repaint_highlights()
            if changed:
                self.pages_changed.emit()
            if self.resume_at and self.go_to_place(self.resume_at):
                self.resume_at = None
            wanted, self._wanted_section = self._wanted_section, ""
            if wanted:
                self.go_to_section(1, wanted)
            cited, self._wanted_passage = self._wanted_passage, None
            if cited:
                self.show_passage(*cited)
        self._run("contents()", got)

    # ------------------------------------------------------------------ contents and position
    def outline(self) -> List[OutlineItem]:
        return [OutlineItem(title, depth, (y,)) for title, depth, y in self._headings]

    def place(self) -> tuple:
        return (round(self._y + self._height / 4),)

    def go_to_place(self, place: tuple) -> bool:
        if not self._headings and not self._text:                          # not there yet
            return False
        self._run(f"go({float(place[0])} - innerHeight / 4)")
        return True

    def go_to_outline(self, item: OutlineItem) -> bool:
        self._run(f"heading({json.dumps(item.title)}, {float(item.place[0])})")
        return True

    def go_to_section(self, page: int, title: str) -> bool:
        if not self._headings and not self._text:                          # still loading, as after its tab was asleep
            self._wanted_section = title
            return True
        wanted = _squash(title)
        found = next((h for h in self._headings if _squash(h[0]) == wanted), None)
        return found is not None and self.go_to_outline(OutlineItem(found[0], found[1], (found[2],)))

    def show_passage(self, page: int, passage: str, sentence: str, found) -> None:
        if not self._headings and not self._text:                          # still loading
            self._wanted_passage = (page, passage, sentence, found)
            return
        colours = [f"rgba({c.red()}, {c.green()}, {c.blue()}, {c.alphaF():.2f})" for c in (cited_colour(False), cited_colour(True))]
        self._run(f"cited({json.dumps(passage)}, {json.dumps(sentence)}, {json.dumps(colours)}, {CITED_MS})", lambda there: found(bool(there)))

    def section_at_position(self, sections) -> Optional[int]:
        """The section of the selection, else of what is on screen. (Called from a worker: only reads what is kept.)"""
        here = self._selected_y if self._selected_y is not None else self._y + self._height / 4
        known = {_squash(title): sid for sid, title in reversed(list(sections))}
        for title, _, y in reversed([h for h in self._headings if h[2] <= here + 5]):
            if _squash(title) in known:
                return known[_squash(title)]
        return None

    # ------------------------------------------------------------------ text, find, zoom, snip
    def get_selected_text(self) -> str:
        return self.page.selectedText() if self.page is not None else ""

    def _edit_actions(self, menu) -> None:
        copy = menu.addAction("Copy")
        copy.setEnabled(self.page.hasSelection())
        copy.triggered.connect(lambda: self.page.triggerAction(self.page.WebAction.Copy))
        menu.addAction("Select all").triggered.connect(lambda: self.page.triggerAction(self.page.WebAction.SelectAll))

    def find(self, text: str, forward: bool = True, case_sensitive: bool = False) -> bool:
        flags = self.page.FindFlag(0)
        if case_sensitive:
            flags |= self.page.FindFlag.FindCaseSensitively
        if not forward:
            flags |= self.page.FindFlag.FindBackward
        self.page.findText(text, flags)
        return text in self._text if case_sensitive else text.lower() in self._text.lower()

    def clear_find(self) -> None:
        self.page.findText("")

    def set_zoom(self, zoom: float) -> None:
        self.current_zoom = zoom
        self.web.setZoomFactor(zoom)
        self._ask_contents.start()

    def _snip_surface(self):
        return self.web

    # ------------------------------------------------------------------ highlights
    def _repaint_highlights(self) -> None:
        # what the reader wrote is not given to the page
        items = [{"text": h["text"], "before": h.get("before", ""), "color": h.get("color"), "words": bool(h.get("note") or h.get("bookmark"))}
                 for h in self._highlights]
        shown, address = list(self._highlights), self._url

        def got(value):
            answer = json.loads(value) if value else {}
            if not answer.get("text") or address != self._url:             # nothing on the screen yet
                return
            lost = {h.get("id") or str(h["start"]) for i, h in enumerate(shown) if i not in answer["found"]}
            if lost != self._lost:
                self._lost = lost
                self.highlights_changed.emit()
        self._run(f"paint({json.dumps(items)}, {json.dumps(COLOURS)})", got)

    def place_lost(self, item: dict) -> bool:
        return (item.get("id") or str(item.get("start"))) in self._lost

    def highlight_selection(self, colour: str = "yellow") -> None:
        def got(value):
            if not value:
                return
            new = json.loads(value)
            del new["box"]
            Highlights.last_colour = colour
            self._add({**new, "color": colour})
            self._changed()
        self._run("selection()", got)

    def _replaced(self, item: dict) -> list:
        return [h for h in self._highlights if h["start"] < item["end"] and h["end"] > item["start"] and not h.get("bookmark")]

    # ------------------------------------------------------------------ notes: the page is asked for the place first, and answers later
    def _new_place(self, pos) -> None:
        return None                                                        # (only words of the page can have a note)

    def _note_surface(self):
        return self.web

    def _note_place(self, item: dict) -> QRect:
        return self._note_box

    def _set_box(self, box) -> None:
        self._note_box = self._in_web(box).translated(self.web.mapTo(self, QPoint(0, 0)))

    def _in_web(self, box) -> QRect:
        """From the page's own pixels, which get larger with the zoom."""
        left, top, width, height = (round(v * self.web.zoomFactor()) for v in box)
        return QRect(QPoint(left, top), QSize(max(1, width), max(1, height)))

    # ------------------------------------------------------------------ definitions of terms
    def words_at(self, pos: QPoint, then) -> None:
        address, at = self._url, self.web.mapFromGlobal(pos)

        def got(value):
            found = json.loads(value) if value and address == self._url else None
            if not found or self._noted(found["note"]):                    # a note comes first
                then(None)
                return
            words, index = words_around(found["before"], found["word"], found["after"])
            then(words, index, self._in_web(found["box"]).translated(self.web.mapToGlobal(QPoint(0, 0))))
        if self.web.rect().contains(at):
            self._at("around", at, got)
        else:
            then(None)

    def show_terms(self, on: bool) -> None:
        words = self._text.split()
        phrases = {" ".join(words[m.first:m.last + 1]).strip(".,;:!?()[]\"'") for m in self.terms.all_in(words)} if on and self.terms else ()
        self._run(f"terms({json.dumps(sorted(phrases)[:300])})")

    def last_section_in_sight(self, sections) -> Optional[int]:
        known = {_squash(title): sid for sid, title in reversed(list(sections))}
        return next((known[_squash(t)] for t, _, y in reversed(self._headings) if y <= self._y + self._height and _squash(t) in known), None)

    def _at(self, call: str, pos: QPoint, then, *more) -> None:
        zoom = self.web.zoomFactor()
        self._run(f"{call}({', '.join(json.dumps(v) for v in (pos.x() / zoom, pos.y() / zoom, *more))})", then)

    def add_note(self, pos: Optional[QPoint] = None) -> bool:
        if not self.page.hasSelection():
            if pos is None:
                pos = self.web.mapFromGlobal(QCursor.pos())
            if not self._highlights or not self.web.rect().contains(pos):
                return False
            self._at("at", pos, lambda i: self.open_note(int(-1 if i is None else i)))
            return True
        address = self._url

        def got(value):
            if not value or address != self._url or not self._can_keep():
                return
            place = json.loads(value)
            self._set_box(place.pop("box"))
            around = next((h for h in self._highlights if h["start"] <= place["start"] and place["end"] <= h["end"] and not h.get("bookmark")), None)
            if around is not None:                                         # the note is for that highlight, which stays as it is
                self.open_note(self._highlights.index(around))
            else:
                self._begin_note(place)
        self._run("selection()", got)
        return True

    def open_note(self, index: int) -> bool:
        if not 0 <= index < len(self._highlights):
            return False
        item = self._highlights[index]

        def got(value):
            if value:
                self._set_box(json.loads(value))
            if item in self._highlights:
                Highlights.open_note(self, self._highlights.index(item))
        self._run(f"box({index})", got)
        return True

    def add_bookmark(self, pos: Optional[QPoint] = None) -> bool:
        if not self._can_keep():
            return False
        address = self._url

        def got(value):
            if value and address == self._url and self._store is not None:
                self._keep_bookmark({k: v for k, v in json.loads(value).items() if k != "box"})
        if self.page.hasSelection():
            self._run("selection()", got)
        else:
            self._at("here", pos or QPoint(self.web.width() // 2, self.web.height() // 3), got, BOOKMARK_CHARS)
        return True

    def go_to_highlight(self, item: dict) -> None:
        if item in self._highlights:
            colours = [f"rgba({c.red()}, {c.green()}, {c.blue()}, {c.alphaF():.2f})" for c in (cited_colour(False), cited_colour(True))]
            self._run(f"show({self._highlights.index(item)}, {json.dumps(colours)}, {CITED_MS})")

    def eventFilter(self, obj, event) -> bool:
        if self._highlights and self.page is not None:
            if event.type() == QEvent.Type.MouseButtonRelease and event.button() == Qt.MouseButton.LeftButton:
                self._at("click", event.position().toPoint(), lambda i: self._noted(i) and self.open_note(int(i)))
            elif event.type() == QEvent.Type.ToolTip:
                where = event.globalPos()
                self._at("at", event.pos(), lambda i: self._noted(i) and QToolTip.showText(where, self.note_tip(self._highlights[int(i)]), self.web))
        return super().eventFilter(obj, event)

    def _noted(self, index) -> bool:
        return index is not None and 0 <= int(index) < len(self._highlights) and bool(self._highlights[int(index)].get("note"))

    def _show_menu(self, global_pos: QPoint, pos: QPoint) -> None:
        def got(index):
            self._under_mouse = int(index if index is not None else -1)
            self._build_menu(pos).exec(global_pos)
        zoom = self.web.zoomFactor()
        self._run(f"at({pos.x() / zoom}, {pos.y() / zoom})", got)

    def highlight_at(self, pos) -> int:
        return getattr(self, "_under_mouse", -1)

    def export_highlighted(self, path: str) -> None:
        """The page as the browser prints it, with the notes on pages of their own at the end, and their numbers where the words are."""
        notes = [h for h in self.notes_in_order() if h.get("note")]

        def got(data):
            try:
                if not bytes(data):
                    raise OSError("the page could not be printed.")
                with open(path, "wb") as f:
                    f.write(_with_notes(bytes(data), notes) if notes else bytes(data))
            except Exception as e:  # noqa: BLE001 - shown to the reader
                self._tell(f"Could not save the PDF: {e}")
        self.page.printToPdf(got)
