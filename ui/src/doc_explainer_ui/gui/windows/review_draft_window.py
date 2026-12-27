"""The draft of a literature review: outline on the left, one section on the right (docs/design/d16-literature-review.md).

A pure view: ``set_review`` takes a plain dict, signals say what the reader wants; ``ReviewDrafts`` talks to the service."""
from __future__ import annotations

import re
from html import escape
from typing import Dict, Iterable, List, Optional, Sequence

from PySide6.QtCore import QEvent, QSize, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QDialog, QFrame, QLabel, QLineEdit, QListView, QListWidget, QListWidgetItem, QMessageBox,
                               QPlainTextEdit, QScrollArea, QSpinBox, QSplitter, QStackedWidget, QTextBrowser, QVBoxLayout, QWidget)

from ..styles.icons import icon
from ..styles.theme import now
from ..widgets.common.page import Note, button, fill, heading, line, page, rule
from ..widgets.common.rows import PARTS, SMALL, TITLE, X, Y, WrapCell
from .compare_window import _count
from .research_window import PaperPicker, _Form, _page
from .usage_page import money

_MARK = re.compile(r"\[\[\s*(\d+)\s*\]\]")
_KEY = Qt.ItemDataRole.UserRole
LANGUAGES = ("", "English", "German", "French", "Spanish", "Portuguese", "Italian", "Hindi", "Kannada", "Chinese", "Japanese")


def source_label(source: dict) -> str:
    what = {"note": "your note", "highlight": f"{source['label']}, your highlight"}.get(source["kind"], source["label"])
    return what + (f", p. {source['page']}" if source["page"] else "")


def mark_text(mark: dict) -> str:
    return "no source" if mark["kind"] == "no_source" else f"{mark['detail']} is not in the source"


def section_html(text: str, sources: Sequence[dict], marks: Sequence[dict] = (), side: str = "old") -> str:
    """The text with a link for each source, and a remark behind sentences to look at."""
    def linked(piece: str) -> str:
        out, last = [], 0
        for m in _MARK.finditer(piece):
            n = int(m.group(1))
            out += [escape(piece[last:m.start()]),
                    f'<a href="{side}:{n}">[{escape(source_label(sources[n - 1]))}]</a>' if 0 < n <= len(sources) else ""]
            last = m.end()
        return "".join(out) + escape(piece[last:])
    out, last = [], 0
    for m in marks:
        if not m["seen"]:
            start = max(last, m["start"])
            start += len(text[start:m["end"]]) - len(text[start:m["end"]].lstrip())
            out += [linked(text[last:start]), f'<span class="look">{linked(text[start:m["end"]])}</span>', f" <b>[{escape(mark_text(m))}]</b>"]
            last = m["end"]
    html = "".join(out) + linked(text[last:])
    return "".join(f"<p>{p.strip()}</p>" for p in re.split(r"\n\s*\n", html) if p.strip())


def calls_text(review: dict) -> str:
    """What is left to do with the model, said before anything starts."""
    cards = sum(p["state"] == "unread" for p in review["papers"])
    texts = sum(not s["text"] for s in review["sections"])
    parts = ([f"{_count(cards, 'paper')} to read"] if cards else []) + ([] if review["sections"] else ["an outline"]) + (
        [f"{_count(texts, 'section')} to write"] if texts else [])
    total = cards + (not review["sections"]) + texts
    if not total:
        return ""
    cost = review.get("request_cost")
    return f"{', '.join(parts)}: {_count(total, 'request')}" + ("" if review["sections"] else ", then one for each section") + (
        f", about {money(cost * total)}" if cost is not None else "")


class ReviewForm(_Form):
    """What the review is about."""

    def __init__(self, papers: Sequence[dict], ticked: Iterable[str], review: Optional[dict] = None, name: str = "", parent=None):
        r = review or {}
        super().__init__("Change the review" if review else "Write a review", parent)
        self.setMinimumSize(620, 540)
        self._before = list(ticked)
        self.name, self.question = QLineEdit(r.get("name", name)), QLineEdit(r.get("question", ""))
        self.question.setPlaceholderText("What the review should answer, such as: What replaces attention in long sequences?")
        self.picker = PaperPicker(papers, self._before)
        self.words = QSpinBox()
        self.words.setRange(200, 10_000)
        self.words.setSingleStep(250)
        self.words.setSuffix(" words")
        self.words.setValue(r.get("words", 1500))
        self.language = QComboBox()
        self.language.setEditable(True)
        self.language.addItems(LANGUAGES)
        self.language.setCurrentText(r.get("language", ""))
        self.language.lineEdit().setPlaceholderText("Like the question")
        self.language.lineEdit().setMaxLength(40)
        for label, field in (("Name", self.name), ("Question", self.question), ("Papers", self.picker), ("Length", self.words), ("Language", self.language)):
            self.form.addRow(label, field)

    def wrong(self) -> str:
        language = self.language.currentText().strip()
        return ("Give the review a name." if not self.name.text().strip() else "Tick at least one paper." if not self.papers() else
                "Tick 100 papers at most." if len(self.papers()) > 100 else
                "The language is a name, such as German." if not all(c.isalpha() or c in " -" or not c.isascii() for c in language) else "")

    def papers(self) -> List[str]:
        ticked = self.picker.ticked()
        return [i for i in self._before if i in ticked] + [i for i in ticked if i not in self._before]

    def fields(self) -> dict:
        return {"name": self.name.text().strip(), "question": self.question.text().strip(), "words": self.words.value(),
                "language": " ".join(self.language.currentText().split()), "paper_ids": self.papers()}


class SectionForm(_Form):
    def __init__(self, papers: Sequence[dict], section: Optional[dict] = None, parent=None):
        s = section or {}
        super().__init__("Edit section" if section else "New section", parent)
        self.setMinimumSize(560, 420)
        self.title, self.point = QLineEdit(s.get("title", "")), QLineEdit(s.get("point", ""))
        self.title.setMaxLength(200)
        self.point.setMaxLength(1000)
        self.point.setPlaceholderText("What this section should show, in one sentence")
        self.picker = PaperPicker([{"id": p["paper_id"], "title": p["title"]} for p in papers], s.get("papers", ()))
        for label, field in (("Title", self.title), ("Point", self.point), ("Papers", self.picker)):
            self.form.addRow(label, field)

    def wrong(self) -> str:
        return "" if self.title.text().strip() else "Give the section a title."

    def fields(self) -> dict:
        return {"title": self.title.text().strip(), "point": self.point.text().strip(), "papers": self.picker.ticked()}


class _Outline(WrapCell):
    """A section: its number, its title and what is to be done with it."""
    lead = 26

    def paint(self, p, option, index) -> None:
        super().paint(p, option, index)
        p.save()
        p.setPen(QColor(now().text_primary))
        p.drawText(option.rect.adjusted(X, Y, 0, 0), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop, str(index.row() + 1))
        p.restore()

    def sizeHint(self, option, index) -> QSize:
        option.rect.setWidth(self.parent().viewport().width())          # (a list does not say how wide its rows are)
        return super().sizeHint(option, index)


class ReviewDraftWindow(QDialog):
    selected = Signal(str)                      # a review
    new_requested = Signal()
    change_requested = Signal()
    delete_requested = Signal()
    refresh_requested = Signal()
    outline_requested = Signal()                # after reading the papers that need it
    write_requested = Signal(list)              # section ids
    stop_requested = Signal()
    sections_changed = Signal(list)             # {id, title, point, papers} in their order
    text_changed = Signal(str, str)             # section id, text
    chosen = Signal(str, bool)                  # section id, take the new text
    seen = Signal(str, list)                    # section id, marks
    source_requested = Signal(dict)             # one of the sources
    export_requested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Literature review")
        self.setModal(False)
        self.resize(1280, 800)
        self.review: Optional[dict] = None
        self._busy, self._at = False, ""            # the section shown
        self._recolour = QTimer(self, singleShot=True, interval=0)
        self._recolour.timeout.connect(self._write_texts)

        self.box = QComboBox()
        self.box.setMinimumWidth(260)
        self.box.activated.connect(lambda _: self._select())
        self.new_button = button("New", "add", "Start a review from your papers")
        self.change_button, self.delete_button = button("Question and papers", "edit", quiet=True), button("Delete", "delete", "Delete this review", quiet=True)
        self.new_button.clicked.connect(lambda: self.leave() and self.new_requested.emit())
        self.change_button.clicked.connect(lambda: self.leave() and self.change_requested.emit())
        self.delete_button.clicked.connect(self.delete_requested.emit)

        self.question = heading()
        self.outline = QListWidget()
        self.outline.setObjectName("plainList")
        self.outline.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.outline.setResizeMode(QListView.ResizeMode.Adjust)
        self.outline.setItemDelegate(_Outline(self.outline))
        self.outline.setDragDropMode(QAbstractItemView.DragDropMode.InternalMove)
        self.outline.setDefaultDropAction(Qt.DropAction.MoveAction)
        self.outline.setToolTip("Drag a section to move it")
        self.outline.currentItemChanged.connect(lambda item, _: self._go(item))
        self.outline.model().rowsMoved.connect(lambda *_: self._moved())
        self.outline.itemDoubleClicked.connect(lambda _: self._edit_section(self.section()))
        self.outline_button = button("Make an outline", "outline", "One request to the model. You can change it before anything is written")
        self.outline_button.clicked.connect(self._ask_outline)
        self.add_section, self.edit_section, self.remove_section = button("Add", "add", "Add a section"), button("Edit", "", "Its title, its point and its papers"), button("Delete", "", "Delete the section")
        self.add_section.clicked.connect(lambda: self._edit_section(None))
        self.edit_section.clicked.connect(lambda: self._edit_section(self.section()))
        self.remove_section.clicked.connect(self._remove_section)
        for b in (self.add_section, self.edit_section, self.remove_section):
            b.setProperty("quiet", True)
        self.unused = Note()
        self.unused.setProperty("muted", True)
        left = _page(heading("Outline"), self.outline, line(self.add_section, self.edit_section, self.remove_section, None, spacing=0), line(self.outline_button, None), self.unused)
        left.layout().setContentsMargins(0, 0, 0, 0)
        left.setFixedWidth(270)

        self.title = heading("", "bigTitle")
        self.point = Note()
        self.point.setProperty("muted", True)
        self.text, self.new_text = self._reader(), self._reader()
        self.keep_button, self.take_button = button("Keep this one", "check"), button("Take this one", "check")
        self.keep_button.clicked.connect(lambda: self.chosen.emit(self._at, False))
        self.take_button.clicked.connect(lambda: self.chosen.emit(self._at, True))
        self.new_part = _page(heading("Written again", "fieldTitle"), self.new_text, line(self.take_button, None))
        both = QSplitter()
        old = _page(self.text, line(self.keep_button, None))
        for part in (old, self.new_part):
            part.layout().setContentsMargins(0, 0, 0, 0)
            both.addWidget(part)
        both.setChildrenCollapsible(False)
        self.editor = QPlainTextEdit()
        self.editor_hint = QLabel("[[1]] is the first source of this section. Leave it behind the statement it belongs to.")
        self.editor_hint.setProperty("muted", True)
        self.pages = QStackedWidget()
        self.pages.addWidget(both)
        writing = _page(self.editor, self.editor_hint)
        writing.layout().setContentsMargins(0, 0, 0, 0)
        self.pages.addWidget(writing)
        self.marks = QListWidget()
        self.marks.setObjectName("plainList")
        self.marks.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.marks.setWordWrap(True)
        self.marks_text = QLabel("Advice, found by comparing words and numbers.")
        self.marks_text.setProperty("muted", True)
        self.marks_text.setWordWrap(True)
        self.seen_button = button("I have looked at it", "check")
        self.seen_button.clicked.connect(self._seen)
        self.marks_part = _page(heading("Look at these sentences again"), self.marks_text, self.marks, line(self.seen_button, None))
        self.marks_part.layout().setContentsMargins(0, 0, 0, 0)
        self.edit_button, self.save_button, self.cancel_button = button("Edit the text", "edit"), button("Save", main=True), button("Cancel")
        self.write_button = button("Write", "summary", "One request to the model, for this section")
        self.edit_button.clicked.connect(self.edit)
        self.save_button.clicked.connect(self._save)
        self.cancel_button.clicked.connect(self._end_edit)
        self.write_button.clicked.connect(lambda: self.leave() and self.write_requested.emit([self._at]))
        sheet, inside = QFrame(), QVBoxLayout()
        sheet.setObjectName("sheet")
        sheet.setLayout(inside)
        inside.setContentsMargins(36, 28, 36, 24)
        inside.setSpacing(10)
        fill(inside, (self.title, self.point, (self.pages, 1), line(self.edit_button, self.write_button, self.save_button, self.cancel_button, None)))

        self.sources = QScrollArea()
        self.sources.setFrameShape(QFrame.Shape.NoFrame)
        self.sources.setWidgetResizable(True)
        self.use_own = QCheckBox("Use my notes and highlights")
        self.use_own.setToolTip("They then go to the model with the request. They are not stored on the server.")
        self.status, self.cost = Note(), Note()
        self.cost.setProperty("muted", True)
        self.write_all, self.stop_button = button("Write what is missing", main=True), button("Stop", "stop", "After the request that is running")
        self.write_all.clicked.connect(lambda: self.leave() and self.write_requested.emit([s["id"] for s in self.review["sections"] if not s["text"]]))
        self.stop_button.clicked.connect(self.stop_requested.emit)
        self.export_button = button("Export", "export", "As Markdown or LaTeX, with its references as a .bib file")
        self.export_button.clicked.connect(lambda: self.leave() and self.export_requested.emit())
        right = _page(self.sources, self.marks_part, self.use_own, self.status, self.cost, self.write_all, self.stop_button)
        right.layout().setStretch(0, 1)
        right.layout().setContentsMargins(0, 0, 0, 0)
        right.setFixedWidth(280)
        top = line(self.question, self.change_button, self.delete_button)
        top.setStretch(0, 1)
        parts = line(left, sheet, right, spacing=24)
        parts.setStretch(1, 1)
        page(self, "Literature review", [top, (parts, 1)], (self.box, self.new_button, self.export_button), lambda: self.leave() and self.refresh_requested.emit())
        self.set_review(None)

    def _reader(self) -> QTextBrowser:
        view = QTextBrowser()
        view.setOpenLinks(False)
        view.anchorClicked.connect(self._link)
        return view

    # ------------------------------------------------------------------ data in
    def set_reviews(self, found: Sequence[dict], current: str = "") -> None:
        self.box.blockSignals(True)
        self.box.clear()
        for r in found:
            self.box.addItem(r["name"], r["id"])
        self.box.setCurrentIndex(max(0, self.box.findData(current)) if found else -1)
        self.box.blockSignals(False)
        self._buttons()

    def set_own_count(self, count: int) -> None:
        self.use_own.setText(f"Use my notes and highlights ({count})")
        self.use_own.setEnabled(count > 0)

    def set_review(self, review: Optional[dict]) -> None:
        """What is being edited is kept, whatever arrives meanwhile."""
        if (review or {}).get("id") != (self.review or {}).get("id"):
            self._at = ""
            self._end_edit()
        self.review = review
        sections = review["sections"] if review else []
        self._at = self._at if any(s["id"] == self._at for s in sections) else sections[0]["id"] if sections else ""
        self.question.setText((review or {}).get("question", ""))
        self.outline.blockSignals(True)
        self.outline.clear()
        for s in sections:
            open_ = sum(not m["seen"] for m in s["marks"])
            state = "a new text to look at" if s["new_text"] else "not written yet" if not s["text"] else f"{open_} to look at" if open_ else ""
            item = QListWidgetItem("\n".join(x for x in (s["title"], ", ".join(x for x in (_count(len(s["papers"]), "paper"), state) if x)) if x), self.outline)
            item.setData(_KEY, s["id"])
            item.setData(PARTS, [(s["title"], TITLE), (item.text().partition("\n")[2], SMALL)])
            item.setToolTip(s["point"])
            if s["id"] == self._at:
                self.outline.setCurrentItem(item)
        self.outline.blockSignals(False)
        titles = {p["paper_id"]: p for p in (review or {}).get("papers", ())}
        lines = [f"{titles[n['paper_id']]['title']}: {n['reason']}" for n in (review or {}).get("not_used", ()) if n["paper_id"] in titles]
        named = {n["paper_id"] for n in (review or {}).get("not_used", ())}
        lines += [f"{p['title']}: {'deleted' if p['state'] == 'deleted' else 'not opened, so nothing is written about it'}" for i, p in titles.items()
                  if p["state"] in ("not_opened", "deleted") and i not in named]
        self.unused.setText("Not used:\n" + "\n".join(lines) if lines else "")
        self.unused.setVisible(bool(lines))
        self._fill()

    def set_busy(self, busy: bool, text: str = "") -> None:
        self._busy = busy
        self.status.setText(text)
        self._buttons()

    def section(self) -> Optional[dict]:
        return next((s for s in (self.review or {}).get("sections", ()) if s["id"] == self._at), None)

    @property
    def editing(self) -> bool:
        return self.pages.currentIndex() == 1

    def _fill(self) -> None:
        s = self.section()
        self.title.setText(s["title"] if s else "")
        self.point.setText(s["point"] if s else "Choose the papers and make an outline. You can change it before anything is written." if self.review else
                           "“New” starts a review from your papers.")
        self._show_sources(s["sources"] if s else ())
        self._write_texts()
        self.new_part.setVisible(bool(s and s["new_text"]))
        self.keep_button.setVisible(bool(s and s["new_text"]))
        self.marks.clear()
        for m in s["marks"] if s else ():
            if not m["seen"]:
                sentence = " ".join(re.sub(rf"\s*{_MARK.pattern}", "", s["text"][m["start"]:m["end"]]).split())
                item = QListWidgetItem(icon("warning"), f"{mark_text(m).capitalize()}: {sentence}", self.marks)
                item.setData(_KEY, m["id"])
        self.marks_part.setVisible(self.marks.count() > 0 and not self.editing)
        if self.marks.count():
            self.marks.setCurrentRow(0)
            self.marks.setFixedHeight(min(170, sum(self.marks.sizeHintForRow(i) for i in range(self.marks.count())) + 4))
        self._buttons()

    def _show_sources(self, sources: Sequence[dict]) -> None:
        """Each paper or note once, with the places the text names."""
        ground = QWidget()
        box = QVBoxLayout(ground)
        box.setContentsMargins(0, 0, 8, 0)
        box.setSpacing(8)
        if sources:
            fill(box, (heading("Sources of this section"), rule()))
        groups: Dict[str, List[dict]] = {}
        for x in sources:
            groups.setdefault(source_label({**x, "page": 0}), []).append(x)
        for name, places in groups.items():
            links, seen = [], set()
            for x in places:
                if (x["page"], x["quote"]) not in seen:
                    seen.add((x["page"], x["quote"]))
                    link = button(f"page {x['page']}" if x["page"] else "Show", "", x["quote"])
                    link.setProperty("passage", True)
                    link.clicked.connect(lambda _=False, x=x: self.source_requested.emit(x))
                    links.append(link)
            box.addWidget(heading(name, "fieldTitle"))
            for i in range(0, len(links), 3):
                box.addLayout(line(*links[i:i + 3], None))
            box.addWidget(rule())
        box.addStretch()
        self.sources.setWidget(ground)

    def changeEvent(self, event) -> None:
        super().changeEvent(event)
        if event.type() == QEvent.Type.StyleChange and getattr(self, "review", None):
            self._recolour.start()                              # later: Qt is still going through the widgets

    def _write_texts(self) -> None:
        """Their colours are written into them, so a new theme needs this again."""
        s, t = self.section(), now()
        for view in (self.text, self.new_text):
            view.document().setDefaultStyleSheet(f"p {{ line-height: 150%; margin-bottom: 14px; }} a {{ color: {t.ribbon}; background-color: {t.ribbon_soft}; "
                                                 f"text-decoration: none; }} .look {{ background-color: {t.warning_soft}; }} b {{ color: {t.warning}; }}")
        self.text.setHtml(section_html(s["text"], s["sources"], s["marks"]) if s else "")
        self.new_text.setHtml(section_html(s["new_text"], s["new_sources"], side="new") if s else "")

    def _buttons(self) -> None:
        there, s, free = self.review is not None, self.section(), not self._busy
        for b in (self.box, self.new_button):
            b.setEnabled(free)
        for b in (self.change_button, self.delete_button, self.add_section, self.outline_button):
            b.setEnabled(there and free)
        self.outline.setDragEnabled(free)
        for b in (self.edit_section, self.remove_section):
            b.setEnabled(s is not None and free)
        self.export_button.setEnabled(there and any(x["text"] for x in self.review["sections"]))
        self.write_button.setText("Write again" if s and s["text"] else "Write")
        self.write_button.setVisible(s is not None and not self.editing)
        self.write_button.setEnabled(free and bool(s and s["papers"]))
        self.edit_button.setVisible(s is not None and not self.editing)
        self.edit_button.setEnabled(bool(s) and not s["new_text"])
        self.save_button.setVisible(self.editing)
        self.cancel_button.setVisible(self.editing)
        self.cost.setText(calls_text(self.review) if there and free else "")
        self.write_all.setVisible(free and not self.editing)
        self.write_all.setEnabled(there and any(not x["text"] for x in self.review["sections"]))
        self.stop_button.setVisible(self._busy)

    def _select(self) -> None:
        if self.leave():
            self.selected.emit(self.box.currentData())
        else:
            self.box.setCurrentIndex(self.box.findData(self.review["id"]))

    # ------------------------------------------------------------------ the outline
    def _go(self, item: Optional[QListWidgetItem]) -> None:
        wanted = item.data(_KEY) if item else ""
        if wanted and wanted != self._at:
            if self.leave():
                self._at = wanted
                self._fill()
            else:
                self.set_review(self.review)                    # puts the selection back

    def _frames(self) -> List[dict]:
        return [{k: s[k] for k in ("id", "title", "point", "papers")} for s in self.review["sections"]]

    def _moved(self) -> None:
        order = [self.outline.item(i).data(_KEY) for i in range(self.outline.count())]
        frames = {f["id"]: f for f in self._frames()}
        if order != list(frames) and set(order) == set(frames):
            self.sections_changed.emit([frames[i] for i in order])

    def _edit_section(self, section: Optional[dict]) -> None:
        if self.review is None or self._busy:
            return
        form = SectionForm(self.review["papers"], section, self)
        if form.exec() == QDialog.DialogCode.Accepted:
            frames = self._frames()
            if section is None:
                frames.append(form.fields())
            else:
                frames = [{**f, **form.fields()} if f["id"] == section["id"] else f for f in frames]
            self.sections_changed.emit(frames)

    def _remove_section(self) -> None:
        s = self.section()
        if s and (not (s["text"] or s["new_text"]) or self._sure("Delete the section", f"Delete “{s['title']}” with its text?")):
            self._end_edit()
            self.sections_changed.emit([f for f in self._frames() if f["id"] != s["id"]])

    def _ask_outline(self) -> None:
        if self.leave() and (not any(s["text"] or s["new_text"] for s in self.review["sections"])
                             or self._sure("Make a new outline", "A new outline replaces all sections, with the texts you have now. Go on?")):
            self.outline_requested.emit()

    def _sure(self, title: str, question: str) -> bool:
        return QMessageBox.question(self, title, question) == QMessageBox.StandardButton.Yes

    # ------------------------------------------------------------------ the text
    def _link(self, url: QUrl) -> None:
        side, _, n = url.toString().partition(":")
        s = self.section()
        sources = s["new_sources" if side == "new" else "sources"] if s else []
        if n.isdigit() and 0 < int(n) <= len(sources):
            self.source_requested.emit(sources[int(n) - 1])

    def edit(self) -> None:
        s = self.section()
        if s and not s["new_text"]:
            self.editor.setPlainText(s["text"])
            self.editor.document().setModified(False)
            self.pages.setCurrentIndex(1)
            self.marks_part.hide()
            self._buttons()
            self.editor.setFocus()

    def _save(self) -> None:
        self.text_changed.emit(self._at, self.editor.toPlainText())

    def saved(self) -> None:
        """The service has the text."""
        self._end_edit()

    def _end_edit(self) -> None:
        self.editor.document().setModified(False)
        self.pages.setCurrentIndex(0)
        if self.review is not None:
            self._fill()

    def leave(self) -> bool:
        """Before something else is shown: a text that is not saved is not dropped without asking."""
        if self.editing:
            if self.editor.document().isModified() and not self._sure("Text not saved", "Leave the text without saving your changes?"):
                return False
            self._end_edit()
        return True

    def reject(self) -> None:
        if self.leave():
            super().reject()

    def closeEvent(self, event) -> None:
        if self.leave():
            super().closeEvent(event)
        else:
            event.ignore()

    def _seen(self) -> None:
        item = self.marks.currentItem()
        if item is not None:
            self.seen.emit(self._at, [item.data(_KEY)])
