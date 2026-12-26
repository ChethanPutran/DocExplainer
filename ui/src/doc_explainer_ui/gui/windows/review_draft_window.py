"""The draft of a literature review: outline on the left, one section on the right (docs/design/d16-literature-review.md).

A pure view: ``set_review`` takes a plain dict, signals say what the reader wants; ``ReviewDrafts`` talks to the service."""
from __future__ import annotations

import re
from html import escape
from typing import Dict, Iterable, List, Optional, Sequence

from PySide6.QtCore import Qt, QUrl, Signal
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QDialog, QHBoxLayout, QLabel, QLineEdit, QListWidget, QListWidgetItem, QMessageBox,
                               QPlainTextEdit, QPushButton, QSizePolicy, QSpinBox, QSplitter, QStackedWidget, QTextBrowser, QVBoxLayout)

from ..styles.icons import icon
from .compare_window import _count
from .research_window import PaperPicker, _flat, _Form, _page, _row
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
            out += [linked(text[last:m["end"]]), f" <b>[{escape(mark_text(m))}]</b>"]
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
        self.resize(1120, 740)
        self.review: Optional[dict] = None
        self._busy, self._at = False, ""            # the section shown

        self.box = QComboBox()
        self.box.setMinimumWidth(260)
        self.box.activated.connect(lambda _: self._select())
        self.new_button, self.change_button, self.delete_button = _flat("New...", sign="add"), _flat("Question and papers...", sign="edit"), _flat("Delete...")
        self.new_button.clicked.connect(lambda: self.leave() and self.new_requested.emit())
        self.change_button.clicked.connect(lambda: self.leave() and self.change_requested.emit())
        self.delete_button.clicked.connect(self.delete_requested.emit)

        self.question = QLabel("")
        self.question.setWordWrap(True)
        self.outline = QListWidget()
        self.outline.setWordWrap(True)
        self.outline.setDragDropMode(QAbstractItemView.DragDropMode.InternalMove)
        self.outline.setDefaultDropAction(Qt.DropAction.MoveAction)
        self.outline.setToolTip("Drag a section to move it")
        self.outline.currentItemChanged.connect(lambda item, _: self._go(item))
        self.outline.model().rowsMoved.connect(lambda *_: self._moved())
        self.outline.itemDoubleClicked.connect(lambda _: self._edit_section(self.section()))
        self.outline_button = _flat("Make an outline", sign="outline")
        self.outline_button.clicked.connect(self._ask_outline)
        self.add_section, self.edit_section, self.remove_section = _flat("Add...", sign="add"), _flat("Edit..."), _flat("Delete")
        self.add_section.clicked.connect(lambda: self._edit_section(None))
        self.edit_section.clicked.connect(lambda: self._edit_section(self.section()))
        self.remove_section.clicked.connect(self._remove_section)
        self.unused = QLabel("")
        self.unused.setWordWrap(True)
        self.unused.setProperty("muted", True)
        left = _page(self.question, _row(self.outline_button, None), self.outline, _row(self.add_section, self.edit_section, self.remove_section, None), self.unused)

        self.title = QLabel("")
        self.title.setObjectName("reviewHeadline")
        self.title.setWordWrap(True)
        self.point = QLabel("")
        self.point.setWordWrap(True)
        self.point.setProperty("muted", True)
        self.text, self.new_text = self._reader(), self._reader()
        self.keep_button, self.take_button = _flat("Keep this one", sign="check"), _flat("Take this one", sign="check")
        self.keep_button.clicked.connect(lambda: self.chosen.emit(self._at, False))
        self.take_button.clicked.connect(lambda: self.chosen.emit(self._at, True))
        self.new_part = _page(QLabel("Written again"), self.new_text, _row(self.take_button, None))
        both = QSplitter()
        both.addWidget(_page(self.text, _row(self.keep_button, None)))
        both.addWidget(self.new_part)
        both.setChildrenCollapsible(False)
        self.editor = QPlainTextEdit()
        self.editor_hint = QLabel("[[1]] is the first source of this section. Leave it behind the statement it belongs to.")
        self.editor_hint.setProperty("muted", True)
        self.pages = QStackedWidget()
        self.pages.addWidget(both)
        self.pages.addWidget(_page(self.editor, self.editor_hint))
        self.marks = QListWidget()
        self.marks.setMaximumHeight(110)
        self.marks.setWordWrap(True)
        self.marks_text = QLabel("Look at these sentences again. This is advice, found by comparing words and numbers:")
        self.marks_text.setProperty("muted", True)
        self.seen_button = _flat("I have looked at it", sign="check")
        self.seen_button.clicked.connect(self._seen)
        self.marks_part = _page(self.marks_text, _row(self.marks, self.seen_button))
        self.marks_part.layout().setContentsMargins(0, 0, 0, 0)
        self.edit_button, self.save_button, self.cancel_button = _flat("Edit the text", sign="edit"), QPushButton("Save"), _flat("Cancel")
        self.write_button = _flat("Write", sign="summary")
        self.edit_button.clicked.connect(self.edit)
        self.save_button.clicked.connect(self._save)
        self.cancel_button.clicked.connect(self._end_edit)
        self.write_button.clicked.connect(lambda: self.leave() and self.write_requested.emit([self._at]))
        right = _page(self.title, self.point, self.pages, self.marks_part, _row(self.write_button, self.edit_button, self.save_button, self.cancel_button, None))
        right.layout().setStretchFactor(self.pages, 1)
        self.marks_part.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)
        split = QSplitter()
        split.addWidget(left)
        split.addWidget(right)
        split.setSizes([330, 790])
        split.setChildrenCollapsible(False)

        self.use_own = QCheckBox("Use my notes and highlights")
        self.use_own.setToolTip("They then go to the model with the request. They are not stored on the server.")
        self.status, self.cost = QLabel(""), QLabel("")
        self.status.setWordWrap(True)
        self.write_all, self.stop_button = QPushButton("Write what is missing"), _flat("Stop", "After the request that is running", "stop")
        self.write_all.clicked.connect(lambda: self.leave() and self.write_requested.emit([s["id"] for s in self.review["sections"] if not s["text"]]))
        self.stop_button.clicked.connect(self.stop_requested.emit)
        self.export_button, refresh, close = _flat("Export...", sign="export"), _flat("Refresh"), _flat("Close")
        self.export_button.clicked.connect(lambda: self.leave() and self.export_requested.emit())
        refresh.clicked.connect(lambda: self.leave() and self.refresh_requested.emit())
        close.clicked.connect(self.close)
        for b in self.findChildren(QPushButton) + [self.new_button, self.change_button, self.delete_button, self.write_all, self.stop_button, self.export_button, refresh, close]:
            b.setAutoDefault(False)
        doing = QHBoxLayout()
        doing.addWidget(self.status, 1)
        for w in (self.cost, self.write_all, self.stop_button):
            doing.addWidget(w)
        root = QVBoxLayout(self)
        root.addLayout(_row(self.box, self.new_button, self.change_button, self.delete_button, None, self.use_own))
        root.addWidget(split, 1)
        root.addLayout(doing)
        root.addLayout(_row(self.export_button, None, refresh, close))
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
        self.question.setVisible(bool(self.question.text()))
        self.outline.blockSignals(True)
        self.outline.clear()
        for s in sections:
            open_ = sum(not m["seen"] for m in s["marks"])
            state = "a new text to look at" if s["new_text"] else "not written yet" if not s["text"] else f"{open_} to look at" if open_ else ""
            item = QListWidgetItem("\n".join(x for x in (s["title"], ", ".join(x for x in (_count(len(s["papers"]), "paper"), state) if x)) if x), self.outline)
            item.setData(_KEY, s["id"])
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
                           "“New...” starts a review from your papers.")
        self.text.setHtml(section_html(s["text"], s["sources"], s["marks"]) if s else "")
        self.new_text.setHtml(section_html(s["new_text"], s["new_sources"], side="new") if s else "")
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
        self._buttons()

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
        self.write_all.setVisible(free)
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
