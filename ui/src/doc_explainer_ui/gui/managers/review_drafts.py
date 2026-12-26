"""Drafts of literature reviews: what ``WindowManager`` does for their window (docs/design/d16-literature-review.md).

Reading papers, the outline and each section are one request each. They wait in a queue here, one after the other."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Callable, List, NamedTuple, Optional

from PySide6.QtWidgets import QFileDialog, QMessageBox, QWidget

from doc_explainer_sdk.errors import AuthenticationError, ServerUnavailableError

from ..utils.own_words import own_words
from ..widgets.viewers.highlights import HighlightStore
from ..windows.review_draft_window import ReviewDraftWindow, ReviewForm


class Job(NamedTuple):
    what: str
    call: Callable[[], Any]


def _message(e: BaseException) -> str:
    return getattr(e, "message", None) or str(e)


class ReviewDrafts:
    def __init__(self, wm: Any):
        self._wm, self._bg, self.client = wm, wm._bg, wm.client
        window = self.window = ReviewDraftWindow(wm.main_window if isinstance(wm.main_window, QWidget) else None)
        self._queue: List[Job] = []
        self._running, self._stopping, self._problems, self._load = False, False, [], 0
        window.selected.connect(self.load)
        window.new_requested.connect(lambda: self.set_up())
        window.change_requested.connect(lambda: self.set_up(window.review))
        window.delete_requested.connect(self._delete)
        window.refresh_requested.connect(lambda: self.load(self._id()))
        window.outline_requested.connect(self.outline)
        window.write_requested.connect(self.write)
        window.stop_requested.connect(self.stop)
        window.sections_changed.connect(self._sections)
        window.text_changed.connect(self._save_text)
        window.chosen.connect(lambda s, new: self._change("Choosing the text", lambda i: self.client.change_section(i, s, take_new=new)))
        window.seen.connect(lambda s, marks: self._change("Saving", lambda i: self.client.change_section(i, s, seen=marks)))
        window.source_requested.connect(self.show_source)
        window.export_requested.connect(self._export)
        window.finished.connect(lambda _: self.stop())

    @property
    def busy(self) -> bool:
        return self._running

    def _id(self) -> str:
        return (self.window.review or {}).get("id", "")

    def _do(self, what: str, call: Callable[[], Any], then: Callable[[Any], None], failed: Callable[[], None] = lambda: None) -> None:
        def problem(e):
            self.window.status.setText(f"{what} failed: {_message(e)}")
            failed()
        self._bg.run(lambda emit, cancel: call(), on_done=then, on_error=problem)

    # ------------------------------------------------------------------ the window
    def show(self, collection: Optional[dict] = None) -> None:
        """``collection``: show the review written last for it, or ask what it should be about."""
        self.window.show()
        self.window.raise_()
        self.window.activateWindow()
        if self.busy:
            self.window.status.setText("The model is still writing. Stop that first to change to another review.")
        elif self.window.leave():
            self.load("" if collection else self._id(), collection)

    def load(self, review_id: str = "", collection: Optional[dict] = None) -> None:
        if self.busy:
            return
        self._load += 1
        number = self._load

        def work():
            found = self.client.list_reviews()
            mine = [r for r in found if r.collection_id == collection["id"]] if collection else found
            chosen = next((r for r in mine if r.id == review_id), mine[0] if mine else None)
            return [r.model_dump() for r in found], self.client.get_literature_review(chosen.id).model_dump() if chosen else None

        def then(result):
            if number != self._load or self.busy:
                return
            found, review = result
            self.window.status.setText("")
            self.window.set_reviews(found, review["id"] if review else "")
            self._show(review)
            if review is None and collection is not None:
                self.set_up(collection=collection)
        self._do("Loading the reviews", work, then)

    def _show(self, review: Optional[dict]) -> None:
        other = (review or {}).get("id") != self._id()
        self.window.set_review(review)
        if other:
            self.window.use_own.setChecked(False)                       # said for each review anew: it is the reader's own writing
        files = self._files([p["paper_id"] for p in (review or {}).get("papers", ())])
        there = sum(p["notes"] for p in (review or {}).get("papers", ()))
        self._bg.run(lambda emit, cancel: len(own_words(files, lambda path: HighlightStore(path).file)),
                     on_done=lambda n: self.window.set_own_count(n + there), on_error=lambda e: self.window.set_own_count(there))

    def _files(self, paper_ids: List[str]) -> List[tuple]:
        """(doc_id, file) of these papers, for those that are on this computer."""
        docs = [p["doc_id"] for p in (self.window.review or {}).get("papers", ()) if p["paper_id"] in paper_ids and p["doc_id"]]
        return [(d, path) for d in docs if (path := self._wm.recents.path_for(d))]

    def set_up(self, review: Optional[dict] = None, collection: Optional[dict] = None) -> None:
        def then(papers):
            known = [{"id": p.id, "title": p.title} for p in papers]
            ids = {p["id"] for p in known}
            before = [p["paper_id"] for p in review["papers"]] if review else [i for i in (collection or {}).get("paper_ids", ()) if i in ids]
            known += [{"id": p["paper_id"], "title": p["title"]} for p in (review or {}).get("papers", ()) if p["paper_id"] not in ids]
            if not known:
                self.window.status.setText("There are no papers yet. Add some in the Research window.")
                return
            form = ReviewForm(known, before, review, (collection or {}).get("name", ""), self.window)
            if not form.exec():
                return
            fields = form.fields()
            if review:
                self._do("Saving the review", lambda: self.client.update_review(review["id"], **fields), lambda saved: self.load(saved.id))
            else:
                self._do("Saving the review", lambda: self.client.create_review(**fields, collection_id=(collection or {}).get("id")), lambda saved: self.load(saved.id))
        self._do("Loading the papers", self.client.research_papers, then)

    def _delete(self) -> None:
        r = self.window.review
        if r and QMessageBox.question(self.window, "Delete the review", f"Delete “{r['name']}” with all its texts? What was read from the papers stays."
                                      ) == QMessageBox.StandardButton.Yes:
            self.window._end_edit()
            self._do("Deleting the review", lambda: self.client.delete_review(r["id"]), lambda _: self.load())

    # ------------------------------------------------------------------ the model
    def _reading(self, paper_ids: Optional[List[str]] = None) -> List[Job]:
        """One for each paper that has a text but no card."""
        return [Job(f"Reading {p['title']}", lambda d=p["doc_id"]: self.client.read_card(d)) for p in self.window.review["papers"]
                if p["state"] == "unread" and (paper_ids is None or p["paper_id"] in paper_ids)]

    def outline(self) -> None:
        if self.window.review and not self.busy:
            i = self._id()                                              # (the window has asked if there are texts)
            self._start(self._reading() + [Job("Planning the sections", lambda: self.client.outline_review(i, replace=True))])

    def write(self, section_ids: List[str]) -> None:
        if not self.window.review or self.busy:
            return
        i, use = self._id(), self.window.use_own.isChecked()
        chosen = [s for s in self.window.review["sections"] if s["id"] in section_ids and s["papers"]]

        def job(s: dict) -> Job:
            files = self._files(s["papers"]) if use else []
            return Job(f"Writing {s['title']}", lambda: self.client.write_section(
                i, s["id"], use, own_words(files, lambda path: HighlightStore(path).file) or None))
        if chosen:
            self._start(self._reading([p for s in chosen for p in s["papers"]]) + [job(s) for s in chosen])
        else:
            self.window.status.setText("Give the sections papers first.")

    def _start(self, queue: List[Job]) -> None:
        self._load += 1
        self._queue, self._total, self._running, self._stopping, self._problems = queue, len(queue), True, False, []
        self._next()

    def stop(self) -> None:
        if self.busy and not self._stopping:
            self._stopping = True
            self.window.status.setText("Stopping after this request...")

    def _next(self) -> None:
        if not self._queue or self._stopping:
            left, self._running = len(self._queue), False
            said = ([f"Stopped, {left} not done."] if left else []) + self._problems[:3]
            self.window.set_busy(False, " ".join(said))
            return
        job, review_id = self._queue.pop(0), self._id()
        self.window.set_busy(True, f"{job.what} ({self._total - len(self._queue)} of {self._total})")

        def work(emit, cancel):
            job.call()
            return self.client.get_literature_review(review_id).model_dump()

        def done(review):
            self._show(review)
            self._next()

        def failed(e):
            self._problems.append(f"{job.what} failed: {_message(e)}")
            if isinstance(e, (ServerUnavailableError, AuthenticationError)):
                self._stopping = True                                   # the others would fail in the same way
            self._next()
        self._bg.run(work, on_done=done, on_error=failed)

    # ------------------------------------------------------------------ what the reader changes
    def _change(self, what: str, call: Callable[[str], Any], then: Callable[[], None] = lambda: None) -> None:
        review_id = self._id()

        def done(review):
            if review.id == self._id():
                self._show(review.model_dump())
                then()
        self._do(what, lambda: call(review_id), done, lambda: self.window.set_review(self.window.review))      # the outline as it is on the server

    def _sections(self, frames: List[dict]) -> None:
        self._change("Saving the outline", lambda i: self.client.update_review(i, sections=frames))

    def _save_text(self, section_id: str, text: str) -> None:
        self._change("Saving the text", lambda i: self.client.change_section(i, section_id, text=text), self.window.saved)

    # ------------------------------------------------------------------ sources and files
    def show_source(self, source: dict) -> None:
        if not source["doc_id"]:
            self.window.status.setText("This document is not in your library any more.")
        elif source["kind"] != "paper" and not source["page"]:
            self.window.status.setText("This is one of your own notes. Its words are not kept in the review.")
        else:
            self._wm.show_source(source["doc_id"], {"page": source["page"], "passage": source["passage"], "sentence": source["quote"],
                                                    "section": source["section"], "title": source["label"]}, self.window)

    def _export(self) -> None:
        r = self.window.review
        open_ = sum(not m["seen"] for s in r["sections"] for m in s["marks"])
        if open_ and QMessageBox.question(self.window, "Export the review", f"{open_} sentence{'s have' if open_ != 1 else ' has'} no source, or a number that is not in the "
                                          "source, and you have not looked at them. They get a remark in the file. Export now?") != QMessageBox.StandardButton.Yes:
            return
        name = "".join(c for c in r["name"] if c.isalnum() or c in " -_").strip() or "review"
        path, kind = QFileDialog.getSaveFileName(self.window, "Export the review", f"{name}.md", "Markdown for Pandoc (*.md);;LaTeX (*.tex)")
        if not path:
            return
        if Path(path).suffix.lower() not in (".md", ".tex") or (kind.startswith("LaTeX") and path.lower().endswith(".md")):
            path = str(Path(path).with_suffix(".tex" if kind.startswith("LaTeX") else ".md"))

        def then(out):
            bib = Path(path).with_name(out.bib_filename)
            if bib.exists() and QMessageBox.question(self.window, "Export the review", f"Replace {bib.name} in this folder? The review needs its references there."
                                                     ) != QMessageBox.StandardButton.Yes:
                self.window.status.setText("Nothing was saved. Choose another name.")
                return
            try:
                Path(path).write_text(out.text, encoding="utf-8")
                bib.write_text(out.bib, encoding="utf-8")
            except OSError as e:
                self.window.status.setText(f"Saving failed: {e.strerror or e}")
                return
            gaps = f" {len(out.incomplete)} of the references lack something." if out.incomplete else ""
            self.window.status.setText(f"Saved {os.path.basename(path)} and {bib.name}.{gaps}")
        self._do("Exporting", lambda: self.client.export_review_draft(r["id"], Path(path).suffix.lower()[1:], Path(path).stem), then)
