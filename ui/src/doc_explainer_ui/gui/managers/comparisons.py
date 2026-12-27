"""Comparisons of papers: what ``WindowManager`` does for the Compare window (docs/design/d15-compare-papers.md).

The service reads one paper for each request. The queue of papers is here, so stopping and going on need nothing on the server."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from PySide6.QtWidgets import QFileDialog, QMessageBox, QWidget

from doc_explainer_sdk.errors import AuthenticationError, ServerUnavailableError

from ..windows.compare_window import COLUMNS, CompareWindow, SetupDialog
from ..windows.research_window import by_text


def _message(e: BaseException) -> str:
    return getattr(e, "message", None) or str(e)


class PaperComparisons:
    def __init__(self, wm: Any):
        self._wm, self._bg, self.client = wm, wm._bg, wm.client
        window = self.window = CompareWindow(wm.main_window if isinstance(wm.main_window, QWidget) else None)
        self._errors: Dict[str, str] = {}
        self._queue: List[dict] = []                # {doc_id, columns, again}: still to read
        self._total, self._running, self._stopping = 0, False, False
        self._load = 0                              # the newest loading: an older answer is dropped
        window.selected.connect(self.select)
        window.new_requested.connect(lambda: self.set_up())
        window.change_requested.connect(lambda: self.set_up(window.comparison))
        window.delete_requested.connect(self._delete)
        window.refresh_requested.connect(lambda: self.load(self._current()))
        window.read_requested.connect(self.read)
        window.stop_requested.connect(self.stop)
        window.retry_requested.connect(lambda doc_id: self.read(doc_id))
        window.again_requested.connect(lambda doc_id, columns: self._start([{"doc_id": doc_id, "columns": columns, "again": True}]))
        window.edited.connect(self._edit)
        window.source_requested.connect(lambda doc_id, where: wm.show_source(doc_id, where, window))
        window.open_requested.connect(self._open)
        window.export_requested.connect(self._export)
        window.review_requested.connect(lambda collection: wm.show_review_drafts(collection))
        window.finished.connect(lambda _: self.stop())

    @property
    def busy(self) -> bool:
        return self._running

    def _current(self) -> str:
        return (self.window.comparison or {}).get("id", "")

    def _do(self, what: str, call: Callable[[], Any], then: Callable[[Any], None]) -> None:
        self._bg.run(lambda emit, cancel: call(), on_done=then, on_error=lambda e: self.window.status.setText(f"{what} failed: {_message(e)}"))

    # ------------------------------------------------------------------ the window
    def show(self, collection: Optional[dict] = None) -> None:
        """``collection``: show the comparison made last for it, or ask what to compare."""
        self.window.show()
        self.window.raise_()
        self.window.activateWindow()
        if self.busy:
            self.window.status.setText("Papers are being read. Stop that first to change to another comparison.")
            return
        self.load("" if collection else self._current(), collection)

    def load(self, comparison_id: str = "", collection: Optional[dict] = None) -> None:
        """All comparisons, and the table of one: the given one, that of the collection, or the one changed last."""
        if self.busy:
            return
        self._load += 1
        number = self._load

        def work():
            found = self.client.list_comparisons()
            mine = [c for c in found if c.collection_id == collection["id"]] if collection else found
            chosen = next((c for c in mine if c.id == comparison_id), mine[0] if mine else None)
            bylines = {p.id: ", ".join(str(v) for v in (by_text(p.authors), p.year) if v) for p in self.client.research_papers()} if chosen else {}
            return [c.model_dump() for c in found], bylines, self.client.get_comparison(chosen.id).model_dump() if chosen else None

        def then(result):
            if number != self._load or self.busy:
                return
            found, self.window.bylines, shown = result
            self.window.status.setText("")
            self.window.set_comparisons(found, shown["id"] if shown else "")
            self._show(shown)
            if shown is None:
                self.set_up(collection=collection)
        self._do("Loading the comparisons", work, then)

    def select(self, comparison_id: str) -> None:
        self.load(comparison_id)

    def _show(self, comparison: Optional[dict]) -> None:
        missing = {m["doc_id"] for m in (comparison or {}).get("missing", ())}
        self._errors = {d: text for d, text in self._errors.items() if d in missing}
        self.window.set_comparison(comparison, self._errors)

    # ------------------------------------------------------------------ which papers and columns
    def set_up(self, comparison: Optional[dict] = None, collection: Optional[dict] = None) -> None:
        def then(papers):
            known = [p.model_dump(mode="json") for p in papers]
            ids = {p["id"] for p in known}
            rows = [{"id": r["paper_id"] or f"doc:{r['doc_id']}", "title": r["title"]} for r in (comparison or {}).get("rows", ())]
            ticked = [r["id"] for r in rows] if comparison else [i for i in (collection or {}).get("paper_ids", ()) if i in ids]
            known += [r for r in rows if r["id"] not in ids and r["id"] != "doc:"]
            if not known:
                self.window.status.setText("There are no papers yet. Add some in the Research window.")
                return
            c = comparison or {}
            dialog = SetupDialog(known, ticked, c.get("name") or (collection or {}).get("name", ""), c.get("columns") or tuple(COLUMNS), not comparison, self.window)
            if not dialog.exec():
                return
            name, columns = dialog.name.text().strip(), dialog.chosen_columns()
            papers_ = [{"doc_id": i[4:]} if i.startswith("doc:") else {"paper_id": i} for i in dialog.papers()]
            if comparison:
                call = lambda: self.client.update_comparison(comparison["id"], name=name, papers=papers_, columns=columns)          # noqa: E731
            else:
                call = lambda: self.client.create_comparison(name, papers_, columns, (collection or {}).get("id"))                  # noqa: E731
            self._do("Saving the comparison", call, lambda saved: self.load(saved.id))
        self._do("Loading the papers", self.client.research_papers, then)

    def _delete(self) -> None:
        c = self.window.comparison
        if c and QMessageBox.question(self.window, "Delete the comparison", f"Delete “{c['name']}”? What was read from its papers stays, and so does what "
                                      "you wrote in the cells.") == QMessageBox.StandardButton.Yes:
            self._do("Deleting the comparison", lambda: self.client.delete_comparison(c["id"]), lambda _: self.load() if self.window.box.count() > 1 else self._gone())

    def _gone(self) -> None:
        self.window.set_comparisons([])
        self._show(None)

    # ------------------------------------------------------------------ reading the papers
    def read(self, only: str = "") -> None:
        """The cards that are missing, or of one document."""
        self._start([{**m, "again": False} for m in (self.window.comparison or {}).get("missing", ()) if only in ("", m["doc_id"])])

    def _start(self, queue: List[dict]) -> None:
        if self.busy or not queue:
            return
        self._load += 1                             # a loading on its way would show the table as it was before
        self._queue, self._total, self._running, self._stopping = queue, len(queue), True, False
        self._next()

    def stop(self) -> None:
        """The paper that is being read is paid for already: it is finished and kept."""
        if self.busy and not self._stopping:
            self._stopping = True
            self.window.status.setText("Stopping after this paper...")

    def _next(self) -> None:
        if not self._queue or self._stopping:
            left, self._running = len(self._queue), False
            failed = sum(m["doc_id"] in self._errors for m in (self.window.comparison or {}).get("missing", ()))
            self.window.set_reading(False, "", f"Stopped. {left} not read." if left else
                                    f"{failed} could not be read. The reason is in the table." if failed else "")
            return
        job, comparison_id = self._queue.pop(0), self._current()
        doc_id = job["doc_id"]
        title = next((r["title"] for r in self.window.comparison["rows"] if r["doc_id"] == doc_id), "")
        self._errors.pop(doc_id, None)
        self.window.set_comparison(self.window.comparison, self._errors)
        self.window.set_reading(True, doc_id, f"Reading “{title}”, paper {self._total - len(self._queue)} of {self._total}",
                                self._total - len(self._queue) - 1, self._total)

        def work(emit, cancel):
            self.client.read_card(doc_id, job["columns"], job["again"])
            return self.client.get_comparison(comparison_id).model_dump()

        def done(comparison):
            self._show(comparison)
            self._next()

        def failed(e):
            self._errors[doc_id] = _message(e)
            self.window.set_comparison(self.window.comparison, self._errors)
            if isinstance(e, (ServerUnavailableError, AuthenticationError)):
                self._stopping = True               # the others would fail in the same way
                self._queue.insert(0, job)
            self._next()
        self._bg.run(work, on_done=done, on_error=failed)

    # ------------------------------------------------------------------ cells
    def _edit(self, doc_id: str, column: str, text: str) -> None:
        comparison_id = self._current()

        def work():
            self.client.change_card(doc_id, {column: text or None})
            return self.client.get_comparison(comparison_id).model_dump()
        self._do("Saving your text", work, lambda c: self._show(c) if c["id"] == self._current() else None)

    def _open(self, paper_id: str) -> None:
        def then(papers):
            paper = next((p for p in papers if p.id == paper_id), None)
            if paper is None:
                self.window.status.setText("This paper is not in your list of papers any more.")
            else:
                self.window.status.setText("“Refresh” puts the paper into the table when it has been processed.")
                self._wm.open_paper(paper.model_dump(mode="json"))
        self._do("Opening the paper", self.client.research_papers, then)

    # ------------------------------------------------------------------ export
    def _export(self) -> None:
        c = self.window.comparison
        path, kind = QFileDialog.getSaveFileName(self.window, "Export the comparison", f"{c['name'].replace('/', '-')}.md", "Markdown (*.md);;CSV (*.csv)")
        if not path:
            return
        if not Path(path).suffix or (kind.startswith("CSV") and path.lower().endswith(".md")):
            path = str(Path(path).with_suffix(".csv" if kind.startswith("CSV") else ".md"))
        as_csv = path.lower().endswith(".csv")

        def work():
            text = self.client.export_comparison(c["id"], "csv" if as_csv else "md").text
            Path(path).write_text(text, encoding="utf-8-sig" if as_csv else "utf-8", newline="")     # (Excel takes a CSV without the mark for Latin-1)
        self._do("Exporting", work, lambda _: self.window.status.setText(f"Saved {os.path.basename(path)}"))
