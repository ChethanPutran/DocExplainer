"""Quick pass: what ``WindowManager`` does for it (docs/design/d23-quick-pass.md)."""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

from PySide6.QtWidgets import QWidget

from ..utils.arxiv_abstract import arxiv_abstract
from ..windows.quick_pass_window import COLUMNS, DEEP, LET_GO, QuickPassWindow
from ..windows.research_window import COMPLETED


def _message(e: BaseException) -> str:
    return getattr(e, "message", None) or str(e)


class QuickPass:
    def __init__(self, wm: Any, transport=None):
        self._wm, self._bg, self.client, self._transport = wm, wm._bg, wm.client, transport
        window = self.window = QuickPassWindow(wm.main_window if isinstance(wm.main_window, QWidget) else None)
        self._papers: List[dict] = []               # of this pass, in the order in which it began: a decision does not move the rest
        self._at, self._turn, self._decided = 0, 0, 0
        self._from_arxiv = False                    # the reader said so, for this pass
        self._abstracts: Dict[str, str] = {}
        self._last: Optional[dict] = None           # what the last decision changed
        window.decided.connect(self.decide)
        window.next_requested.connect(self.next)
        window.undo_requested.connect(self.undo)
        window.open_requested.connect(lambda: wm.open_paper(self._papers[self._at]))
        window.points_requested.connect(self._read_points)
        window.abstracts_requested.connect(self._allow_arxiv)
        window.source_requested.connect(lambda place: wm.show_source(self._papers[self._at]["doc_id"], place, window))

    def start(self, papers: Sequence[dict]) -> None:
        if not papers:
            return
        self._papers, self._at, self._decided, self._last, self._from_arxiv = list(papers), 0, 0, None, False
        self.window.show()
        self.window.raise_()
        self.window.activateWindow()
        self._show()

    def _show(self) -> None:
        """As the paper is now: it can have been opened or changed since the pass began."""
        self._turn += 1
        turn, paper, window = self._turn, self._papers[self._at], self.window
        window.show_paper(paper, len(self._papers) - self._at - 1)
        kept, ask = self._abstracts.get(paper["id"], ""), self._from_arxiv

        def load(emit, cancel):
            now = next((p.model_dump(mode="json") for p in self.client.research_papers() if p.id == paper["id"]), None)
            if now is None:
                return None, None, None, "", ""
            if now["doc_id"]:
                return now, self.client.glance(now["doc_id"]).model_dump(), self.client.get_card(now["doc_id"]).model_dump()["cells"], "", ""
            if kept or not (ask and now["arxiv_id"]):
                return now, None, None, kept, ""
            try:
                return now, None, None, arxiv_abstract(now["arxiv_id"], self._transport), ""
            except Exception as e:  # noqa: BLE001 - a paper without its abstract can still be decided on
                return now, None, None, "", str(e)

        def done(answer):
            if turn != self._turn:
                return
            now, glance, card, abstract, problem = answer
            if now is None:                         # deleted meanwhile
                self.next()
                return
            self._papers[self._at] = window.paper = now
            if abstract:
                self._abstracts[now["id"]] = abstract
            window.set_busy(problem)
            window.set_page(glance, card, abstract)
            window.set_deciding(False)
        window.set_deciding(True)
        window.later.setEnabled(True)               # going on needs no answer
        self._bg.run(load, on_done=done, on_error=lambda e: turn == self._turn and window.set_busy(f"Could not load the paper: {_message(e)}"))

    def _allow_arxiv(self) -> None:
        self._from_arxiv = True
        self._show()

    def _read_points(self) -> None:
        turn, doc_id = self._turn, self._papers[self._at]["doc_id"]
        self.window.set_busy("Reading the paper. This takes about 20 seconds...")

        def done(_card):
            if turn == self._turn:
                self._show()
        self._bg.run(lambda emit, cancel: self.client.read_card(doc_id, list(COLUMNS)), on_done=done,
                     on_error=lambda e: turn == self._turn and self.window.set_busy(f"The paper could not be read: {_message(e)}"))

    # ------------------------------------------------------------------ deciding
    def next(self) -> None:
        self._turn += 1                             # an answer for the paper before is late
        if self._at + 1 < len(self._papers):
            self._at += 1
            self._show()
        elif self._decided:
            self.window.finished(self._decided)
        else:
            self.window.close()

    def decide(self, choice: str) -> None:
        self._turn += 1
        turn, at, paper = self._turn, self._at, self._papers[self._at]
        self.window.set_deciding(True)

        def call():
            queue = [q.paper.id for q in self.client.reading_queue()]
            if choice == LET_GO:
                self.client.update_paper(paper["id"], status="skipped")
            else:
                fields = {"depth": "deep" if choice == DEEP else "normal"}
                if paper["status"] == "skipped":    # it was let go before
                    fields["status"] = "not_started"
                self.client.update_paper(paper["id"], **fields)
                if paper["status"] not in COMPLETED:
                    self.client.enqueue([paper["id"]])
            return queue

        def done(queue, _papers):
            self._last = {"at": at, "id": paper["id"], "status": paper["status"], "depth": paper["depth"], "queue": queue}
            self._decided += 1
            self.window.offer_undo(paper["title"], choice)
            if turn == self._turn:
                self.next()

        def failed(e):
            if turn == self._turn:
                self.window.set_deciding(False)
                self.window.set_busy(f"Not saved: {_message(e)}")
        self._wm._research("Saving what you decided", call, done, failed)

    def undo(self) -> None:
        before, self._last = self._last, None
        if before is None:
            return
        self._turn += 1
        i = before["id"]

        def call():
            queue = before["queue"]
            if i in queue:
                self.client.update_paper(i, status=before["status"], depth=before["depth"])
                self.client.enqueue([i])
                there = {q.paper.id for q in self.client.reading_queue()}
                self.client.reorder_queue([q for q in queue if q in there])
            else:
                self.client.dequeue(i)
                self.client.update_paper(i, status=before["status"], depth=before["depth"])

        def done(*_):
            self._decided -= 1
            self._at = before["at"]
            self._show()
        self._wm._research("Taking it back", call, done, lambda e: self.window.set_busy(f"Not taken back: {_message(e)}"))
