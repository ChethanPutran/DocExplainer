"""Placing papers: what ``WindowManager`` does for the Place window and the areas (docs/design/d21-place-papers.md)."""
from __future__ import annotations

from collections import Counter
from typing import Any, Optional

from PySide6.QtWidgets import QWidget

from ..windows.place_window import AreasDialog, PlaceWindow


def _message(e: BaseException) -> str:
    return getattr(e, "message", None) or str(e)


class PaperPlacement:
    def __init__(self, wm: Any):
        self._wm, self._bg, self.client = wm, wm._bg, wm.client
        window = self.window = PlaceWindow(wm.main_window if isinstance(wm.main_window, QWidget) else None)
        self._paper: Optional[dict] = None
        self._turn = 0                              # the newest request of the window: an older answer is dropped
        window.compare_requested.connect(self.compare)
        window.save_requested.connect(self.save)
        window.areas_requested.connect(self.edit_areas)
        window.open_requested.connect(self._open)
        window.source_requested.connect(lambda place: wm.show_source(self._paper["doc_id"], place, window))

    def show(self, paper: dict) -> None:
        window = self.window
        if window.isVisible() and self._paper is not None and paper["id"] != self._paper["id"] and not window.may_leave():
            return
        self._turn += 1
        turn, self._paper = self._turn, paper

        def load(emit, cancel):
            return self.client.get_placement(paper["id"]), self.client.research_areas(), self.client.research_papers()

        def done(answer):
            if turn != self._turn:
                return
            placement, areas, papers = answer
            window.set_done()
            window.set_placement(paper, placement.model_dump(), [a.model_dump() for a in areas], [p.model_dump() for p in papers])
            window.show()
            window.raise_()
            window.activateWindow()
        self._bg.run(load, on_done=done, on_error=lambda e: self._wm._notify_error("Opening the paper's place", e))

    def compare(self, guess: Optional[dict], again: bool) -> None:
        paper, turn = self._paper, self._turn
        guessed = self.window.placement.get("guess") is not None

        def work(emit, cancel):
            return self.client.compare_placement(paper["id"], guess, skip=(guess is None and not guessed) or None, again=again or None), self.client.research_papers()

        def done(answer):
            if turn == self._turn:
                self.window.set_done()
                self.window.set_placement(paper, answer[0].model_dump(), self.window.areas, [p.model_dump() for p in answer[1]], keep_mine=True)

        def failed(e):
            if turn == self._turn:
                self.window.set_done(f"The paper could not be read: {_message(e)} What you wrote is still here.")
        self._bg.run(work, on_done=done, on_error=failed)

    def save(self, value: dict) -> None:
        paper, turn = self._paper, self._turn
        self.window.set_busy("Saving...")

        def saved(placement, papers):
            if turn != self._turn:
                return
            self.window.set_done("Saved. It is on the map now." if value["areas"] or value["relations"] else "Saved.")
            if self.window.value() == value:                    # titles that were added are papers now
                self.window.set_placement(paper, placement.model_dump(), self.window.areas, papers)

        def failed(e):
            if turn == self._turn:
                self.window.set_done(f"Not saved: {_message(e)}")
        self._wm._research("Saving the paper's place", lambda: self.client.save_placement(paper["id"], **value), saved, failed)

    def _open(self) -> None:
        self._wm.open_paper(self._paper)

    def edit_areas(self) -> None:
        def load(emit, cancel):
            return self.client.research_areas(), self.client.research_papers()

        def ask(answer):
            areas, papers = answer
            parent = self.window if self.window.isVisible() else self._wm.research_window
            dialog = AreasDialog([a.model_dump() for a in areas], Counter(a for p in papers for a in p.areas), parent)
            if dialog.exec():
                new, moved = dialog.value()
                self._wm._research("Saving the areas", lambda: self.client.save_areas(new, moved),
                                   lambda saved, _papers: self.window.set_areas([a.model_dump() for a in saved]))
        self._bg.run(load, on_done=ask, on_error=lambda e: self._wm._notify_error("Loading the areas", e))
