"""The bell: what ``WindowManager`` does for the news (docs/design/d22-news.md). The lists are fetched here; the service chooses and writes."""
from __future__ import annotations

import datetime as dt
from typing import Any, Optional

from PySide6.QtWidgets import QWidget

from ..utils import clock
from ..utils.background import Cancelled
from ..utils.news_feed import fetch
from ..windows.news_window import NewsWindow

EVERY = ("week", "half")                    # everything else is off


def _message(e: BaseException) -> str:
    return getattr(e, "message", None) or str(e)


class NewsDesk:
    def __init__(self, wm: Any, transport=None):
        self._wm, self._bg, self.client, self._transport = wm, wm._bg, wm.client, transport
        self.window: Optional[NewsWindow] = None
        self._making = False

    def _every(self) -> str:
        return self._wm.config.news.every

    def show(self, make: bool = True) -> None:
        """``make=False``: only look; an issue that is due is not made now (it takes public services and a model request)."""
        if self.window is None:
            wm = self._wm
            window = self.window = NewsWindow(wm.main_window if isinstance(wm.main_window, QWidget) else None)
            window.shown.connect(lambda i: self._change("Marking the issue as read", lambda: self.client.update_news(i, True)))
            window.make_requested.connect(lambda: self.make(window.news["due"]))
            window.summary_requested.connect(self._write)
            window.delete_requested.connect(lambda i: self._change("Deleting the issue", lambda: self.client.delete_news(i)))
            window.open_requested.connect(self._open)
            window.add_requested.connect(self._add)
            window.next_requested.connect(self._open_mine)
        self.window.show()
        self.window.raise_()
        self.window.activateWindow()
        self.check(make)

    # ------------------------------------------------------------------ is there something new?
    def check(self, make: bool = True) -> None:
        """Ask our own service. Only if an issue is due, and the setting allows it, are the public ones asked."""
        every = self._every()

        def done(news):
            self._wm.main_window.toolbar.set_news_count(news.unread)
            if self.window is not None:
                self.window.set_news(news.model_dump())
            if news.due and make and every in EVERY:
                self.make(news.due.model_dump())

        def failed(e):                                      # without the service there is just no number
            if self.window is not None and not self._making:
                self.window.set_status(f"Could not load the news: {_message(e)}")
        self._bg.run(lambda emit, cancel: self.client.news(every if every in EVERY else "week", clock.zone_name() or None), on_done=done, on_error=failed)

    def make(self, due: Optional[dict]) -> None:
        if self._making or not due:
            return
        self._making = True
        self._say(f"Looking at what was published from {due['start']} to {due['end']}. This takes a minute or two...", True)
        every, how = self._every(), self._wm._in_language()

        def work(emit, cancel):
            def wait(seconds: float) -> None:
                if cancel.wait(seconds):
                    raise Cancelled()
            papers, counts = fetch(due, wait, self._transport)
            return self.client.make_news(due["start"], due["end"], every=every if every in EVERY else "week", papers=papers, counts=counts,
                                         time_zone=clock.zone_name() or None, **how)

        def done(_issue):
            self._making = False
            self._say("")
            self.check(make=False)

        def failed(e):
            self._making = False
            self._wm.logger.warning(f"The news could not be made: {_message(e)}")
            self._say(f"No new issue: {_message(e)}")
        self._bg.run(work, on_done=done, on_error=failed)

    def _say(self, text: str, busy: bool = False) -> None:
        if self.window is not None:
            self.window.set_status(text, busy)

    # ------------------------------------------------------------------ in the window
    def _change(self, label: str, call) -> None:
        self._bg.run(lambda emit, cancel: call(), on_done=lambda _: self.check(make=False), on_error=lambda e: self._say(f"{label} failed: {_message(e)}"))

    def _write(self, issue_id: str) -> None:
        self._say("Writing the summary...", True)
        how = self._wm._in_language()

        def done(_issue):
            self._say("")
            self.check(make=False)
        self._bg.run(lambda emit, cancel: self.client.write_news(issue_id, **how), on_done=done, on_error=lambda e: self._say(f"No summary: {_message(e)}"))

    def _open(self, paper: dict) -> None:
        if paper["paper_id"]:
            self._open_mine(paper["paper_id"])
        else:
            self._wm.main_window.open_link(paper["arxiv_id"])

    def _open_mine(self, paper_id: str) -> None:
        def done(papers):
            mine = next((p for p in papers if p.id == paper_id), None)
            if mine is not None:
                self._wm.open_paper(mine.model_dump(mode="json"))
        self._bg.run(lambda emit, cancel: self.client.research_papers(), on_done=done, on_error=lambda e: self._say(f"Could not open the paper: {_message(e)}"))

    def _add(self, paper: dict) -> None:
        year = 2000 + int(paper["arxiv_id"][:2]) if paper["arxiv_id"][:4].isdigit() and paper["arxiv_id"][4:5] == "." else dt.date.today().year

        def add():
            self.client.enqueue([self.client.add_paper(title=paper["title"], arxiv_id=paper["arxiv_id"], year=year).id])

        def failed(e):
            self._say(f"Not added: {_message(e)}")
            self.check(make=False)                          # its button works again
        self._wm._research("Adding the paper", add, lambda *_: self.check(make=False), failed)
