"""The service that an app started for itself (``--stop-with-parent``) ends when nobody needs it any more.

The app holds the other end of this process's standard input. The system closes that however the app ends (closed, killed,
crashed, out of memory), so nothing has to be cleaned up by the app. The service then still finishes the documents it is
processing, and stays while anybody uses it: the reader may have opened the app again meanwhile, and that one found it
answering. An open app asks for ``/health`` every minute.
"""
from __future__ import annotations

import logging
import os
import signal
import threading
import time
from typing import Any, Callable

logger = logging.getLogger(__name__)

QUIET_S = 180.0           # no request for this long: nobody is there (three times what an open app lets pass)
CHECK_S = 5.0


class RequestClock:
    """ASGI middleware: how long ago the last request ended. A streamed answer counts until its last word."""

    def __init__(self, app: Any, clock: "Quiet"):
        self.app, self.clock = app, clock

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        self.clock.running += 1
        try:
            await self.app(scope, receive, send)
        finally:
            self.clock.running -= 1
            self.clock.last = time.monotonic()


class Quiet:
    def __init__(self) -> None:
        self.running, self.last = 0, time.monotonic()

    def seconds(self) -> float:
        return 0.0 if self.running else time.monotonic() - self.last


def _stop_this_process() -> None:
    os.kill(os.getpid(), signal.SIGTERM)            # uvicorn then ends as it does on Ctrl+C


def stop_with_parent(app: Any, stdin: int = 0, stop: Callable[[], None] = _stop_this_process, quiet_s: float = QUIET_S,
                     check_s: float = CHECK_S) -> threading.Thread:
    """Call before the server starts. ``app`` is the FastAPI application; ``stdin`` a file descriptor."""
    clock = Quiet()
    app.add_middleware(RequestClock, clock=clock)

    def needed() -> bool:
        service = getattr(app.state, "service", None)
        return clock.seconds() < quiet_s or (service is not None and service.is_processing())

    def watch() -> None:
        try:
            while os.read(stdin, 1024):             # (not sys.stdin: a thread waiting in it can crash the end of the program)
                pass
        except OSError:
            pass
        logger.info("The app that started this service has gone. It stops when it has nothing to do and nobody asks it anything")
        while needed():
            time.sleep(check_s)
        logger.info("Nobody needs this service any more: stopping")
        stop()

    thread = threading.Thread(target=watch, name="stop-with-parent", daemon=True)
    thread.start()
    return thread
