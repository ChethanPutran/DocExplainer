"""Start the backend service together with the app (``doc-explainer --with-server``).

The service stays a program of its own: this only runs ``doc-explainer-server`` when nothing answers at the app's address.
The app holds the other end of the service's standard input. The system closes it however the app ends, also when it is
killed, and the service then stops as soon as nobody needs it (``--stop-with-parent``).
"""
from __future__ import annotations

import logging
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Callable, List, Optional
from urllib.parse import urlsplit

from doc_explainer_ui.config import OWN_ENVIRONMENT

logger = logging.getLogger(__name__)

START_TIMEOUT_S = 90            # the first start loads the embedding model from disk
COMMAND = "doc-explainer-server"
SERVE = "--serve"               # the frozen app's one executable plays the service with it (scripts/frozen_entry.py, D26)


def server_command() -> List[str]:
    """How to start the service: installed, its script beside Python; frozen, the app's own executable as the service."""
    if getattr(sys, "frozen", False):
        return [sys.executable, SERVE]
    return [str(Path(sys.executable).parent / COMMAND)]


def can_start(url: str) -> bool:
    """Only a plain address on this computer: the app cannot start a service somewhere else."""
    parts = urlsplit(url)
    return parts.scheme == "http" and parts.hostname in ("localhost", "127.0.0.1", "::1")


def show_logs(files: List[Path]) -> bool:
    """A terminal window that follows the files until the app is closed. For development."""
    follow = ["tail", f"--pid={os.getpid()}", "-q", "-n", "50", "-F", *map(str, files)]
    for terminal, options in (("gnome-terminal", ["--title=Doc Explainer server", "--"]), ("konsole", ["-e"]), ("x-terminal-emulator", ["-e"]),
                              ("xterm", ["-e"])):
        if shutil.which(terminal):
            try:
                subprocess.Popen([terminal, *options, *follow], stdin=subprocess.DEVNULL, start_new_session=True)
                return True
            except OSError as e:
                logger.warning("Could not open %s: %s", terminal, e)
    logger.warning("No terminal program was found. The server's output is in %s", files[0])
    return False


def _pack_folders() -> list:
    from ...config import UIConfig
    from . import web_pack
    pack_file = web_pack.PACKS
    return web_pack.pack_folders(UIConfig.load().addons.location, pack_file) if pack_file.exists() else []


class LocalServer:
    def __init__(self, url: str, log_file: Path, api_key: Optional[str] = None, command: Optional[List[str]] = None):
        parts = urlsplit(url)
        self.log_file, self.api_key = Path(log_file), api_key
        self.command = [*(command or server_command()), "--host", parts.hostname, "--port", str(parts.port or 80),
                        "--stop-with-parent"]
        self.process: Optional[subprocess.Popen] = None

    def start(self, answers: Callable[[], bool], waiting: Callable[[], None] = lambda: None, timeout: float = START_TIMEOUT_S) -> bool:
        """Run it and wait until it answers. ``waiting`` is called meanwhile. False if it stopped or takes too long."""
        # the service reads .env in its own way; the app's reading of it would give it another data folder
        env = dict(OWN_ENVIRONMENT, **({"DOC_EXPLAINER_API_KEY": self.api_key} if self.api_key else {}))   # not on the command line
        # its log file has everything; its console (our log_file) keeps what comes before logging starts, and crashes, not a second copy
        env["DOC_EXPLAINER_LOGGING_CONSOLE_ENABLED"] = "false"
        folders = _pack_folders()                              # the program without Python: where its packs go (D26 X8)
        if folders:
            env["DOC_EXPLAINER_PACKS"] = os.pathsep.join(folders)
        try:
            with open(self.log_file, "wb") as output:          # one run; app.log keeps the history
                self.process = subprocess.Popen(self.command, stdin=subprocess.PIPE, stdout=output, stderr=output, env=env,
                                                start_new_session=True)     # Ctrl+C in the app's terminal is not for it
        except OSError as e:
            logger.error("Could not start the service: %s", e)
            return False
        logger.info("Started the service (process %s); its output goes to %s", self.process.pid, self.log_file)
        end, next_check = time.monotonic() + timeout, 0.0
        while time.monotonic() < end:
            if self.process.poll() is not None:
                logger.error("The service stopped with code %s. See %s", self.process.returncode, self.log_file)
                return False
            if time.monotonic() >= next_check:
                if answers():
                    return True
                next_check = time.monotonic() + 0.5
            waiting()
            time.sleep(0.02)
        logger.warning("The service has not answered after %s seconds", timeout)
        return False

    def stop(self, busy: Callable[[], bool]) -> None:
        """Stop the service this app started, unless it is still processing documents."""
        if self.process is None or self.process.poll() is not None:
            return
        if busy():
            logger.info("The service is still processing documents, so it stops by itself when it has finished")
            return
        self.process.terminate()
        try:
            self.process.wait(10)
        except subprocess.TimeoutExpired:
            logger.warning("The service is taking long to stop; it was asked to")
