"""``doc-explainer --with-server``: the service is started when none answers, and stopped with the app when it is idle."""
import logging
import os
import signal
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest

from doc_explainer_sdk import DocExplainerError, ServerUnavailableError
from doc_explainer_ui.config import UIConfig
from doc_explainer_ui.gui.app import app as app_module
from doc_explainer_ui.gui.utils import local_server as ls
from doc_explainer_ui.gui.utils.background import Background

SERVER = "import os,sys,time; print('up', *sys.argv[1:], os.environ.get('DOC_EXPLAINER_API_KEY'), flush=True); time.sleep(60)"


def _server(tmp_path, code=SERVER, **more):
    return ls.LocalServer("http://127.0.0.1:8123", tmp_path / "server.log", command=[sys.executable, "-c", code], **more)


def test_it_waits_until_the_service_answers_and_keeps_its_output(tmp_path):
    server, painted = _server(tmp_path, api_key="k"), []
    try:
        assert server.start(lambda: "up" in server.log_file.read_text(), waiting=lambda: painted.append(1), timeout=20)
        assert painted and server.log_file.read_text().split() == ["up", "--host", "127.0.0.1", "--port", "8123", "--stop-with-parent", "k"]
        server.stop(busy=lambda: True)
        assert server.process.poll() is None                    # documents are being processed: left alone
        server.stop(busy=lambda: False)
        assert server.process.poll() is not None
    finally:
        server.process.kill()


def test_the_service_notices_that_the_app_was_killed(tmp_path):
    """ISS-0080: it stayed for good, and the next app took it for somebody else's."""
    service = ("import sys, pathlib; note = lambda s: pathlib.Path(sys.argv[-1] + s).touch(); "
               "note('.up'); sys.stdin.read(); note('.gone')")
    app = ("import os, signal, sys, time; from doc_explainer_ui.gui.utils.local_server import LocalServer; "
           "s = LocalServer('http://127.0.0.1:8123', sys.argv[1], command=[sys.executable, '-c', sys.argv[2]]); "
           "s.command.append(sys.argv[1]); assert s.start(lambda: os.path.exists(sys.argv[1] + '.up'), timeout=30); "
           "time.sleep(0.5); assert not os.path.exists(sys.argv[1] + '.gone'), 'it did not wait for the app'; os.kill(os.getpid(), signal.SIGKILL)")
    log = tmp_path / "server.log"
    ended = subprocess.run([sys.executable, "-c", app, str(log), service], timeout=60, env=dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path)))
    assert ended.returncode == -signal.SIGKILL
    end = time.monotonic() + 20
    while not (tmp_path / "server.log.gone").exists() and time.monotonic() < end:
        time.sleep(0.05)
    assert (tmp_path / "server.log.gone").exists()


def test_an_open_app_keeps_saying_that_it_is_there(qapp, pump):
    asked = []
    app = object.__new__(app_module.DocExplainerApp)
    app.client, app.window_manager = SimpleNamespace(health=lambda: asked.append(1)), SimpleNamespace(_bg=Background())
    app._say_hello()
    assert pump(lambda: asked == [1])


def test_the_service_does_not_copy_its_whole_log_into_server_log(tmp_path):
    """Its own log file has everything; server.log keeps what comes before logging starts, and crashes (ISS-0086)."""
    server = _server(tmp_path, "import os; print('console', os.environ.get('DOC_EXPLAINER_LOGGING_CONSOLE_ENABLED'), flush=True)")
    server.start(lambda: False, timeout=20)
    assert server.log_file.read_text().split() == ["console", "false"]


def test_it_does_not_pass_on_what_the_app_read_from_dotenv(tmp_path, monkeypatch):
    """The service would use another data folder than when it is started by hand, or not start at all."""
    # the environment the app was started in may hold it too (a shell that loads .env, ISS-0083): not what this test is about
    monkeypatch.delitem(ls.OWN_ENVIRONMENT, "DOC_EXPLAINER_DATA_DIR", raising=False)
    monkeypatch.setenv("DOC_EXPLAINER_DATA_DIR", "/from/dotenv")
    server = _server(tmp_path, "import os; print('dir', os.environ.get('DOC_EXPLAINER_DATA_DIR'), flush=True)")
    server.start(lambda: False, timeout=20)
    assert server.log_file.read_text().split() == ["dir", "None"]


def test_a_service_that_stops_or_does_not_exist_is_not_waited_for(tmp_path):
    assert not _server(tmp_path, "raise SystemExit('no model')").start(lambda: False, timeout=20)
    assert "no model" in (tmp_path / "server.log").read_text()
    gone = ls.LocalServer("http://localhost:1", tmp_path / "x.log", command=["/no/such/program"])
    assert not gone.start(lambda: False) and gone.stop(lambda: False) is None


@pytest.mark.parametrize("url, local", [("http://127.0.0.1:8000", True), ("http://localhost", True), ("http://srv:8000", False),
                                        ("https://localhost:8000", False)])
def test_only_a_service_on_this_computer_can_be_started(url, local):
    assert ls.can_start(url) is local


@pytest.mark.parametrize("asked, answer, starts", [(True, ServerUnavailableError("down"), True), (False, ServerUnavailableError("down"), False),
                                                  (True, None, False), (True, DocExplainerError("wrong key"), False)])
def test_the_app_starts_it_only_when_asked_and_nothing_answers(monkeypatch, asked, answer, starts):
    made, shown = [], []

    class Client:
        base_url, protocol = "http://127.0.0.1:8000", "rest"
        def __init__(self, *a, **k): pass
        def health(self):
            if answer and not made:
                raise answer
            return SimpleNamespace(version="1")

    monkeypatch.delenv("DOC_EXPLAINER_URL", raising=False)
    monkeypatch.setattr(app_module, "DocExplainerClient", Client)
    monkeypatch.setattr(app_module, "logging_http_client", lambda: None)
    monkeypatch.setattr(app_module, "show_logs", lambda files: shown.append([f.name for f in files]))
    monkeypatch.setattr(app_module, "LocalServer", lambda url, log, api_key: SimpleNamespace(start=lambda answers, waiting: made.append(url)))
    app = object.__new__(app_module.DocExplainerApp)
    app.app, app.ui_config, app.logger = SimpleNamespace(processEvents=None), UIConfig(), logging.getLogger("t")
    app.server_overrides, app.with_server, app.server_logs = {}, asked, True
    app._init_client()
    assert bool(made) is starts
    assert shown == [["server.log", "app.log", "http_logs.log"] if starts else ["http_logs.log"]]


def test_the_logs_open_in_a_terminal_that_closes_with_the_app(monkeypatch, tmp_path):
    run = []
    monkeypatch.setattr(ls.shutil, "which", lambda name: name == "gnome-terminal")
    monkeypatch.setattr(ls.subprocess, "Popen", lambda command, **k: run.append(command))
    assert ls.show_logs([tmp_path / "server.log"])
    assert run[0][0] == "gnome-terminal" and f"--pid={ls.os.getpid()}" in run[0] and str(tmp_path / "server.log") in run[0]
    monkeypatch.setattr(ls.shutil, "which", lambda name: None)
    assert not ls.show_logs([tmp_path / "server.log"])


def test_a_frozen_app_starts_its_own_executable_as_the_service(monkeypatch, tmp_path):
    """D26 X5: a frozen app has no doc-explainer-server beside Python; it starts itself with --serve."""
    monkeypatch.setattr(sys, "executable", "/opt/doc-explainer/doc-explainer")
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    server = ls.LocalServer("http://127.0.0.1:8123", tmp_path / "server.log")
    assert server.command == ["/opt/doc-explainer/doc-explainer", "--serve", "--host", "127.0.0.1", "--port", "8123", "--stop-with-parent"]
    monkeypatch.delattr(sys, "frozen")
    assert ls.LocalServer("http://127.0.0.1:8123", tmp_path / "server.log").command[0] == "/opt/doc-explainer/doc-explainer-server"


def test_the_program_without_python_always_starts_its_own_service(monkeypatch):
    from doc_explainer_ui.main import create_parser, starts_server

    plain, asked = create_parser().parse_args([]), create_parser().parse_args(["--with-server"])
    assert (starts_server(plain), starts_server(asked)) == (False, True)
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    assert starts_server(plain)
