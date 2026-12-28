"""A service an app started for itself ends when the app is gone, but not under the hands of whoever still uses it (ISS-0080)."""
import os
import sys
import threading
import time
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from doc_explainer.api.jobs import JobStore
from doc_explainer.api.parent import stop_with_parent


@pytest.fixture
def started():
    """A service with an app that holds its standard input; ``leave()`` ends the app."""
    app, (read, write), working, stopped = FastAPI(), os.pipe(), [], threading.Event()
    gate = threading.Event()
    app.state.service = SimpleNamespace(is_processing=lambda: bool(working))
    app.get("/health")(lambda: "ok")
    app.get("/slow")(lambda: gate.wait(10))
    held = [write]
    stop_with_parent(app, stdin=read, stop=stopped.set, quiet_s=0.4, check_s=0.02)
    yield SimpleNamespace(client=TestClient(app), working=working, stopped=stopped, gate=gate, leave=lambda: os.close(held.pop()))
    gate.set()
    if held:
        os.close(held.pop())
    stopped.wait(5)
    os.close(read)


def test_it_stays_while_the_app_is_there_and_stops_when_it_is_gone(started):
    assert not started.stopped.wait(0.8)
    started.leave()
    assert started.stopped.wait(5)


def test_documents_are_finished_first(started):
    started.working.append("a job")
    started.leave()
    assert not started.stopped.wait(0.8)
    started.working.clear()
    assert started.stopped.wait(5)


def test_another_app_that_found_it_answering_keeps_it(started):
    started.leave()
    for _ in range(10):
        started.client.get("/health")
        assert not started.stopped.wait(0.1)
    assert started.stopped.wait(5)


def test_an_answer_that_is_being_written_is_not_cut_off(started):
    asking = threading.Thread(target=started.client.get, args=("/slow",))
    asking.start()
    time.sleep(0.1)
    started.leave()
    assert not started.stopped.wait(0.8)
    started.gate.set()
    asking.join(5)
    assert started.stopped.wait(5)


def test_a_paused_job_does_not_keep_it(tmp_path):
    jobs = JobStore(tmp_path / "jobs.json")
    job = jobs.create("u", "a.pdf")["job_id"]
    assert jobs.processing()
    jobs.update(job, state="paused")
    assert not jobs.processing()


@pytest.mark.parametrize("arguments, watched", [([], 0), (["--stop-with-parent"], 1)])
def test_only_a_service_that_was_started_for_an_app_watches_it(monkeypatch, tmp_path, arguments, watched):
    import uvicorn
    from doc_explainer.api import cli, parent
    seen = []
    monkeypatch.setattr(uvicorn, "run", lambda app, **kw: None)
    monkeypatch.setattr(parent, "stop_with_parent", seen.append)
    monkeypatch.setattr(sys, "argv", ["doc-explainer-server"])
    assert cli.main(["--data-dir", str(tmp_path), *arguments]) == 0 and len(seen) == watched
