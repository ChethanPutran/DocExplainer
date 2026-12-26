"""Who may call, what is sent on, how the server is configured, and what the package may import."""
import ast
import subprocess
import sys
from pathlib import Path

import httpx2
import pytest
from doc_explainer_mcp.answers import Answers
from doc_explainer_mcp.settings import Settings, SettingsError
from mcp.server.mcpserver.exceptions import ToolError
from support import KEY, TOKEN, URL, FakeBackend, call, connected, running, until

SRC = Path(__file__).resolve().parents[1] / "src" / "doc_explainer_mcp"
PING = {"jsonrpc": "2.0", "id": 1, "method": "ping"}


async def post(app, headers, url=URL):
    async with httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app)) as http:
        return await http.post(url, json=PING, headers=[("Accept", "application/json, text/event-stream"), *headers])


@pytest.mark.parametrize("headers", [
    [], [("Authorization", "Bearer wrong")], [("Authorization", TOKEN)], [("Authorization", f"Basic {TOKEN}")], [("Authorization", f"Bearer {TOKEN}x")],
    [("Authorization", "Bearer é".encode())], [("Authorization", f"Bearer {KEY}")],
    [("Authorization", f"Bearer {TOKEN}"), ("Authorization", "Bearer wrong")]])
async def test_every_request_needs_the_token(headers):
    b = FakeBackend()
    async with running(b.app) as app:
        for url in (URL, "http://127.0.0.1:9102/other"):
            r = await post(app, headers, url)
            assert r.status_code == 401 and r.headers["WWW-Authenticate"] == "Bearer" and TOKEN not in r.text
    assert b.requests == []


async def test_a_client_with_the_wrong_token_gets_nothing():
    async with running(FakeBackend().app) as app:
        with pytest.raises(Exception):
            async with connected(app, token="wrong") as client:
                await client.list_tools()


async def test_only_known_host_names_and_no_web_pages():
    ok = ("Authorization", f"Bearer {TOKEN}")
    async with running(FakeBackend().app, extra_hosts=["host.docker.internal"]) as app:
        assert (await post(app, [ok, ("Host", "evil.example")])).status_code == 421
        assert (await post(app, [ok, ("Host", "127.0.0.1:1")])).status_code == 421
        assert (await post(app, [ok, ("Origin", "http://evil.example")])).status_code == 403
        for host in ("127.0.0.1:9102", "localhost:9102", "host.docker.internal:9102"):
            assert (await post(app, [ok, ("Host", host)])).status_code == 200
        async with connected(app, url="http://host.docker.internal:9102/mcp") as client:
            assert len((await client.list_tools()).tools) == 10
    async with running(FakeBackend().app) as app:
        assert (await post(app, [ok, ("Host", "host.docker.internal:9102")])).status_code == 421


async def test_the_backend_gets_its_own_key_and_the_configured_user_never_the_callers_token():
    b = FakeBackend()
    async with running(b.app, user_id="reader") as app:
        await call(app, "ask_document", doc_id="d1", question="x")
    assert all(h["authorization"] == f"Bearer {KEY}" and h["x-user-id"] == "reader" and TOKEN not in str(h) for h in b.headers)
    b = FakeBackend()
    async with running(b.app) as app:
        await call(app, "list_documents")
    assert "x-user-id" not in b.headers[0]          # the backend's default user, like the desktop app


def test_settings_from_the_environment():
    s = Settings.from_env({"DOC_EXPLAINER_MCP_TOKEN": TOKEN})
    assert (s.backend_url, s.host, s.port, s.user_id) == ("http://127.0.0.1:8110", "127.0.0.1", 9102, "")
    s = Settings.from_env({"DOC_EXPLAINER_MCP_TOKEN": TOKEN, "DOC_EXPLAINER_API_KEY": KEY, "DOC_EXPLAINER_URL": "http://x:1", "DOC_EXPLAINER_USER_ID": "me",
                           "DOC_EXPLAINER_MCP_HOST": "0.0.0.0", "DOC_EXPLAINER_MCP_PORT": "9000", "DOC_EXPLAINER_MCP_ALLOWED_HOSTS": "a, b:9000"})
    assert (s.backend_url, s.user_id, s.host, s.port) == ("http://x:1", "me", "0.0.0.0", 9000)
    assert {"a", "a:*", "b:9000", "localhost:9000"} <= set(s.allowed_hosts) and "b:9000:*" not in s.allowed_hosts
    assert TOKEN not in repr(s) and KEY not in repr(s)


@pytest.mark.parametrize("env", [
    {}, {"DOC_EXPLAINER_MCP_TOKEN": "short-token"}, {"DOC_EXPLAINER_MCP_TOKEN": "a " * 20}, {"DOC_EXPLAINER_MCP_TOKEN": TOKEN, "DOC_EXPLAINER_API_KEY": TOKEN},
    {"DOC_EXPLAINER_MCP_TOKEN": TOKEN, "DOC_EXPLAINER_MCP_PORT": "x"}, {"DOC_EXPLAINER_MCP_TOKEN": TOKEN, "DOC_EXPLAINER_MCP_ALLOWED_HOSTS": "*"}])
def test_settings_that_are_refused(env):
    with pytest.raises(SettingsError) as e:
        Settings.from_env(env)
    assert "short-token" not in str(e.value) and TOKEN not in str(e.value)


def test_the_command_does_not_start_without_a_token_and_does_not_take_one_as_an_option():
    command = [sys.executable, "-m", "doc_explainer_mcp.cli"]
    env = {"PYTHONPATH": ":".join(p for p in sys.path if p)}
    r = subprocess.run(command, capture_output=True, text=True, env=env)
    assert r.returncode == 1 and "DOC_EXPLAINER_MCP_TOKEN" in r.stderr and "Traceback" not in r.stderr
    assert subprocess.run([*command, "--token", TOKEN], capture_output=True, text=True, env=env).returncode == 2


async def test_answers_are_kept_for_a_limited_time_and_number():
    now = [0.0]
    answers = Answers(limit=2, keep_seconds=10, clock=lambda: now[0])

    async def work():
        return "result"
    first = answers.start("t", 1, work)
    assert await answers.wait(first, 1) == "result"
    now[0] = 5
    second = answers.start("t", 2, work)
    await answers.wait(second, 1)
    third = answers.start("t", 3, work)                      # full: the oldest finished one goes
    await answers.wait(third, 1)
    await until(lambda: third.finished_at is not None)
    with pytest.raises(ToolError, match="expired"):
        answers.get(first.id)
    assert answers.get(second.id) is second
    now[0] = 16
    with pytest.raises(ToolError, match="expired"):
        answers.get(second.id)


async def test_running_answers_are_never_thrown_away_for_new_ones():
    import asyncio
    answers, gate = Answers(limit=1), asyncio.Event()
    entry = answers.start("t", 1, gate.wait)
    with pytest.raises(ToolError, match="Too many"):
        answers.start("t", 2, gate.wait)
    gate.set()
    assert await answers.wait(entry, 1) is True
    await answers.close()


def test_the_package_reaches_the_backend_only_through_the_sdk():
    names = set()
    for py in SRC.rglob("*.py"):
        for node in ast.walk(ast.parse(py.read_text(encoding="utf-8"))):
            names |= {a.name.split(".")[0] for a in node.names} if isinstance(node, ast.Import) else set()
            names |= {node.module.split(".")[0]} if isinstance(node, ast.ImportFrom) and node.level == 0 else set()
    assert "doc_explainer_sdk" in names and not names & {"doc_explainer", "doc_explainer_ui"}
