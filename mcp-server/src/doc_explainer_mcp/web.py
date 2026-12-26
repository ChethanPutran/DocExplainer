"""The HTTP side: who may call, under which name, and the MCP endpoint itself."""
from __future__ import annotations

import hmac
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator, Optional

import httpx
from mcp.server.transport_security import TransportSecuritySettings
from starlette.applications import Starlette
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from .library import WAIT_SECONDS, Library
from .settings import Settings
from .tools import build_server

MAX_REQUEST_BYTES = 100_000     # a question is at most 4,000 characters


class BearerGate:
    """Nothing behind it is reached without the token, not even an unknown path."""

    def __init__(self, app: ASGIApp, token: str):
        self._app, self._expected = app, f"Bearer {token}".encode()

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "lifespan":
            return await self._app(scope, receive, send)
        if scope["type"] != "http":
            return await send({"type": "websocket.close", "code": 1008})
        given = [value for name, value in scope["headers"] if name == b"authorization"]
        if len(given) != 1 or not hmac.compare_digest(_normal(given[0]), self._expected):
            refusal = JSONResponse({"error": "A valid bearer token is required."}, status_code=401, headers={"WWW-Authenticate": "Bearer"})
            return await refusal(scope, receive, send)
        await self._app(scope, receive, send)


def _normal(header: bytes) -> bytes:
    """The scheme's name may be written in any case."""
    return b"Bearer " + header[7:] if header[:7].lower() == b"bearer " else header


def build_app(settings: Settings, http_client: Optional[httpx.AsyncClient] = None, wait_seconds: float = WAIT_SECONDS) -> Starlette:
    """``http_client`` and ``wait_seconds`` are for tests."""
    library = Library(settings, http_client, wait_seconds)
    app = build_server(library).streamable_http_app(
        stateless_http=True, json_response=True, host=settings.host, max_request_body_size=MAX_REQUEST_BYTES,
        transport_security=TransportSecuritySettings(allowed_hosts=settings.allowed_hosts))
    inner = app.router.lifespan_context

    @asynccontextmanager
    async def lifespan(a: Any) -> AsyncIterator[None]:
        async with inner(a):
            try:
                yield
            finally:
                await library.close()

    app.router.lifespan_context = lifespan
    app.add_middleware(BearerGate, token=settings.token)
    return app
