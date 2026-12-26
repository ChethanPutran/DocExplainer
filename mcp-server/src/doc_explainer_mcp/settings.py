"""Settings, from the environment only. The backend's names are the ones the SDK and the server already use."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import List, Mapping, Optional

MIN_TOKEN_CHARS = 32


class SettingsError(ValueError):
    """The server cannot start like this. The message says what to change and never contains a secret."""


@dataclass(frozen=True)
class Settings:
    token: str = field(repr=False)
    api_key: str = field(default="", repr=False)
    backend_url: str = "http://127.0.0.1:8110"
    user_id: str = ""                    # empty = the backend's own default user, which is what the desktop app uses too
    host: str = "127.0.0.1"
    port: int = 9102
    extra_hosts: List[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if len(self.token) < MIN_TOKEN_CHARS:
            raise SettingsError(f"Set DOC_EXPLAINER_MCP_TOKEN to a random token of at least {MIN_TOKEN_CHARS} characters.")
        if not self.token.isascii() or any(c.isspace() for c in self.token):
            raise SettingsError("DOC_EXPLAINER_MCP_TOKEN may only contain ASCII characters without spaces.")
        if self.token == self.api_key:
            raise SettingsError("DOC_EXPLAINER_MCP_TOKEN must be different from DOC_EXPLAINER_API_KEY.")
        if not 1 <= self.port <= 65535:
            raise SettingsError("DOC_EXPLAINER_MCP_PORT must be between 1 and 65535.")
        if any("*" in h or "/" in h for h in self.extra_hosts):
            raise SettingsError("DOC_EXPLAINER_MCP_ALLOWED_HOSTS takes host names such as host.docker.internal, without wildcards or http://.")

    @property
    def allowed_hosts(self) -> List[str]:
        """Accepted Host headers: this machine's own names, and the configured ones (without a port: any port)."""
        out = [f"{name}:{self.port}" for name in ("127.0.0.1", "localhost", "[::1]")]
        for host in self.extra_hosts:
            has_port = ":" in host.rpartition("]")[2]
            out += [host] if has_port else [host, f"{host}:*"]
        return out

    @classmethod
    def from_env(cls, env: Optional[Mapping[str, str]] = None) -> "Settings":
        env = os.environ if env is None else env

        def get(name: str, default: str = "") -> str:
            return (env.get(name) or "").strip() or default

        port = get("DOC_EXPLAINER_MCP_PORT", str(cls.port))
        if not port.isdecimal():
            raise SettingsError("DOC_EXPLAINER_MCP_PORT must be a number.")
        return cls(token=get("DOC_EXPLAINER_MCP_TOKEN"), api_key=get("DOC_EXPLAINER_API_KEY"),
                   backend_url=get("DOC_EXPLAINER_URL", cls.backend_url), user_id=get("DOC_EXPLAINER_USER_ID"),
                   host=get("DOC_EXPLAINER_MCP_HOST", cls.host), port=int(port),
                   extra_hosts=[h.strip() for h in get("DOC_EXPLAINER_MCP_ALLOWED_HOSTS").split(",") if h.strip()])
