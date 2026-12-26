"""``doc-explainer-mcp``: start the server. It takes no secrets as options: command lines are visible to other programs."""
from __future__ import annotations

import argparse
import sys

from . import __version__
from .settings import Settings, SettingsError


def main() -> None:
    parser = argparse.ArgumentParser(prog="doc-explainer-mcp", description="MCP server for Doc Explainer. Configured with environment "
                                                                            "variables; see mcp-server/README.md.")
    parser.add_argument("--version", action="version", version=__version__)
    parser.parse_args()
    try:
        settings = Settings.from_env()
    except SettingsError as e:
        sys.exit(f"doc-explainer-mcp: {e}")

    import uvicorn

    from .web import build_app
    app = build_app(settings)
    print(f"Doc Explainer MCP server: http://{settings.host}:{settings.port}/mcp (backend: {settings.backend_url})", file=sys.stderr)
    uvicorn.run(app, host=settings.host, port=settings.port, log_level="warning", access_log=False, timeout_graceful_shutdown=5)


if __name__ == "__main__":
    main()
