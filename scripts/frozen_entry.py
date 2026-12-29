"""The one entry point of the frozen app (D26): the desktop app, or with ``--serve`` the service it starts for itself.

It lies outside both packages because the app never imports the service: only this bundle holds both.
Used by the build (PyInstaller); an installed copy keeps its two commands, ``doc-explainer`` and ``doc-explainer-server``.
"""
from __future__ import annotations

import sys
from typing import List, Optional

SERVE = "--serve"           # the same word as doc_explainer_ui.gui.utils.local_server.SERVE


def main(argv: Optional[List[str]] = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if args[:1] == [SERVE]:
        from doc_explainer.api.cli import main as serve
        return serve(args[1:]) or 0
    from doc_explainer_ui.main import main as app
    sys.argv = [sys.argv[0], *args]
    return app() or 0


if __name__ == "__main__":
    sys.exit(main())
