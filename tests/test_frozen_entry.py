"""The frozen app's entry point (D26 X5): one executable, the app or with --serve the service."""
import importlib.util
import sys
from pathlib import Path

ENTRY = Path(__file__).resolve().parents[1] / "scripts" / "frozen_entry.py"


def load():
    spec = importlib.util.spec_from_file_location("frozen_entry", ENTRY)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_serve_starts_the_service_with_the_rest_of_the_arguments_and_otherwise_the_app(monkeypatch):
    import doc_explainer.api.cli as cli
    import doc_explainer_ui.main as app
    seen = []
    monkeypatch.setattr(cli, "main", lambda argv: seen.append(("service", argv)) or 0)
    monkeypatch.setattr(app, "main", lambda: seen.append(("app", sys.argv[1:])) or 0)
    monkeypatch.setattr(sys, "argv", ["doc-explainer"])
    entry = load()
    assert entry.main(["--serve", "--host", "127.0.0.1", "--port", "8123", "--stop-with-parent"]) == 0
    assert entry.main(["--with-server"]) == 0
    assert seen == [("service", ["--host", "127.0.0.1", "--port", "8123", "--stop-with-parent"]), ("app", ["--with-server"])]


def test_the_app_and_the_entry_point_use_the_same_word():
    from doc_explainer_ui.gui.utils import local_server
    assert load().SERVE == local_server.SERVE == "--serve"
