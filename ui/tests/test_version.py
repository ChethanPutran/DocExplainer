"""The app shows the version of its package, not a number written in the code (ISS-0081)."""
import tomllib
from pathlib import Path

from doc_explainer_ui.version import app_version


def test_the_app_version_is_the_package_version():
    declared = tomllib.loads((Path(__file__).resolve().parents[1] / "pyproject.toml").read_text())["project"]["version"]
    assert app_version() == declared


def test_no_version_is_written_in_the_ui_code():
    source = Path(__file__).resolve().parents[1] / "src" / "doc_explainer_ui"
    hits = [str(p) for p in source.rglob("*.py") if '"1.0.0"' in p.read_text() or "Doc Explainer 1." in p.read_text()]
    assert hits == []
