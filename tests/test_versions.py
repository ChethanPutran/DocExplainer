"""The version is written once, in each pyproject.toml, and every package says the same (ISS-0081)."""
import tomllib
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGES = {"doc-explainer": ROOT, "doc-explainer-sdk": ROOT / "sdk", "doc-explainer-ui": ROOT / "ui",
            "doc-explainer-mcp": ROOT / "mcp-server"}


def _declared(folder: Path) -> str:
    return tomllib.loads((folder / "pyproject.toml").read_text())["project"]["version"]


def test_the_four_packages_have_one_version():
    assert len({_declared(folder) for folder in PACKAGES.values()}) == 1


def test_the_installed_packages_carry_the_declared_version():
    # An editable install keeps the version it was installed with: reinstall after changing it.
    for name, folder in PACKAGES.items():
        assert version(name) == _declared(folder), f"reinstall {name}: pip install -e {folder.relative_to(ROOT) or '.'}"


def test_sdk_and_mcp_report_the_package_version():
    import doc_explainer_mcp
    import doc_explainer_sdk
    assert doc_explainer_sdk.__version__ == _declared(PACKAGES["doc-explainer-sdk"])
    assert doc_explainer_mcp.__version__ == _declared(PACKAGES["doc-explainer-mcp"])


def test_the_service_reports_the_package_version():
    from doc_explainer.api.service import _version
    assert _version() == _declared(ROOT)
