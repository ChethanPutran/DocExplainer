"""The app's version, read from the installed package so that pyproject.toml is the only place it is written."""
from importlib.metadata import PackageNotFoundError, version


def app_version() -> str:
    try:
        return version("doc-explainer-ui")
    except PackageNotFoundError:        # run from a source tree that was never installed
        return "unknown"
