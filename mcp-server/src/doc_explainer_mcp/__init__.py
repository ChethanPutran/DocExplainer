"""MCP server for Doc Explainer: a thin adapter between a personal assistant and the backend, through the SDK."""
from importlib.metadata import PackageNotFoundError as _NotInstalled, version as _package_version

try:
    __version__ = _package_version("doc-explainer-mcp")
except _NotInstalled:       # run from a source tree that was never installed
    __version__ = "unknown"
