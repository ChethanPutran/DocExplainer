"""The keys the reader gave in the app (D29): ``~/.doc_explainer/.env``, written by the app, read here.

Order: the real environment wins over this file, this file wins over other ``.env`` files. So it is read before ``layered.py`` loads
those, and again when the app asks (``reload``): a key saved in the app is used at once.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional, Set

from dotenv import dotenv_values, find_dotenv, load_dotenv

# DOC_EXPLAINER_KEYS_FILE: another file (the tests use one of their own, never the reader's)
KEYS_FILE = Path(os.getenv("DOC_EXPLAINER_KEYS_FILE") or Path.home() / ".doc_explainer" / ".env").expanduser()
REAL = frozenset(os.environ)            # taken before any .env is read: what the environment itself holds
_from_file: Set[str] = set()            # names this module set, so a key removed in the app goes away too


def path() -> Path:
    return KEYS_FILE


def load(file: Optional[Path] = None) -> None:
    """Put the file's keys into the environment, except those the real environment has."""
    file = file or KEYS_FILE
    try:
        found = {k: v for k, v in dotenv_values(file).items() if v} if file.exists() else {}
    except OSError:
        found = {}
    removed = [name for name in _from_file if name not in found]
    for name in removed:
        _from_file.discard(name)
        os.environ.pop(name, None)
    for name, value in found.items():
        if name not in REAL:
            os.environ[name] = value
            _from_file.add(name)
    if removed:                         # what another .env file has for it counts again, as at start (layered.py)
        load_dotenv()
        load_dotenv(find_dotenv(usecwd=True))


def source(name: str) -> str:
    """Where the value of ``name`` comes from: environment | app | dotenv | "" (not set)."""
    if not name or not os.getenv(name):
        return ""
    if name in REAL:
        return "environment"
    return "app" if name in _from_file else "dotenv"
