"""The file of keys the reader gives in the app (D29): ``NAME=value`` lines, readable only by the reader (mode 600).

The service says where it is (``LlmInfo.keys_file``) and reads it again when asked (``reload_keys``); the app only writes it, and only
for a service on this computer. Other lines of the file are kept as they are.
"""
from __future__ import annotations

import os
import re
import tempfile
from pathlib import Path
from typing import Optional

NAME = re.compile(r"[A-Z_][A-Z0-9_]*\Z")


class KeyNotSaved(ValueError):
    """The name or the key cannot be written as one line."""


def save_key(path: Path, name: str, value: Optional[str]) -> None:
    """Set ``name`` to ``value`` in the file (None or empty: take it out). Written whole to a new file, then moved over the old one."""
    if not NAME.match(name):
        raise KeyNotSaved(f"{name!r} is not a name of a key.")
    value = (value or "").strip()
    if any(c in value for c in "\r\n\0") or any(c.isspace() for c in value):
        raise KeyNotSaved("A key is one word without spaces: paste it again.")
    path = Path(path)
    lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    mine = re.compile(rf"\s*(export\s+)?{re.escape(name)}\s*=")
    kept = [line for line in lines if not mine.match(line)]
    if value:
        kept.append(f"{name}='{value}'" if "'" not in value else f'{name}="{value}"')
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(dir=path.parent, prefix=".keys-")
    try:
        os.fchmod(handle, 0o600)                           # before a byte of the key is in it
        with os.fdopen(handle, "w", encoding="utf-8") as f:
            f.write("".join(line + "\n" for line in kept))
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise
