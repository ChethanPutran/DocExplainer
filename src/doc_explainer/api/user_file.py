"""Writing a choice made through the API into the user's YAML file, keeping everything else in it (comments too, while it has no keys)."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import yaml


def save_section(path: Path, section: str, values: Dict[str, Any]) -> None:
    """``values`` go into ``section``; other keys of the section and other sections stay. A copy of the file before is kept as ``.yaml.bak``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = path.read_text(encoding="utf-8") if path.exists() else ""
    data = yaml.safe_load(text) or {}
    choice = {**(data.get(section) or {}), **values}
    if data:
        path.with_suffix(".yaml.bak").write_text(text, encoding="utf-8")
        path.write_text(yaml.safe_dump({**data, section: choice}, sort_keys=False), encoding="utf-8")
    else:                                           # only comments so far: keep them
        path.write_text(text + "\n" + yaml.safe_dump({section: choice}, sort_keys=False), encoding="utf-8")
