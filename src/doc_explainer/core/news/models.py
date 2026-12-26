from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict


class NewsError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code, self.message = code, message


@dataclass
class Issue:
    """``content`` is empty when the reader deleted the issue: its period is remembered, so that it is not made again."""
    id: str
    start: str                          # days, such as 2026-12-14; both belong to the period
    end: str
    content: Dict[str, Any] = field(default_factory=dict)
    read: bool = False
    created_at: float = 0.0
