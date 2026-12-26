from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path
from typing import List

from .models import Issue

_SCHEMA = """
CREATE TABLE IF NOT EXISTS issues (user_id TEXT NOT NULL, id TEXT NOT NULL, start TEXT NOT NULL, end TEXT NOT NULL, content TEXT NOT NULL,
    read INTEGER NOT NULL, created_at REAL NOT NULL, PRIMARY KEY (user_id, id));
"""


class SqliteNewsStore:
    def __init__(self, path: Path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._db = sqlite3.connect(str(path), check_same_thread=False)
        self._db.executescript(_SCHEMA)

    def issues(self, user_id: str) -> List[Issue]:
        """Newest period first, deleted ones included."""
        with self._lock:
            rows = self._db.execute("SELECT id, start, end, content, read, created_at FROM issues WHERE user_id=? ORDER BY end DESC, start DESC", (user_id,)).fetchall()
        return [Issue(r[0], r[1], r[2], json.loads(r[3]), bool(r[4]), r[5]) for r in rows]

    def put(self, user_id: str, issue: Issue) -> None:
        with self._lock, self._db:
            self._db.execute("INSERT OR REPLACE INTO issues VALUES (?,?,?,?,?,?,?)", (user_id, issue.id, issue.start, issue.end,
                                                                                     json.dumps(issue.content, ensure_ascii=False), int(issue.read), issue.created_at))

    def close(self) -> None:
        with self._lock:
            self._db.close()
