"""Cards and comparisons in one SQLite file. Everything belongs to one user. A comparison holds no facts, only what to show."""
from __future__ import annotations

import json
import sqlite3
import threading
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional

from .models import Cell, Comparison, Entry, Row

_SCHEMA = """
CREATE TABLE IF NOT EXISTS cells (user_id TEXT NOT NULL, doc_id TEXT NOT NULL, name TEXT NOT NULL, state TEXT NOT NULL, entries TEXT NOT NULL,
    version INTEGER NOT NULL, model TEXT NOT NULL, at REAL NOT NULL, PRIMARY KEY (user_id, doc_id, name));
CREATE TABLE IF NOT EXISTS comparisons (user_id TEXT NOT NULL, id TEXT NOT NULL, name TEXT NOT NULL, collection_id TEXT NOT NULL, papers TEXT NOT NULL,
    columns TEXT NOT NULL, created_at REAL NOT NULL, updated_at REAL NOT NULL, PRIMARY KEY (user_id, id));
"""


class SqliteSynthesisStore:
    def __init__(self, path: Path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(str(path), check_same_thread=False)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.executescript(_SCHEMA)
        self._lock = threading.RLock()

    # ------------------------------------------------------------------ cards
    def card(self, user_id: str, doc_id: str) -> Dict[str, Cell]:
        with self._lock:
            rows = self._db.execute("SELECT name, state, entries, version, model, at FROM cells WHERE user_id=? AND doc_id=? ORDER BY rowid",
                                    (user_id, doc_id)).fetchall()
        return {r[0]: Cell(r[1], [Entry(**e) for e in json.loads(r[2])], r[3], r[4], r[5]) for r in rows}

    def put(self, user_id: str, doc_id: str, cells: Dict[str, Cell], unless: str = "") -> None:
        """``unless``: a cell that is in this state by now stays (the reader wrote it while the model was reading)."""
        with self._lock, self._db:
            for name, c in cells.items():
                self._db.execute("INSERT INTO cells VALUES (?,?,?,?,?,?,?,?) ON CONFLICT (user_id, doc_id, name) DO UPDATE SET state=excluded.state, "
                                 "entries=excluded.entries, version=excluded.version, model=excluded.model, at=excluded.at WHERE cells.state<>?",
                                 (user_id, doc_id, name, c.state, json.dumps([asdict(e) for e in c.entries], ensure_ascii=False), c.version, c.model, c.at, unless))

    def remove(self, user_id: str, doc_id: str, name: str) -> None:
        with self._lock, self._db:
            self._db.execute("DELETE FROM cells WHERE user_id=? AND doc_id=? AND name=?", (user_id, doc_id, name))

    def delete_document(self, doc_id: str) -> None:
        with self._lock, self._db:
            self._db.execute("DELETE FROM cells WHERE doc_id=?", (doc_id,))

    # ------------------------------------------------------------------ comparisons
    @staticmethod
    def _load(r) -> Comparison:
        return Comparison(r[0], r[1], r[2], [Row(**p) for p in json.loads(r[3])], json.loads(r[4]), r[5], r[6])

    def comparisons(self, user_id: str) -> List[Comparison]:
        with self._lock:
            rows = self._db.execute("SELECT id, name, collection_id, papers, columns, created_at, updated_at FROM comparisons WHERE user_id=? "
                                    "ORDER BY updated_at DESC, rowid DESC", (user_id,)).fetchall()
        return [self._load(r) for r in rows]

    def comparison(self, user_id: str, comparison_id: str) -> Optional[Comparison]:
        return next((c for c in self.comparisons(user_id) if c.id == comparison_id), None)

    def save(self, user_id: str, c: Comparison) -> None:
        with self._lock, self._db:
            self._db.execute("INSERT OR REPLACE INTO comparisons VALUES (?,?,?,?,?,?,?,?)",
                             (user_id, c.id, c.name, c.collection_id, json.dumps([asdict(r) for r in c.rows], ensure_ascii=False),
                              json.dumps(c.columns, ensure_ascii=False), c.created_at, c.updated_at))

    def delete(self, user_id: str, comparison_id: str) -> None:
        with self._lock, self._db:
            self._db.execute("DELETE FROM comparisons WHERE user_id=? AND id=?", (user_id, comparison_id))

    def forget_collection(self, user_id: str, collection_id: str) -> None:
        with self._lock, self._db:
            self._db.execute("UPDATE comparisons SET collection_id='' WHERE user_id=? AND collection_id=?", (user_id, collection_id))
