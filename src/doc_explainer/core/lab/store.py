"""The lab's records in one SQLite file: a spec per paper, the models built for it, its experiments. Everything belongs to one
user. The graphs themselves live in Modelwright; only links to them are kept here."""
from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional

from .models import LabExperiment, LabModel

_SCHEMA = """
CREATE TABLE IF NOT EXISTS specs (user_id TEXT NOT NULL, doc_id TEXT NOT NULL, spec TEXT NOT NULL, updated_at REAL NOT NULL,
    PRIMARY KEY (user_id, doc_id));
CREATE TABLE IF NOT EXISTS models (user_id TEXT NOT NULL, id TEXT NOT NULL, doc_id TEXT NOT NULL, graph_id TEXT NOT NULL, name TEXT NOT NULL,
    role TEXT NOT NULL, idea TEXT NOT NULL, based_on TEXT NOT NULL, valid INTEGER NOT NULL, problems TEXT NOT NULL, changes TEXT NOT NULL,
    created_at REAL NOT NULL, project TEXT NOT NULL DEFAULT '', PRIMARY KEY (user_id, id));
CREATE INDEX IF NOT EXISTS models_doc ON models (user_id, doc_id);
CREATE TABLE IF NOT EXISTS experiments (user_id TEXT NOT NULL, id TEXT NOT NULL, doc_id TEXT NOT NULL, remote_id TEXT NOT NULL,
    name TEXT NOT NULL, model_ids TEXT NOT NULL, created_at REAL NOT NULL, project TEXT NOT NULL DEFAULT '', PRIMARY KEY (user_id, id));
CREATE INDEX IF NOT EXISTS experiments_doc ON experiments (user_id, doc_id);
CREATE TABLE IF NOT EXISTS paper_projects (user_id TEXT NOT NULL, doc_id TEXT NOT NULL, project TEXT NOT NULL, chosen_at REAL NOT NULL,
    PRIMARY KEY (user_id, doc_id));
"""
_ADDED = {"models": "project", "experiments": "project"}     # columns a lab.db from before D09 §5a lacks
_MODEL = "id, doc_id, graph_id, name, role, idea, based_on, valid, problems, changes, created_at, project"
_EXPERIMENT = "id, doc_id, remote_id, name, model_ids, created_at, project"


def _model(row) -> LabModel:
    return LabModel(row[0], row[1], row[2], row[3], row[4], row[5], row[6], bool(row[7]), json.loads(row[8]), json.loads(row[9]), row[10],
                    row[11])


def _experiment(row) -> LabExperiment:
    return LabExperiment(row[0], row[1], row[2], row[3], json.loads(row[4]), row[5], row[6])


class SqliteLabStore:
    def __init__(self, path: Path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(str(path), check_same_thread=False)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.executescript(_SCHEMA)
        for table, column in _ADDED.items():
            if column not in {r[1] for r in self._db.execute(f"PRAGMA table_info({table})")}:
                self._db.execute(f"ALTER TABLE {table} ADD COLUMN {column} TEXT NOT NULL DEFAULT ''")
        self._db.commit()
        self._lock = threading.RLock()

    def close(self) -> None:
        with self._lock:
            self._db.close()

    # ------------------------------------------------------------------ specs
    def spec(self, user_id: str, doc_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            row = self._db.execute("SELECT spec FROM specs WHERE user_id=? AND doc_id=?", (user_id, doc_id)).fetchone()
        return json.loads(row[0]) if row else None

    def save_spec(self, user_id: str, doc_id: str, spec: Dict[str, Any], at: float) -> None:
        with self._lock, self._db:
            self._db.execute("INSERT OR REPLACE INTO specs VALUES (?,?,?,?)", (user_id, doc_id, json.dumps(spec, ensure_ascii=False), at))

    # ------------------------------------------------------------------ models
    def add_model(self, user_id: str, m: LabModel) -> None:
        with self._lock, self._db:
            self._db.execute(f"INSERT INTO models (user_id, {_MODEL}) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                             (user_id, m.id, m.doc_id, m.graph_id, m.name, m.role, m.idea, m.based_on, int(m.valid),
                              json.dumps(m.problems, ensure_ascii=False), json.dumps(m.changes, ensure_ascii=False), m.created_at, m.project))

    def models(self, user_id: str, doc_id: str) -> List[LabModel]:
        with self._lock:
            rows = self._db.execute(f"SELECT {_MODEL} FROM models WHERE user_id=? AND doc_id=? ORDER BY created_at, rowid",
                                    (user_id, doc_id)).fetchall()
        return [_model(r) for r in rows]

    def model(self, user_id: str, model_id: str) -> Optional[LabModel]:
        with self._lock:
            row = self._db.execute(f"SELECT {_MODEL} FROM models WHERE user_id=? AND id=?", (user_id, model_id)).fetchone()
        return _model(row) if row else None

    def remove_model(self, user_id: str, model_id: str) -> None:
        with self._lock, self._db:
            self._db.execute("DELETE FROM models WHERE user_id=? AND id=?", (user_id, model_id))

    # ------------------------------------------------------------------ experiments
    def add_experiment(self, user_id: str, e: LabExperiment) -> None:
        with self._lock, self._db:
            self._db.execute(f"INSERT INTO experiments (user_id, {_EXPERIMENT}) VALUES (?,?,?,?,?,?,?,?)",
                             (user_id, e.id, e.doc_id, e.remote_id, e.name, json.dumps(e.model_ids), e.created_at, e.project))

    def experiments(self, user_id: str, doc_id: str) -> List[LabExperiment]:
        with self._lock:
            rows = self._db.execute(f"SELECT {_EXPERIMENT} FROM experiments WHERE user_id=? AND doc_id=? ORDER BY created_at, rowid",
                                    (user_id, doc_id)).fetchall()
        return [_experiment(r) for r in rows]

    def experiment(self, user_id: str, experiment_id: str) -> Optional[LabExperiment]:
        with self._lock:
            row = self._db.execute(f"SELECT {_EXPERIMENT} FROM experiments WHERE user_id=? AND id=?", (user_id, experiment_id)).fetchone()
        return _experiment(row) if row else None

    # ------------------------------------------------------------------ projects (D09 §5a)
    def paper_project(self, user_id: str, doc_id: str) -> Optional[str]:
        with self._lock:
            row = self._db.execute("SELECT project FROM paper_projects WHERE user_id=? AND doc_id=?", (user_id, doc_id)).fetchone()
        return row[0] if row else None

    def last_project(self, user_id: str) -> Optional[str]:
        """The project the reader chose last, for any paper."""
        with self._lock:
            row = self._db.execute("SELECT project FROM paper_projects WHERE user_id=? ORDER BY chosen_at DESC, rowid DESC LIMIT 1",
                                   (user_id,)).fetchone()
        return row[0] if row else None

    def set_paper_project(self, user_id: str, doc_id: str, project: str, at: float) -> None:
        with self._lock, self._db:
            self._db.execute("INSERT OR REPLACE INTO paper_projects VALUES (?,?,?,?)", (user_id, doc_id, project, at))

    # ------------------------------------------------------------------ documents
    def forget_document(self, doc_id: str) -> None:
        """Everything about a document, for every user (the document is gone)."""
        with self._lock, self._db:
            for table in ("specs", "models", "experiments", "paper_projects"):
                self._db.execute(f"DELETE FROM {table} WHERE doc_id=?", (doc_id,))
