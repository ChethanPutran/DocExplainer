"""SQLite store for learner state. Everything is keyed by (user, document): users never see each other's data."""
from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path
from typing import Dict, Iterable, List, NamedTuple, Optional, Sequence, Set, Tuple

from ..common.learner import Belief, LearnerProfile

_SCHEMA = """
CREATE TABLE IF NOT EXISTS profiles (user_id TEXT, doc_id TEXT, prior REAL, level TEXT, onboarding TEXT, created_at REAL,
    PRIMARY KEY (user_id, doc_id));
CREATE TABLE IF NOT EXISTS beliefs (user_id TEXT, doc_id TEXT, concept_id TEXT, p_known REAL, evidence INTEGER, updated_at REAL,
    PRIMARY KEY (user_id, doc_id, concept_id));
CREATE TABLE IF NOT EXISTS events (id INTEGER PRIMARY KEY AUTOINCREMENT, user_id TEXT, doc_id TEXT, at REAL, kind TEXT,
    concept_id TEXT, payload TEXT, p_before REAL, p_after REAL);
CREATE INDEX IF NOT EXISTS events_user ON events (user_id, doc_id, id);
CREATE TABLE IF NOT EXISTS positions (user_id TEXT, doc_id TEXT, ordinal INTEGER, updated_at REAL, PRIMARY KEY (user_id, doc_id));
CREATE TABLE IF NOT EXISTS not_same (user_id TEXT, doc_a TEXT, name_a TEXT, doc_b TEXT, name_b TEXT,
    PRIMARY KEY (user_id, doc_a, name_a, doc_b, name_b));
"""


class Shown(NamedTuple):
    at: float
    kind: str
    concept_id: str
    correct: Optional[bool]


class SqliteLearnerStore:
    def __init__(self, path: Path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(str(path), check_same_thread=False)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.executescript(_SCHEMA)
        self._lock = threading.RLock()

    # ------------------------------------------------------------------ profile
    def get_profile(self, user_id: str, doc_id: str) -> Optional[LearnerProfile]:
        with self._lock:
            r = self._db.execute("SELECT prior, level, onboarding, created_at FROM profiles WHERE user_id=? AND doc_id=?",
                                 (user_id, doc_id)).fetchone()
            return LearnerProfile(user_id, doc_id, r[0], r[1], json.loads(r[2]), r[3]) if r else None

    def save_profile(self, p: LearnerProfile) -> None:
        with self._lock, self._db:
            self._db.execute("INSERT OR REPLACE INTO profiles VALUES (?,?,?,?,?,?)",
                             (p.user_id, p.doc_id, p.prior, p.level, json.dumps(p.onboarding), p.created_at))

    # ------------------------------------------------------------------ beliefs
    def get_beliefs(self, user_id: str, doc_id: str, concept_ids: Optional[Iterable[str]] = None) -> Dict[str, Belief]:
        with self._lock:
            rows = self._db.execute("SELECT concept_id, p_known, evidence, updated_at FROM beliefs WHERE user_id=? AND doc_id=?",
                                    (user_id, doc_id)).fetchall()
        wanted = set(concept_ids) if concept_ids is not None else None
        return {r[0]: Belief(r[1], r[2], r[3]) for r in rows if wanted is None or r[0] in wanted}

    def set_beliefs(self, user_id: str, doc_id: str, beliefs: Dict[str, Belief]) -> None:
        with self._lock, self._db:
            self._db.executemany("INSERT OR REPLACE INTO beliefs VALUES (?,?,?,?,?,?)",
                                 [(user_id, doc_id, cid, b.p_known, b.evidence, b.updated_at) for cid, b in beliefs.items()])

    def documents(self, user_id: str) -> List[str]:
        """Those in which this learner showed something."""
        with self._lock:
            return [r[0] for r in self._db.execute("SELECT DISTINCT doc_id FROM beliefs WHERE user_id=? AND evidence>0 ORDER BY doc_id", (user_id,))]

    # ------------------------------------------------------------------ concepts of two documents that the learner says are different
    def not_same(self, user_id: str) -> Set[Tuple[str, str, str, str]]:
        with self._lock:
            return set(self._db.execute("SELECT doc_a, name_a, doc_b, name_b FROM not_same WHERE user_id=?", (user_id,)))

    def add_not_same(self, user_id: str, pair: Tuple[str, str, str, str]) -> None:
        with self._lock, self._db:
            self._db.execute("INSERT OR IGNORE INTO not_same VALUES (?,?,?,?,?)", (user_id, *pair))

    # ------------------------------------------------------------------ events (the audit trail)
    def add_events(self, user_id: str, doc_id: str, rows: Sequence[tuple]) -> None:
        """rows: (at, kind, concept_id, payload_json, p_before, p_after)"""
        with self._lock, self._db:
            self._db.executemany("INSERT INTO events (user_id, doc_id, at, kind, concept_id, payload, p_before, p_after) "
                                 "VALUES (?,?,?,?,?,?,?,?)", [(user_id, doc_id, *r) for r in rows])

    def events(self, user_id: str, doc_id: str, limit: int = 200) -> List[dict]:
        with self._lock:
            rows = self._db.execute("SELECT at, kind, concept_id, payload, p_before, p_after FROM events "
                                    "WHERE user_id=? AND doc_id=? ORDER BY id DESC LIMIT ?", (user_id, doc_id, limit)).fetchall()
        return [{"at": r[0], "kind": r[1], "concept_id": r[2], "payload": json.loads(r[3]), "before": r[4], "after": r[5]}
                for r in reversed(rows)]

    def shown(self, user_id: str, doc_id: str) -> List[Shown]:
        """What the learner showed about a concept itself, oldest first: not what only spread to it in the graph, and not mere reading."""
        with self._lock:
            rows = self._db.execute("SELECT at, kind, concept_id, payload FROM events WHERE user_id=? AND doc_id=? AND kind<>'read_section' "
                                    "AND concept_id IS NOT NULL ORDER BY id", (user_id, doc_id)).fetchall()
        read = [(at, kind, cid, json.loads(payload)) for at, kind, cid, payload in rows]
        return [Shown(at, kind, cid, p.get("correct")) for at, kind, cid, p in read if cid in (p.get("concepts") or ())]

    def reviewed(self, user_id: str) -> List[float]:
        """When this learner answered questions of the daily review."""
        with self._lock:
            rows = self._db.execute("SELECT at, concept_id, payload FROM events WHERE user_id=? AND kind='quiz_answer' "
                                    "AND payload LIKE '%\"review\"%'", (user_id,)).fetchall()
        read = [(at, cid, json.loads(payload)) for at, cid, payload in rows]
        return [at for at, cid, p in read if p.get("review") and cid in p["concepts"]]

    # ------------------------------------------------------------------ reading position
    def get_position(self, user_id: str, doc_id: str) -> Optional[int]:
        with self._lock:
            r = self._db.execute("SELECT ordinal FROM positions WHERE user_id=? AND doc_id=?", (user_id, doc_id)).fetchone()
            return r[0] if r else None

    def set_position(self, user_id: str, doc_id: str, ordinal: int, at: float) -> None:
        with self._lock, self._db:
            self._db.execute("INSERT OR REPLACE INTO positions VALUES (?,?,?,?)", (user_id, doc_id, ordinal, at))

    # ------------------------------------------------------------------ concepts that got another id
    def concept_ids(self, doc_id: str) -> Set[str]:
        """All that something is kept about, for any learner."""
        with self._lock:
            return {r[0] for r in self._db.execute("SELECT concept_id FROM beliefs WHERE doc_id=? UNION "
                                                   "SELECT concept_id FROM events WHERE doc_id=? AND concept_id IS NOT NULL", (doc_id, doc_id))}

    def rename_concepts(self, doc_id: str, ids: Dict[str, str]) -> None:
        """Move everything kept about these concepts to their new ids. Two that become one keep the belief with more evidence."""
        with self._lock, self._db:
            for user_id, old, p, evidence, at in self._db.execute(
                    "SELECT user_id, concept_id, p_known, evidence, updated_at FROM beliefs WHERE doc_id=?", (doc_id,)).fetchall():
                if old not in ids:
                    continue
                self._db.execute("DELETE FROM beliefs WHERE user_id=? AND doc_id=? AND concept_id=?", (user_id, doc_id, old))
                self._db.execute("INSERT INTO beliefs VALUES (?,?,?,?,?,?) ON CONFLICT (user_id, doc_id, concept_id) DO UPDATE SET "
                                 "p_known=excluded.p_known, evidence=excluded.evidence, updated_at=excluded.updated_at "
                                 "WHERE excluded.evidence > beliefs.evidence", (user_id, doc_id, ids[old], p, evidence, at))
            for row, concept_id, payload in self._db.execute("SELECT id, concept_id, payload FROM events WHERE doc_id=?", (doc_id,)).fetchall():
                data = json.loads(payload)
                named = data.get("concepts") if isinstance(data, dict) else None
                if concept_id in ids or any(c in ids for c in named or ()):
                    if named:
                        data["concepts"] = [ids.get(c, c) for c in named]
                    self._db.execute("UPDATE events SET concept_id=?, payload=? WHERE id=?", (ids.get(concept_id, concept_id), json.dumps(data), row))

    def drop_concepts(self, doc_id: str, ids: Iterable[str]) -> None:
        with self._lock, self._db:
            for table in ("beliefs", "events"):
                self._db.executemany(f"DELETE FROM {table} WHERE doc_id=? AND concept_id=?", [(doc_id, i) for i in ids])

    # ------------------------------------------------------------------ privacy
    def delete_document(self, doc_id: str) -> None:
        """Everything any learner showed to know in it."""
        with self._lock, self._db:
            for table in ("profiles", "beliefs", "events", "positions"):
                self._db.execute(f"DELETE FROM {table} WHERE doc_id=?", (doc_id,))
            self._db.execute("DELETE FROM not_same WHERE doc_a=? OR doc_b=?", (doc_id, doc_id))

    def delete(self, user_id: str, doc_id: Optional[str] = None) -> None:
        """Forget a learner (for one document, or entirely)."""
        with self._lock, self._db:
            for table in ("profiles", "beliefs", "events", "positions"):
                if doc_id is None:
                    self._db.execute(f"DELETE FROM {table} WHERE user_id=?", (user_id,))
                else:
                    self._db.execute(f"DELETE FROM {table} WHERE user_id=? AND doc_id=?", (user_id, doc_id))
            self._db.execute("DELETE FROM not_same WHERE user_id=?" + ("" if doc_id is None else " AND (doc_a=? OR doc_b=?)"),
                             (user_id,) if doc_id is None else (user_id, doc_id, doc_id))
