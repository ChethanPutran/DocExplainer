"""Papers, dependencies, collections and reading time, in one SQLite file. Everything belongs to one user.

``transaction()`` groups several writes so that a paper, its dependencies and its collections never disagree.
"""
from __future__ import annotations

import json
import sqlite3
import threading
from contextlib import contextmanager
from dataclasses import asdict, fields
from enum import Enum
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Type, TypeVar, get_type_hints

from .bibtex import Entry
from .models import Area, Collection, Dependency, Paper, ReadingSession, Relation

_SCHEMA = """
CREATE TABLE IF NOT EXISTS papers (user_id TEXT NOT NULL, id TEXT NOT NULL, title TEXT NOT NULL, authors TEXT NOT NULL, year INTEGER NOT NULL,
    arxiv_id TEXT NOT NULL, doi TEXT NOT NULL, url TEXT NOT NULL, doc_id TEXT NOT NULL, pages INTEGER NOT NULL, words INTEGER NOT NULL,
    difficulty REAL NOT NULL, status TEXT NOT NULL, depth TEXT NOT NULL, priority TEXT NOT NULL, deadline TEXT NOT NULL,
    queue_position INTEGER NOT NULL, completed_at REAL NOT NULL, created_at REAL NOT NULL, PRIMARY KEY (user_id, id));
CREATE UNIQUE INDEX IF NOT EXISTS papers_arxiv ON papers (user_id, arxiv_id) WHERE arxiv_id != '';
CREATE UNIQUE INDEX IF NOT EXISTS papers_doi ON papers (user_id, doi) WHERE doi != '';
CREATE UNIQUE INDEX IF NOT EXISTS papers_doc ON papers (user_id, doc_id) WHERE doc_id != '';
CREATE TABLE IF NOT EXISTS dependencies (user_id TEXT NOT NULL, paper_id TEXT NOT NULL, prerequisite_id TEXT NOT NULL, strength TEXT NOT NULL,
    reason TEXT NOT NULL, teaches TEXT NOT NULL, evidence TEXT NOT NULL, confidence REAL NOT NULL, source TEXT NOT NULL, state TEXT NOT NULL,
    waived INTEGER NOT NULL, PRIMARY KEY (user_id, paper_id, prerequisite_id));
CREATE TABLE IF NOT EXISTS collections (user_id TEXT NOT NULL, id TEXT NOT NULL, name TEXT NOT NULL, description TEXT NOT NULL,
    objective TEXT NOT NULL, target_date TEXT NOT NULL, created_at REAL NOT NULL, PRIMARY KEY (user_id, id));
CREATE TABLE IF NOT EXISTS collection_papers (user_id TEXT NOT NULL, collection_id TEXT NOT NULL, paper_id TEXT NOT NULL,
    position INTEGER NOT NULL, PRIMARY KEY (user_id, collection_id, paper_id));
CREATE TABLE IF NOT EXISTS bibliography (user_id TEXT NOT NULL, paper_id TEXT NOT NULL, key TEXT NOT NULL, type TEXT NOT NULL,
    fields TEXT NOT NULL, PRIMARY KEY (user_id, paper_id), UNIQUE (user_id, key));
CREATE TABLE IF NOT EXISTS reading_sessions (id INTEGER PRIMARY KEY AUTOINCREMENT, user_id TEXT NOT NULL, paper_id TEXT NOT NULL,
    started_at REAL NOT NULL, seconds REAL NOT NULL, depth TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS reading_sessions_user ON reading_sessions (user_id, paper_id);
CREATE TABLE IF NOT EXISTS areas (user_id TEXT NOT NULL, position INTEGER NOT NULL, id TEXT NOT NULL, name TEXT NOT NULL, question TEXT NOT NULL,
    search TEXT NOT NULL, PRIMARY KEY (user_id, id));
CREATE TABLE IF NOT EXISTS placements (user_id TEXT NOT NULL, paper_id TEXT NOT NULL, part TEXT NOT NULL, content TEXT NOT NULL,
    PRIMARY KEY (user_id, paper_id, part));
CREATE TABLE IF NOT EXISTS relations (user_id TEXT NOT NULL, paper_id TEXT NOT NULL, earlier_id TEXT NOT NULL, relation TEXT NOT NULL,
    change TEXT NOT NULL, quote TEXT NOT NULL, page INTEGER NOT NULL, source TEXT NOT NULL, PRIMARY KEY (user_id, paper_id, earlier_id));
"""
T = TypeVar("T")


def _columns(cls: Type) -> List[str]:
    return [f.name for f in fields(cls)]


def _load(cls: Type[T], row: Sequence[Any]) -> T:
    hints = get_type_hints(cls)
    return cls(**{name: hints[name](value) for name, value in zip(_columns(cls), row)})


def _dump(item: Any) -> Dict[str, Any]:
    return {k: v.value if isinstance(v, Enum) else v for k, v in asdict(item).items()}


class SqliteResearchStore:
    def __init__(self, path: Path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(str(path), check_same_thread=False)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.executescript(_SCHEMA)
        self._lock = threading.RLock()
        self._depth = 0

    @contextmanager
    def transaction(self) -> Iterator[None]:
        """All or nothing. Can be nested: only the outermost one commits or rolls back."""
        with self._lock:
            self._depth += 1
            try:
                yield
            except BaseException:
                if self._depth == 1:
                    self._db.rollback()
                raise
            else:
                if self._depth == 1:
                    self._db.commit()
            finally:
                self._depth -= 1

    def _write(self, sql: str, args: Sequence[Any]) -> int:
        with self.transaction():
            return self._db.execute(sql, args).rowcount

    def _read(self, cls: Type[T], table: str, where: str, args: Sequence[Any]) -> List[T]:
        with self._lock:
            rows = self._db.execute(f"SELECT {', '.join(_columns(cls))} FROM {table} WHERE {where}", args).fetchall()
        return [_load(cls, r) for r in rows]

    def _put(self, table: str, user_id: str, item: Any) -> None:
        values = {"user_id": user_id, **_dump(item)}
        self._write(f"INSERT INTO {table} ({', '.join(values)}) VALUES ({', '.join('?' * len(values))})", list(values.values()))

    # ------------------------------------------------------------------ papers
    def add_paper(self, user_id: str, paper: Paper) -> None:
        self._put("papers", user_id, paper)

    def save_paper(self, user_id: str, paper: Paper) -> None:
        values = _dump(paper)
        self._write(f"UPDATE papers SET {', '.join(f'{k}=?' for k in values)} WHERE user_id=? AND id=?", [*values.values(), user_id, paper.id])

    def papers(self, user_id: str) -> List[Paper]:
        return self._read(Paper, "papers", "user_id=? ORDER BY created_at, rowid", (user_id,))

    def paper(self, user_id: str, paper_id: str) -> Optional[Paper]:
        return next(iter(self._read(Paper, "papers", "user_id=? AND id=?", (user_id, paper_id))), None)

    def delete_paper(self, user_id: str, paper_id: str) -> None:
        with self.transaction():
            self._write("DELETE FROM dependencies WHERE user_id=? AND (paper_id=? OR prerequisite_id=?)", (user_id, paper_id, paper_id))
            self._write("DELETE FROM collection_papers WHERE user_id=? AND paper_id=?", (user_id, paper_id))
            self._write("DELETE FROM bibliography WHERE user_id=? AND paper_id=?", (user_id, paper_id))
            self._write("DELETE FROM reading_sessions WHERE user_id=? AND paper_id=?", (user_id, paper_id))
            self._write("DELETE FROM placements WHERE user_id=? AND paper_id=?", (user_id, paper_id))
            self._write("DELETE FROM relations WHERE user_id=? AND (paper_id=? OR earlier_id=?)", (user_id, paper_id, paper_id))
            self._write("DELETE FROM papers WHERE user_id=? AND id=?", (user_id, paper_id))

    def unlink_document(self, doc_id: str) -> None:
        """The document is gone, with what was read or quoted from it; the paper, its history and its place in the graph stay."""
        with self.transaction():
            of_document = "(user_id, paper_id) IN (SELECT user_id, id FROM papers WHERE doc_id=?)"
            self._write(f"DELETE FROM placements WHERE part='found' AND {of_document}", (doc_id,))
            self._write(f"UPDATE relations SET quote='', page=0 WHERE {of_document}", (doc_id,))
            self._write("UPDATE papers SET doc_id='' WHERE doc_id=?", (doc_id,))

    # ------------------------------------------------------------------ dependencies
    def dependencies(self, user_id: str) -> List[Dependency]:
        return self._read(Dependency, "dependencies", "user_id=? ORDER BY rowid", (user_id,))

    def put_dependency(self, user_id: str, dependency: Dependency) -> None:
        with self.transaction():
            self.delete_dependency(user_id, dependency.paper_id, dependency.prerequisite_id)
            self._put("dependencies", user_id, dependency)

    def delete_dependency(self, user_id: str, paper_id: str, prerequisite_id: str) -> bool:
        return self._write("DELETE FROM dependencies WHERE user_id=? AND paper_id=? AND prerequisite_id=?",
                           (user_id, paper_id, prerequisite_id)) == 1

    # ------------------------------------------------------------------ collections
    def collections(self, user_id: str) -> List[Collection]:
        return self._read(Collection, "collections", "user_id=? ORDER BY created_at, rowid", (user_id,))

    def add_collection(self, user_id: str, collection: Collection) -> None:
        self._put("collections", user_id, collection)

    def save_collection(self, user_id: str, collection: Collection) -> None:
        values = _dump(collection)
        self._write(f"UPDATE collections SET {', '.join(f'{k}=?' for k in values)} WHERE user_id=? AND id=?",
                    [*values.values(), user_id, collection.id])

    def delete_collection(self, user_id: str, collection_id: str) -> None:
        with self.transaction():
            self._write("DELETE FROM collection_papers WHERE user_id=? AND collection_id=?", (user_id, collection_id))
            self._write("DELETE FROM collections WHERE user_id=? AND id=?", (user_id, collection_id))

    def members(self, user_id: str) -> Dict[str, List[str]]:
        """Collection id -> its paper ids in learning order."""
        with self._lock:
            rows = self._db.execute("SELECT collection_id, paper_id FROM collection_papers WHERE user_id=? ORDER BY position", (user_id,)).fetchall()
        out: Dict[str, List[str]] = {}
        for collection_id, paper_id in rows:
            out.setdefault(collection_id, []).append(paper_id)
        return out

    def set_members(self, user_id: str, collection_id: str, paper_ids: Sequence[str]) -> None:
        with self.transaction():
            self._write("DELETE FROM collection_papers WHERE user_id=? AND collection_id=?", (user_id, collection_id))
            for position, paper_id in enumerate(paper_ids, 1):
                self._write("INSERT INTO collection_papers (user_id, collection_id, paper_id, position) VALUES (?,?,?,?)",
                            (user_id, collection_id, paper_id, position))

    # ------------------------------------------------------------------ areas, placements, relations
    def areas(self, user_id: str) -> List[Area]:
        """Empty until the reader changes the default ones."""
        return self._read(Area, "areas", "user_id=? ORDER BY position", (user_id,))

    def set_areas(self, user_id: str, areas: Sequence[Area]) -> None:
        with self.transaction():
            self._write("DELETE FROM areas WHERE user_id=?", (user_id,))
            for position, a in enumerate(areas, 1):
                self._write("INSERT INTO areas (user_id, position, id, name, question, search) VALUES (?,?,?,?,?,?)",
                            (user_id, position, a.id, a.name, a.question, a.search))

    def placements(self, user_id: str) -> Dict[str, Dict[str, Any]]:
        """Paper id -> its parts: ``guess``, ``found``, ``final``. Kept apart, so that writing one never touches another."""
        with self._lock:
            rows = self._db.execute("SELECT paper_id, part, content FROM placements WHERE user_id=?", (user_id,)).fetchall()
        out: Dict[str, Dict[str, Any]] = {}
        for paper_id, part, content in rows:
            out.setdefault(paper_id, {})[part] = json.loads(content)
        return out

    def put_placement(self, user_id: str, paper_id: str, part: str, content: Dict[str, Any]) -> None:
        self._write("INSERT OR REPLACE INTO placements VALUES (?,?,?,?)", (user_id, paper_id, part, json.dumps(content, ensure_ascii=False)))

    def relations(self, user_id: str) -> List[Relation]:
        return self._read(Relation, "relations", "user_id=? ORDER BY rowid", (user_id,))

    def set_relations(self, user_id: str, paper_id: str, relations: Sequence[Relation]) -> None:
        with self.transaction():
            self._write("DELETE FROM relations WHERE user_id=? AND paper_id=?", (user_id, paper_id))
            for r in relations:
                self._put("relations", user_id, r)

    # ------------------------------------------------------------------ references
    def bibliography(self, user_id: str) -> Dict[str, Entry]:
        """Paper id -> its key, and its fields as they were imported (none: made from the paper)."""
        with self._lock:
            rows = self._db.execute("SELECT paper_id, key, type, fields FROM bibliography WHERE user_id=?", (user_id,)).fetchall()
        return {r[0]: Entry(r[1], r[2], json.loads(r[3])) for r in rows}

    def put_bibliography(self, user_id: str, paper_id: str, entry: Entry) -> None:
        self._write("INSERT OR REPLACE INTO bibliography VALUES (?,?,?,?,?)",
                    (user_id, paper_id, entry.key, entry.type, json.dumps(entry.fields, ensure_ascii=False)))

    # ------------------------------------------------------------------ reading time
    def add_session(self, user_id: str, session: ReadingSession) -> None:
        self._put("reading_sessions", user_id, session)

    def sessions(self, user_id: str) -> List[ReadingSession]:
        return self._read(ReadingSession, "reading_sessions", "user_id=? ORDER BY started_at", (user_id,))
