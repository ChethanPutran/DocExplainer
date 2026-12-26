"""Reviews, in the file of the cards. A section and its text are one row, so that writing one never touches another."""
from __future__ import annotations

import json
from dataclasses import asdict
from typing import List, Optional

from .review import Review, Section, Source
from .store import SqliteSynthesisStore

_SCHEMA = """
CREATE TABLE IF NOT EXISTS reviews (user_id TEXT NOT NULL, id TEXT NOT NULL, name TEXT NOT NULL, collection_id TEXT NOT NULL, question TEXT NOT NULL,
    language TEXT NOT NULL, words INTEGER NOT NULL, papers TEXT NOT NULL, not_used TEXT NOT NULL, created_at REAL NOT NULL, updated_at REAL NOT NULL,
    PRIMARY KEY (user_id, id));
CREATE TABLE IF NOT EXISTS review_sections (user_id TEXT NOT NULL, review_id TEXT NOT NULL, id TEXT NOT NULL, position INTEGER NOT NULL, title TEXT NOT NULL,
    point TEXT NOT NULL, papers TEXT NOT NULL, text TEXT NOT NULL, sources TEXT NOT NULL, edited INTEGER NOT NULL, seen TEXT NOT NULL,
    new_text TEXT NOT NULL, new_sources TEXT NOT NULL, PRIMARY KEY (user_id, review_id, id));
"""


def _json(value) -> str:
    return json.dumps(value, ensure_ascii=False)


def _sources(text: str) -> List[Source]:
    return [Source(**s) for s in json.loads(text)]


class SqliteReviewStore:
    def __init__(self, cards: SqliteSynthesisStore):
        self._db, self._lock = cards._db, cards._lock
        with self._lock:
            self._db.executescript(_SCHEMA)

    def reviews(self, user_id: str) -> List[Review]:
        """The one changed last first, without their sections."""
        with self._lock:
            rows = self._db.execute("SELECT id, name, collection_id, question, language, words, papers, not_used, created_at, updated_at FROM reviews "
                                    "WHERE user_id=? ORDER BY updated_at DESC, rowid DESC", (user_id,)).fetchall()
        return [Review(*r[:6], json.loads(r[6]), [], json.loads(r[7]), r[8], r[9]) for r in rows]

    def review(self, user_id: str, review_id: str) -> Optional[Review]:
        with self._lock:
            found = next((r for r in self.reviews(user_id) if r.id == review_id), None)
            if found is None:
                return None
            rows = self._db.execute("SELECT id, title, point, papers, text, sources, edited, seen, new_text, new_sources FROM review_sections "
                                    "WHERE user_id=? AND review_id=? ORDER BY position", (user_id, review_id)).fetchall()
        found.sections = [Section(r[0], r[1], r[2], json.loads(r[3]), r[4], _sources(r[5]), bool(r[6]), json.loads(r[7]), r[8], _sources(r[9])) for r in rows]
        return found

    def save(self, user_id: str, review: Review) -> None:
        """The review and which sections it has, in their order. The texts of sections that are there already are not touched."""
        with self._lock, self._db:
            self._db.execute("INSERT OR REPLACE INTO reviews VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                             (user_id, review.id, review.name, review.collection_id, review.question, review.language, review.words, _json(review.papers),
                              _json(review.not_used), review.created_at, review.updated_at))
            keep = [s.id for s in review.sections]
            for (i,) in self._db.execute("SELECT id FROM review_sections WHERE user_id=? AND review_id=?", (user_id, review.id)).fetchall():
                if i not in keep:
                    self._db.execute("DELETE FROM review_sections WHERE user_id=? AND review_id=? AND id=?", (user_id, review.id, i))
            for position, s in enumerate(review.sections):
                self._db.execute("INSERT INTO review_sections VALUES (?,?,?,?,?,?,?,'','[]',0,'[]','','[]') ON CONFLICT (user_id, review_id, id) DO UPDATE SET "
                                 "position=excluded.position, title=excluded.title, point=excluded.point, papers=excluded.papers",
                                 (user_id, review.id, s.id, position, s.title, s.point, _json(s.papers)))

    def save_text(self, user_id: str, review_id: str, s: Section, at: float) -> None:
        with self._lock, self._db:
            self._db.execute("UPDATE review_sections SET text=?, sources=?, edited=?, seen=?, new_text=?, new_sources=? WHERE user_id=? AND review_id=? AND id=?",
                             (s.text, _json([asdict(x) for x in s.sources]), int(s.edited), _json(s.seen), s.new_text,
                              _json([asdict(x) for x in s.new_sources]), user_id, review_id, s.id))
            self._db.execute("UPDATE reviews SET updated_at=? WHERE user_id=? AND id=?", (at, user_id, review_id))

    def delete(self, user_id: str, review_id: str) -> None:
        with self._lock, self._db:
            self._db.execute("DELETE FROM reviews WHERE user_id=? AND id=?", (user_id, review_id))
            self._db.execute("DELETE FROM review_sections WHERE user_id=? AND review_id=?", (user_id, review_id))

    def forget_collection(self, user_id: str, collection_id: str) -> None:
        with self._lock, self._db:
            self._db.execute("UPDATE reviews SET collection_id='' WHERE user_id=? AND collection_id=?", (user_id, collection_id))
