"""A full-text index of words (SQLite FTS5; docs/design/d17-search-everything.md).

It is a second copy of the reader's text, so whatever is deleted has to be gone from the file too: both ``secure_delete`` settings see to
that. It holds nothing that is not elsewhere, so a damaged one is thrown away and made again."""
from __future__ import annotations

import json
import logging
import re
import sqlite3
import threading
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional, Sequence, Set, Tuple

logger = logging.getLogger(__name__)

TOKENS = "tokenize=\"unicode61 remove_diacritics 2\""
_SCHEMA = f"""
CREATE TABLE IF NOT EXISTS entries (id INTEGER PRIMARY KEY, user_id TEXT NOT NULL, doc_id TEXT NOT NULL, kind TEXT NOT NULL, ref TEXT NOT NULL,
    parent TEXT NOT NULL, page INTEGER, section TEXT NOT NULL, at REAL NOT NULL, text TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS entries_doc ON entries (doc_id, kind);
CREATE INDEX IF NOT EXISTS entries_ref ON entries (kind, ref);
CREATE INDEX IF NOT EXISTS entries_parent ON entries (parent);
CREATE TABLE IF NOT EXISTS stamps (doc_id TEXT PRIMARY KEY, stamp TEXT NOT NULL);
CREATE VIRTUAL TABLE IF NOT EXISTS words USING fts5(text, content='entries', content_rowid='id', {TOKENS});
CREATE TRIGGER IF NOT EXISTS entries_in AFTER INSERT ON entries BEGIN INSERT INTO words (rowid, text) VALUES (new.id, new.text); END;
CREATE TRIGGER IF NOT EXISTS entries_out AFTER DELETE ON entries BEGIN
    INSERT INTO words (words, rowid, text) VALUES ('delete', old.id, old.text); END;
"""
_OPEN, _CLOSE = "\x02", "\x03"          # around the words found; no text has these
_MARKS = re.compile(f"[{_OPEN}{_CLOSE}]")
CANDIDATES = 200                        # of one kind that are looked at, the best first
PER_DOCUMENT = 3                        # hits of one document before the others have had a turn
PASSAGE = 4000


class DamagedIndex(Exception):
    """The file cannot be read any more. It has to be made again."""


@dataclass(frozen=True)
class Entry:
    doc_id: str
    kind: str
    ref: str                            # what it is there: a node, a message, a note
    text: str
    user_id: str = ""                   # empty: it belongs to the document, whoever may read that
    parent: str = ""                    # the conversation of a message or note
    page: Optional[int] = None
    section: str = ""
    at: float = 0.0


@dataclass(frozen=True)
class Hit:
    entry: Entry
    snippet: str
    marks: List[Tuple[int, int]]        # where the words are in the snippet


def match_expression(query: str) -> str:
    """What the reader typed, as FTS5 reads it: every word has to be there, the last one may be unfinished, "words in quotes" stand next to
    each other. Each piece is quoted, so nothing is ever taken for an operator. Empty if there is no word in it."""
    pieces, last_open = [], False
    for quoted, word in re.findall(r'"([^"]*)"|([^\s"]+)', query):
        text = quoted or word
        if any(c.isalnum() for c in text):
            pieces.append(text)
            last_open = not quoted
    unfinished = last_open and not query[-1:].isspace() and len(pieces[-1]) > 1         # (one letter begins almost everything)
    return " ".join(f'"{p}"' + ("*" if unfinished and i == len(pieces) - 1 else "") for i, p in enumerate(pieces))


def _connect(path: str) -> sqlite3.Connection:
    db = sqlite3.connect(path, check_same_thread=False)
    db.execute("PRAGMA secure_delete=ON")
    db.executescript(_SCHEMA)
    db.execute("INSERT INTO words (words, rank) VALUES ('secure-delete', 1)")
    db.commit()
    return db


class SqliteSearchStore:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        try:
            self._db = _connect(str(self.path))
        except sqlite3.DatabaseError as e:
            logger.warning("The search index is damaged and is made again: %s", e)
            self._db = None
            self.start_again()

    def start_again(self) -> None:
        """An empty index in place of a damaged one."""
        with self._lock:
            if self._db is not None:
                self._db.close()
            for end in ("", "-journal", "-wal", "-shm"):
                Path(f"{self.path}{end}").unlink(missing_ok=True)
            self._db = _connect(str(self.path))

    @contextmanager
    def _using(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            try:
                with self._db:
                    yield self._db
            except (sqlite3.OperationalError, sqlite3.IntegrityError, sqlite3.ProgrammingError):
                raise                                   # the disk is full, the file is locked: not damaged
            except sqlite3.DatabaseError as e:
                raise DamagedIndex(str(e)) from e

    # ------------------------------------------------------------------ writing
    @staticmethod
    def _add(db: sqlite3.Connection, entries: Iterable[Entry]) -> None:
        db.executemany("INSERT INTO entries (user_id, doc_id, kind, ref, parent, page, section, at, text) VALUES (?,?,?,?,?,?,?,?,?)",
                       [(e.user_id, e.doc_id, e.kind, e.ref, e.parent, e.page, e.section, e.at, _MARKS.sub("", e.text)) for e in entries])

    def put(self, entries: Sequence[Entry]) -> None:
        """Add these, in place of what was there under the same kind and ref."""
        with self._using() as db:
            db.executemany("DELETE FROM entries WHERE kind=? AND ref=?", [(e.kind, e.ref) for e in entries])
            self._add(db, entries)

    def put_document(self, doc_id: str, stamp: str, entries: Sequence[Entry]) -> None:
        """The whole text of a document, in place of its earlier one. ``stamp``: which state of it this is."""
        with self._using() as db:
            db.execute("DELETE FROM entries WHERE doc_id=? AND user_id=''", (doc_id,))
            self._add(db, entries)
            db.execute("INSERT OR REPLACE INTO stamps VALUES (?,?)", (doc_id, stamp))

    def delete(self, kind: str, refs: Sequence[str]) -> None:
        with self._using() as db:
            db.executemany("DELETE FROM entries WHERE kind=? AND ref=?", [(kind, r) for r in refs])

    def delete_parent(self, parent: str) -> None:
        with self._using() as db:
            db.execute("DELETE FROM entries WHERE parent=?", (parent,))

    def delete_text(self, doc_id: str) -> None:
        with self._using() as db:
            db.execute("DELETE FROM entries WHERE doc_id=? AND user_id=''", (doc_id,))
            db.execute("DELETE FROM stamps WHERE doc_id=?", (doc_id,))

    # ------------------------------------------------------------------ what is there
    def stamps(self) -> Dict[str, str]:
        with self._using() as db:
            return dict(db.execute("SELECT doc_id, stamp FROM stamps"))

    def refs(self) -> Set[Tuple[str, str]]:
        """(kind, ref) of everything that is not the text of a document."""
        with self._using() as db:
            return set(db.execute("SELECT kind, ref FROM entries WHERE user_id<>''"))

    # ------------------------------------------------------------------ finding
    def search(self, user_id: str, doc_ids: Sequence[str], query: str, kinds: Sequence[str], limit: int) -> Tuple[List[Hit], bool]:
        """The best hits of these kinds together, in documents of this reader (``doc_ids``), and whether there are more."""
        match = match_expression(query)
        if not match or not doc_ids or not kinds:
            return [], False
        with self._using() as db:
            rows = db.execute(
                "SELECT e.id, e.doc_id FROM words JOIN entries e ON e.id = words.rowid WHERE words MATCH ? "
                "AND e.kind IN (SELECT value FROM json_each(?)) AND e.doc_id IN (SELECT value FROM json_each(?)) AND e.user_id IN ('', ?) "
                "ORDER BY bm25(words), e.at DESC, e.id LIMIT ?",
                (match, json.dumps(list(kinds)), json.dumps(list(doc_ids)), user_id, CANDIDATES)).fetchall()
            chosen = in_turn(rows, limit)
            return [self._hit(db, match, i) for i, _ in chosen], len(rows) > len(chosen)

    @staticmethod
    def _hit(db: sqlite3.Connection, match: str, entry_id: int) -> Hit:
        r = db.execute(f"SELECT e.doc_id, e.kind, e.ref, e.text, e.user_id, e.parent, e.page, e.section, e.at, "
                       f"snippet(words, 0, '{_OPEN}', '{_CLOSE}', '...', 24) FROM words JOIN entries e ON e.id = words.rowid "
                       "WHERE words MATCH ? AND words.rowid = ?", (match, entry_id)).fetchone()
        snippet, marks = marked(r[9])
        return Hit(Entry(r[0], r[1], r[2], r[3][:PASSAGE], *r[4:9]), snippet, marks)

    @staticmethod
    def among(query: str, texts: Sequence[str]) -> List[Tuple[int, List[Tuple[int, int]]]]:
        """Which of a few short texts have these words (the best first), and where: for titles, which are kept elsewhere and can change."""
        match = match_expression(query)
        if not match or not texts:
            return []
        db = sqlite3.connect(":memory:")
        try:
            db.execute(f"CREATE VIRTUAL TABLE t USING fts5(text, {TOKENS})")
            db.executemany("INSERT INTO t (rowid, text) VALUES (?,?)", enumerate(_MARKS.sub("", t) for t in texts))
            rows = db.execute(f"SELECT rowid, highlight(t, 0, '{_OPEN}', '{_CLOSE}') FROM t WHERE t MATCH ? ORDER BY bm25(t), rowid", (match,)).fetchall()
        finally:
            db.close()
        return [(i, marked(text)[1]) for i, text in rows]


def marked(text: str) -> Tuple[str, List[Tuple[int, int]]]:
    """The text without the marks, and where they were."""
    out, marks, start, length = [], [], 0, 0
    for piece in re.split(f"([{_OPEN}{_CLOSE}])", text):
        if piece == _OPEN:
            start = length
        elif piece == _CLOSE:
            marks.append((start, length))
        else:
            piece = re.sub(r"\s", " ", piece)
            out.append(piece)
            length += len(piece)
    return "".join(out), marks


def in_turn(rows: Sequence[tuple], limit: int) -> List[tuple]:
    """The first ``limit`` of (id, document), but a document with many hits lets the others go first after a few."""
    seen: Dict[str, int] = {}
    first, rest = [], []
    for row in rows:
        seen[row[1]] = seen.get(row[1], 0) + 1
        (first if seen[row[1]] <= PER_DOCUMENT else rest).append(row)
    return (first + rest)[:limit]
