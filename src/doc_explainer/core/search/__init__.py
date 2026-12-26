"""Finds words in what the reader has: texts, notes and conversations. It knows rows only; the orchestrator feeds it."""
from .store import DamagedIndex, Entry, Hit, SqliteSearchStore, match_expression

__all__ = ["SqliteSearchStore", "Entry", "Hit", "DamagedIndex", "match_expression"]
