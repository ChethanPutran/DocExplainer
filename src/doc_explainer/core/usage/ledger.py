"""The ledger of model requests: who, when, for what, how many tokens and what it cost. Never any text."""
from __future__ import annotations

import datetime as dt
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from .scope import Charge

_SCHEMA = """
CREATE TABLE IF NOT EXISTS requests (id INTEGER PRIMARY KEY AUTOINCREMENT, at REAL NOT NULL, user_id TEXT NOT NULL, activity TEXT NOT NULL,
    doc_id TEXT NOT NULL, session_id TEXT NOT NULL, provider TEXT NOT NULL, model TEXT NOT NULL,
    input_tokens INTEGER NOT NULL, output_tokens INTEGER NOT NULL, cost REAL);
CREATE INDEX IF NOT EXISTS requests_user ON requests (user_id, at);
CREATE INDEX IF NOT EXISTS requests_provider ON requests (provider, at);
CREATE TABLE IF NOT EXISTS balances (id INTEGER PRIMARY KEY AUTOINCREMENT, provider TEXT NOT NULL, at REAL NOT NULL, amount REAL);
"""
Prices = Callable[[str, str], Optional[Tuple[float, float]]]    # (provider, model) -> US dollars for a million tokens in, out


_DAY = 86400.0
_PACE_DAYS, _PACE_NEEDS = 14, 3        # days the pace is measured over, and must have been recorded for
_QUESTIONS = 50                         # the latest ones say what a question costs


def _amount() -> Dict[str, Any]:
    return {"cost": 0.0, "estimated": 0.0, "requests": 0, "input_tokens": 0, "output_tokens": 0, "unpriced": 0}


def _estimate(prices: Prices, provider: str, model: str, tokens_in: int, tokens_out: int) -> Optional[float]:
    price = prices(provider, model)
    return (tokens_in * price[0] + tokens_out * price[1]) / 1_000_000 if price else None


class UsageLedger:
    def __init__(self, path: Path, clock: Callable[[], float] = time.time):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(str(path), check_same_thread=False)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.executescript(_SCHEMA)
        self._lock, self._clock = threading.Lock(), clock

    def record(self, charge: Charge, provider: str, model: str, input_tokens: int, output_tokens: int, cost: Optional[float]) -> None:
        """``cost`` in US dollars as the provider reported it; None = it did not say."""
        with self._lock, self._db:
            self._db.execute("INSERT INTO requests (at, user_id, activity, doc_id, session_id, provider, model, input_tokens, output_tokens, cost) "
                             "VALUES (?,?,?,?,?,?,?,?,?,?)", (self._clock(), charge.user_id, charge.activity, charge.doc_id, charge.session_id,
                                                              provider, model, input_tokens, output_tokens, cost))

    def usual_cost(self, user_id: str, activity: str, last: int = 10) -> Optional[float]:
        """What one request of this kind has cost lately, as the provider reported it; None = nobody knows yet."""
        with self._lock:
            row = self._db.execute("SELECT AVG(cost) FROM (SELECT cost FROM requests WHERE user_id=? AND activity=? AND cost IS NOT NULL "
                                   "ORDER BY id DESC LIMIT ?)", (user_id, activity, last)).fetchone()
        return row[0]

    def report(self, user_id: str, prices: Prices, days: int = 0, zone: Optional[dt.tzinfo] = None) -> Dict[str, Any]:
        """Totals, and the same by day, activity, model and (document, conversation, activity). ``days``: today and the days before it, 0 = all.
        ``estimated`` is the part of ``cost`` worked out from listed prices; ``unpriced`` counts requests whose cost is not known at all."""
        today = dt.datetime.fromtimestamp(self._clock(), zone).date()
        first = today - dt.timedelta(days=days - 1) if days else None
        since = dt.datetime.combine(first, dt.time(), zone).timestamp() if first else 0.0
        with self._lock:
            rows = self._db.execute("SELECT at, activity, doc_id, session_id, provider, model, input_tokens, output_tokens, cost FROM requests "
                                    "WHERE user_id=? AND at>=? ORDER BY at", (user_id, since)).fetchall()
            start = self._db.execute("SELECT MIN(at) FROM requests WHERE user_id=?", (user_id,)).fetchone()[0]
        total: Dict[str, Any] = _amount()
        by: Dict[str, Dict[Any, Dict[str, Any]]] = {"day": {}, "activity": {}, "model": {}, "place": {}}
        for at, activity, doc_id, session_id, provider, model, tokens_in, tokens_out, cost in rows:
            guess = cost is None
            if guess:
                cost = _estimate(prices, provider, model, tokens_in, tokens_out)
            keys = {"day": dt.datetime.fromtimestamp(at, zone).date(), "activity": activity, "model": (provider, model),
                    "place": (doc_id, session_id, activity)}
            for amount in (total, *(by[name].setdefault(key, _amount()) for name, key in keys.items())):
                amount["requests"] += 1
                amount["input_tokens"] += tokens_in
                amount["output_tokens"] += tokens_out
                amount["unpriced"] += cost is None
                amount["cost"] += cost or 0.0
                amount["estimated"] += (cost or 0.0) if guess else 0.0
        if by["day"]:
            first = first or min(by["day"])
        return {"total": total, "since": start or 0.0, "by_place": by["place"],
                "days": [{"day": day.isoformat(), **by["day"].get(day, _amount())} for day in _days(first, today)] if by["day"] else [],
                "activities": _dearest([{"activity": a, **amount} for a, amount in by["activity"].items()]),
                "models": _dearest([{"provider": p, "model": m, **amount} for (p, m), amount in by["model"].items()])}

    # ------------------------------------------------------------------ what is left
    def set_balance(self, provider: str, amount: Optional[float]) -> None:
        """What the provider's website says is left now; None = forget it."""
        with self._lock, self._db:
            self._db.execute("INSERT INTO balances (provider, at, amount) VALUES (?,?,?)", (provider, self._clock(), amount))

    def _spent(self, provider: str, prices: Prices, since: float, until: float) -> float:
        """By everybody: the balance belongs to the account."""
        with self._lock:
            rows = self._db.execute("SELECT model, input_tokens, output_tokens, cost FROM requests WHERE provider=? AND at>=? AND at<?",
                                    (provider, since, until)).fetchall()
        return sum(cost if cost is not None else _estimate(prices, provider, model, a, b) or 0.0 for model, a, b, cost in rows)

    def balance(self, user_id: str, provider: str, prices: Prices) -> Optional[Dict[str, Any]]:
        """What is left by now, how long it lasts at the recent pace, and what was spent outside this ledger; None = no balance was given."""
        with self._lock:
            given = self._db.execute("SELECT at, amount FROM balances WHERE provider=? ORDER BY id DESC LIMIT 2", (provider,)).fetchall()
            first = self._db.execute("SELECT MIN(at) FROM requests WHERE provider=?", (provider,)).fetchone()[0]
        if not given or given[0][1] is None:
            return None
        now, (at, amount) = self._clock(), given[0]
        left = amount - self._spent(provider, prices, at, now + 1)
        elsewhere = None
        if len(given) > 1 and given[1][1] is not None:
            missing = given[1][1] - self._spent(provider, prices, given[1][0], at) - amount
            elsewhere = missing if missing >= 0 else None                   # negative: credits were bought in between
        pace = None
        if first is not None and now - first >= _PACE_NEEDS * _DAY:         # one busy day says nothing about the next weeks
            window = min(_PACE_DAYS * _DAY, now - first)
            pace = self._spent(provider, prices, now - window, now + 1) / (window / _DAY)
        with self._lock:
            chats = self._db.execute("SELECT model, input_tokens, output_tokens, cost FROM requests WHERE user_id=? AND provider=? AND "
                                     "activity='chat' ORDER BY id DESC LIMIT ?", (user_id, provider, _QUESTIONS)).fetchall()
        costs = [c for c in (cost if cost is not None else _estimate(prices, provider, model, a, b) for model, a, b, cost in chats) if c is not None]
        question = sum(costs) / len(costs) if costs else 0.0
        return {"given": amount, "given_at": at, "left": left, "elsewhere": elsewhere, "a_day": pace,
                "days_left": max(0.0, left) / pace if pace else None, "a_question": question or None,
                "questions_left": int(max(0.0, left) / question) if question else None}

    @staticmethod
    def add(into: Dict[str, Any], amount: Dict[str, Any]) -> None:
        for name in _amount():
            into[name] = into.get(name, 0) + amount[name]


def _days(first: dt.date, last: dt.date) -> List[dt.date]:
    return [first + dt.timedelta(days=n) for n in range((last - first).days + 1)]


def _dearest(entries: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return sorted(entries, key=lambda e: (-e["cost"], -e["input_tokens"] - e["output_tokens"]))
