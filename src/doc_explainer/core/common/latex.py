"""Plain text to LaTeX and back, as far as references and exported texts need it."""
from __future__ import annotations

import re
import unicodedata

_SPECIAL = {"\\": r"\textbackslash{}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}", **{c: "\\" + c for c in "&%$#_{}"}}
_ACCENTS = {'"': "\u0308", "'": "\u0301", "`": "\u0300", "^": "\u0302", "~": "\u0303", "=": "\u0304", ".": "\u0307", "u": "\u0306", "v": "\u030c",
            "H": "\u030b", "c": "\u0327", "k": "\u0328", "r": "\u030a", "d": "\u0323", "b": "\u0331"}
_LETTERS = {"ss": "ß", "o": "ø", "O": "Ø", "l": "ł", "L": "Ł", "ae": "æ", "AE": "Æ", "oe": "œ", "OE": "Œ", "aa": "å", "AA": "Å", "i": "i", "j": "j",
            "textendash": "–", "textemdash": "—", "textbackslash": "\\", "textasciitilde": "~", "textasciicircum": "^", "ldots": "...", "dots": "..."}
_ACCENT = re.compile(r"\\(?:([\"'`^~=.])\s*(?:\{\s*\\?([A-Za-z])\s*\}|\\?([A-Za-z]))|([uvHckrdb])\s*(?:\{\s*\\?([A-Za-z])\s*\}|(?<=[A-Za-z])\s+\\?([A-Za-z])))")
_NAMED = re.compile(r"\\(" + "|".join(sorted(_LETTERS, key=len, reverse=True)) + r")(?![A-Za-z])(?:\{\}|[ \t]+)?")
_TOKEN = re.compile(r"\\([&%$#_{}])|(\$[^$]*\$)|(\\[A-Za-z]+\*?[ \t]*)|([{}])|(~)")


def escape(text: str) -> str:
    return "".join(_SPECIAL.get(c, c) for c in text)


def plain(text: str) -> str:
    """What LaTeX would print, without its formatting. Mathematics stays as it is."""
    def accent(m: re.Match) -> str:
        mark, letter = (m.group(1), m.group(2) or m.group(3)) if m.group(1) else (m.group(4), m.group(5) or m.group(6))
        return unicodedata.normalize("NFC", letter + _ACCENTS[mark])

    def token(m: re.Match) -> str:
        return m.group(1) or m.group(2) or (" " if m.group(5) else "")
    kept = []

    def named(m: re.Match) -> str:                      # "\textbackslash{}" must not start a command of its own afterwards
        kept.append(_LETTERS[m.group(1)])
        return f"\x00{len(kept) - 1}\x01"
    text = _TOKEN.sub(token, _NAMED.sub(named, _ACCENT.sub(accent, text.replace("\x00", "").replace("\x01", ""))))
    text = text.replace("---", "—").replace("--", "–").replace("``", "“").replace("''", "”")
    text = re.sub("\x00(\\d+)\x01", lambda m: kept[int(m.group(1))], text)
    return " ".join(text.split())
