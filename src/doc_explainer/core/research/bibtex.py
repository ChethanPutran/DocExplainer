"""Reading and writing BibTeX: what Zotero, Google Scholar and arXiv write, not every trick of the format.

A field keeps its text as it stands between the braces, so an entry can be written out again as it came. Nothing here opens files or addresses
that an entry names."""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Collection, Dict, List, Mapping, Tuple

from ..common.latex import escape, plain

MONTHS = frozenset("jan feb mar apr may jun jul aug sep oct nov dec".split())
MOST_CHARS = 200_000                    # of one value, after its abbreviations are written out
_START = re.compile(r"@\s*([A-Za-z]+)\s*([{(])")
_NEXT = re.compile(r"\n[ \t]*@\s*[A-Za-z]+\s*[{(]")
_NAME = re.compile(r"\s*([^\s=,{}()\"#%']+)\s*=\s*")
_BARE = re.compile(r"[^\s,#{}()\"=]+")
_ARXIV = re.compile(r"(?:arxiv[:.\s]*|arxiv\.org/(?:abs|pdf)/)(\d{4}\.\d{4,5}|[a-z-]+(?:\.[a-z]{2})?/\d{7})", re.I)
_ARXIV_ID = re.compile(r"^(?:arxiv:)?(\d{4}\.\d{4,5}|[a-z-]+(?:\.[a-z]{2})?/\d{7})(?:v\d+)?$", re.I)
_SHORT = frozenset("a an and are as at by do does for from how in into is it its not of on or that the their this to towards toward via what when where why "
                   "with without you your using".split())
_NEEDS = {"article": ("author", "title", "journal", "year"), "inproceedings": ("author", "title", "booktitle", "year"),
          "conference": ("author", "title", "booktitle", "year"), "book": ("author", "title", "publisher", "year"),
          "incollection": ("author", "title", "booktitle", "publisher", "year"), "phdthesis": ("author", "title", "school", "year"),
          "mastersthesis": ("author", "title", "school", "year"), "techreport": ("author", "title", "institution", "year")}
_ALSO = {"journal": ("journaltitle",), "year": ("date",), "author": ("editor",), "school": ("institution",)}        # as BibLaTeX says it


class Broken(ValueError):
    pass


@dataclass
class Entry:
    key: str
    type: str
    fields: Dict[str, str] = field(default_factory=dict)
    line: int = 0


@dataclass
class Problem:
    line: int
    why: str


# ---------------------------------------------------------------------------------------------- reading
class _Reader:
    def __init__(self, text: str):
        self.text, self.strings, self._following = text, {}, -1

    def _space(self, at: int) -> int:
        while at < len(self.text) and self.text[at].isspace():
            at += 1
        return at

    def _group(self, at: int, end: str) -> int:
        """The position of ``end``, outside braces. An entry that begins meanwhile means that a brace is missing."""
        depth, text = 0, self.text
        if self._following < at:
            following = _NEXT.search(text, at)
            self._following = following.start() if following else len(text)
        limit = self._following
        while at < limit:
            c = text[at]
            if c == end and depth == 0:
                return at
            depth += (c == "{") - (c == "}")
            if depth < 0:
                break
            at += 1
        raise Broken("a closing brace or quotation mark is missing")

    def value(self, at: int) -> Tuple[str, int]:
        parts, size = [], 0
        while True:
            at = self._space(at)
            c = self.text[at:at + 1]
            if c in ("{", '"') and c:
                end = self._group(at + 1, "}" if c == "{" else '"')
                part, at = self.text[at + 1:end], end + 1
            else:
                bare = _BARE.match(self.text, at)
                if bare is None:
                    raise Broken("a field has no value")
                part, at = self.strings.get(bare.group().lower(), bare.group()), bare.end()
            size += len(part)
            if size > MOST_CHARS:
                raise Broken("a field is too long")
            parts.append(part)
            at = self._space(at)
            if self.text[at:at + 1] != "#":
                return "".join(parts), at
            at += 1

    def fields(self, at: int, close: str) -> Tuple[Dict[str, str], int]:
        found: Dict[str, str] = {}
        while True:
            at = self._space(at)
            c = self.text[at:at + 1]
            if c == close:
                return found, at + 1
            if c == ",":
                at += 1
                continue
            name = _NAME.match(self.text, at)
            if name is None:
                raise Broken("something that is no field" if c else "the entry does not end")
            value, at = self.value(name.end())
            found.setdefault(name.group(1).lower(), value.strip())
            if self.text[at:at + 1] not in (",", close):
                if self.text[at:at + 1] in ("", "@"):
                    raise Broken("a closing brace is missing")
                raise Broken(f"a comma is missing after “{name.group(1)}”")


def read(text: str) -> Tuple[List[Entry], List[Problem]]:
    """The entries, and what could not be read. One broken entry does not stop the others."""
    text = "\n" + text.replace("\r\n", "\n").replace("\r", "\n")
    reader, entries, problems, at, line, counted = _Reader(text), [], [], 0, 0, 0
    while True:
        start = _START.search(text, at)
        if start is None:
            return entries, problems
        line += text.count("\n", counted, start.start())
        counted = start.start()
        kind, close = start.group(1).lower(), "}" if start.group(2) == "{" else ")"
        try:
            if kind in ("comment", "preamble"):
                at = reader._group(start.end(), close) + 1
            elif kind == "string":
                found, at = reader.fields(start.end(), close)
                reader.strings.update(found)
            else:
                end = re.compile(r"[,\s" + re.escape(close) + "]").search(text, reader._space(start.end()))
                key = text[start.end():end.start()].strip() if end else ""
                found, at = reader.fields(end.start() if end else len(text), close)
                entries.append(Entry(key, kind, found, line))
        except Broken as e:
            problems.append(Problem(line, str(e)))
            following = _NEXT.search(text, start.end())
            at = following.start() if following else len(text)


def people(value: str) -> str:
    """``Vaswani, Ashish and Shazeer, Noam`` as the app writes it: Ashish Vaswani, Noam Shazeer."""
    names, depth, begin = [], 0, 0
    for m in re.finditer(r"[{}]|\s+and\s+", value):
        if m.group() in "{}":
            depth += 1 if m.group() == "{" else -1
        elif depth == 0:
            names.append(value[begin:m.start()])
            begin = m.end()
    names.append(value[begin:])
    out = []
    for name in names:
        whole = name.strip()
        if whole.startswith("{") and whole.endswith("}"):               # an organisation
            out.append(plain(whole).replace(",", ""))
            continue
        parts = [plain(p) for p in whole.split(",")]
        name = " ".join([parts[-1], parts[0], *parts[1:-1]] if len(parts) > 1 else parts).strip()
        if name:
            out.append("et al." if name.lower() == "others" else name)
    return ", ".join(out)


def paper_of(entry: Entry) -> Dict[str, Any]:
    """What the app keeps of an entry; "" and 0 = the entry does not say."""
    f = entry.fields
    year = re.search(r"\b(1[5-9]|20)\d\d\b", plain(f.get("year", "") or f.get("date", "")))
    arxiv = _ARXIV_ID.match(f.get("eprint", "").strip()) if f.get("archiveprefix", f.get("eprinttype", "arxiv")).strip().lower() == "arxiv" else None
    arxiv = arxiv or next((m for name in ("url", "journal", "journaltitle", "note", "howpublished", "doi") if (m := _ARXIV.search(f.get(name, "")))), None)
    url = f.get("url", "").replace("\\", "").strip()
    return {"title": plain(f.get("title", ""))[:500], "authors": people(f.get("author", ""))[:2000], "year": int(year.group()) if year else 0,
            "arxiv_id": arxiv.group(1).lower() if arxiv else "", "doi": f.get("doi", "").replace("\\", "").strip()[:300],
            "url": url[:2000] if re.match(r"https?://\S+$", url, re.I) else ""}


# ---------------------------------------------------------------------------------------------- writing
def _ascii(word: str) -> str:
    for special, letter in (("ß", "ss"), ("ø", "o"), ("Ø", "O"), ("ł", "l"), ("Ł", "L"), ("æ", "ae"), ("Æ", "AE"), ("œ", "oe")):
        word = word.replace(special, letter)
    return re.sub(r"[^a-z0-9]", "", unicodedata.normalize("NFKD", word).encode("ascii", "ignore").decode().lower())


def make_key(paper: Mapping[str, Any], taken: Collection[str]) -> str:
    """``vaswani2017attention``, with ``a``, ``b``... if there is one already. BibTeX does not tell capital letters apart."""
    first = re.split(r",| and ", paper["authors"])[0].split()
    words = [_ascii(w) for w in re.split(r"[\s\-–—:/]+", paper["title"])]
    word = next((w for w in words if len(w) > 3 and w not in _SHORT), next((w for w in words if w and w not in _SHORT), ""))
    key = f"{_ascii(first[-1]) if first else ''}{paper['year'] or ''}{word}" or "paper"
    return free_key(key, taken)


def free_key(key: str, taken: Collection[str]) -> str:
    used, number, candidate = {k.lower() for k in taken}, 0, key
    while candidate.lower() in used:
        number += 1
        candidate = key + (chr(96 + number) if number <= 26 else f"_{number}")
    return candidate


def _author_field(authors: str) -> str:
    authors = re.sub(r"(?:,|\s)\s*(?:et al\.?|and others)\s*$", " and others", authors.strip())
    pieces = [p.strip() for p in authors.split(" and ")]
    if len(pieces) > 1 and all(p.count(",") == 1 or p == "others" for p in pieces) and any("," in p and len(p.split(",")[0].split()) == 1 for p in pieces) \
            and (len(pieces) > 2 or pieces[-1] != "others"):
        return " and ".join(escape(p) for p in pieces)                  # written like in BibTeX already
    names = [n.strip() for p in pieces for n in p.split(",") if n.strip()]
    initials = [bool(re.fullmatch(r"(?:\w\.?[ -]?){1,4}", n)) and n.upper() == n for n in names]
    if len(names) > 1 and len(names) % 2 == 0 and all(initials[1::2]) and not any(initials[::2]):       # Vaswani, A., Shazeer, N.
        names = [f"{a}, {b}" for a, b in zip(names[::2], names[1::2])]
    return " and ".join(escape(n) for n in names)


def _title_field(title: str) -> str:
    """Styles write titles in small letters; names like BERT are kept by braces."""
    return " ".join("{" + escape(w) + "}" if re.search(r"\w[^\W\d_]*[A-Z]", w) and "$" not in w else escape(w) for w in title.split())


def _address(value: str) -> str:
    return re.sub(r"[{}\\\s]", lambda m: f"%{ord(m.group()):02X}", value)


def fields_of(paper: Mapping[str, Any]) -> Tuple[str, Dict[str, str]]:
    """Type and fields from what the app knows; what it does not know is left out."""
    arxiv, doi = paper["arxiv_id"], paper["doi"]
    published = doi and not doi.startswith("10.48550/")                  # (arXiv gives such numbers to its preprints)
    found = {"title": _title_field(paper["title"]), "author": _author_field(paper["authors"]), "year": str(paper["year"] or ""),
             "doi": _address(doi), "eprint": arxiv, "archiveprefix": "arXiv" if arxiv else "", "url": _address(paper["url"])}
    return "article" if published else "misc", {k: v for k, v in found.items() if v}


def missing(kind: str, fields: Mapping[str, str]) -> List[str]:
    """What a reference of this type usually has and this one has not."""
    return [n for n in _NEEDS.get(kind, ("author", "title", "year")) if not any(fields.get(x) for x in (n, *_ALSO.get(n, ())))]


def write(entries: Collection[Entry]) -> str:
    def value(name: str, text: str) -> str:
        return text if name == "month" and text.lower() in MONTHS else "{" + text + "}"
    return "\n".join(f"@{e.type}{{{e.key},\n" + "".join(f"  {name} = {value(name, text)},\n" for name, text in e.fields.items()) + "}\n" for e in entries)
