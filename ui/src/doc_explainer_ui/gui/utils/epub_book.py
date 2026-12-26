"""An EPUB is read as a PDF copy with fixed pages, made once and kept (docs/design/d19-epub.md).

The copy is a document of the reader, not a cache: highlights belong to its content, and a second conversion would have other bytes. So it is
never made again by itself, also not by a newer version of the app."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

from .background import Cancelled

BOOKS = Path.home() / ".doc_explainer" / "books"
SECONDS = 120
ABOUT = "book.json"
_CONVERTER = Path(__file__).with_name("epub_convert.py")


class BookError(Exception):
    """A message that can be shown to the reader as it is."""


@dataclass
class Book:
    path: str                           # of the copy
    pages: int = 0
    formulas: int = 0
    lost: List[str] = field(default_factory=list)       # scripts that came out damaged: the tutor cannot use this text
    new: bool = False                   # converted just now


def is_epub(path: str) -> bool:
    return str(path).lower().endswith(".epub")


def about(copy: str) -> Optional[Book]:
    """The book a PDF is the copy of; None for every other file."""
    try:
        known = json.loads((Path(copy).parent / ABOUT).read_text(encoding="utf-8"))
        if known["file"] == Path(copy).name:
            return Book(str(copy), known["pages"], known["formulas"], list(known["lost"]))
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return None


def damaged(path: str) -> str:
    """Why the text of this document cannot be used by the tutor; "" for every document but a book with lost text."""
    book = about(path) if path else None
    if not book or not book.lost:
        return ""
    return (f"Text in this script did not survive the conversion of the book to pages: {', '.join(book.lost)}. "
            "The AI tutor and the search would work with wrong words, so they are not available for this book.")


def shown_name(path: str) -> str:
    """The copy of a book is called by its title: the reader opened no PDF."""
    name = Path(path).name
    return name[:-4] if about(path) else name


def prepare(epub: str, folder: Optional[Path] = None, cancel: Optional[threading.Event] = None, seconds: float = SECONDS) -> Book:
    """The copy of this book: the one there is, wherever the EPUB lies now, or a new one. Raises ``BookError``. For worker threads."""
    folder = Path(folder or BOOKS)
    try:
        with open(epub, "rb") as f:
            home = folder / hashlib.file_digest(f, "sha256").hexdigest()[:32]
    except OSError as e:
        raise BookError(f"The book cannot be read: {e.strerror or e}.") from e
    there = _there(home)
    if there:
        return there
    try:
        folder.mkdir(parents=True, exist_ok=True)
        work = Path(tempfile.mkdtemp(prefix=".new-", dir=folder))
    except OSError as e:
        raise BookError(f"There is no place for the copy of the book: {e.strerror or e}.") from e
    try:
        found = _convert(epub, work, cancel, seconds)
        name = _file_name(found["title"] or Path(epub).stem)
        (work / "copy.pdf").replace(work / name)
        (work / "report.json").unlink()
        (work / ABOUT).write_text(json.dumps({"file": name, "book": Path(epub).name, **{k: found[k] for k in ("pages", "formulas", "lost")}},
                                             ensure_ascii=False), encoding="utf-8")
        try:
            work.rename(home)                               # only a finished copy gets its place
        except OSError:
            there = _there(home)                            # made twice at the same time: the first one stays
            if not there:
                raise
            return there
        return Book(str(home / name), found["pages"], found["formulas"], found["lost"], True)
    except OSError as e:
        raise BookError(f"The copy of the book could not be saved: {e.strerror or e}.") from e
    finally:
        shutil.rmtree(work, ignore_errors=True)             # (gone already when all went well)


def _file_name(title: str) -> str:
    """Only what no file name may hold is taken out: the vowels of Hindi are no "letters" for a regular expression."""
    title = "".join(" " if c in '<>:"/\\|?*' or unicodedata.category(c).startswith("C") else c for c in title)
    title = " ".join(title.split()).strip(" .")
    while len(title.encode()) > 200:                        # (of the 255 bytes a name can have)
        title = title[:-1]
    return (title.strip() or "book") + ".pdf"


def _there(home: Path) -> Optional[Book]:
    copy = next(iter(sorted(home.glob("*.pdf"))), None) if home.is_dir() else None
    return about(str(copy)) or Book(str(copy)) if copy else None


def _convert(epub: str, work: Path, cancel: Optional[threading.Event], seconds: float) -> dict:
    report = work / "report.json"
    # -I: nothing in the folder of the book or of the app can stand in for a module of Python
    process = subprocess.Popen([sys.executable, "-I", str(_CONVERTER), os.path.abspath(epub), str(work / "copy.pdf"), str(report)], cwd=work,
                               stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        end = time.monotonic() + seconds
        while process.poll() is None:
            if cancel is not None and cancel.is_set():
                raise Cancelled()
            if time.monotonic() > end:
                raise BookError(f"Preparing this book took longer than {seconds:.0f} seconds, so it was stopped.")
            time.sleep(0.05)
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()
    try:
        found = json.loads(report.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        found = {}
    if "refused" in found:
        raise BookError(found["refused"])
    if process.returncode or "pages" not in found or not (work / "copy.pdf").is_file():
        raise BookError("This book could not be converted. It may be damaged.")
    return found


def delete_copy(copy: str) -> None:
    """Remove the copy of a book and what is noted with it; never another file."""
    if about(copy) is None:
        raise ValueError(f"{copy} is not the copy of a book.")
    home = Path(copy).parent
    Path(copy).unlink(missing_ok=True)
    (home / ABOUT).unlink(missing_ok=True)
    try:
        home.rmdir()
    except OSError:                                         # the reader keeps something of their own there
        pass
