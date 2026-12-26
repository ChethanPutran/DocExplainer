"""Fetch a document from a link into a local file, which the app then opens like any other.

The file is kept (one folder per link), so Recent and the Library can reopen it, and opening the same link again gives
the same document, with its chats and progress, without downloading it twice.
"""
from __future__ import annotations

import hashlib
import os
import re
import tempfile
import threading
from email.message import Message
from pathlib import Path
from typing import Callable, Optional
from urllib.parse import unquote, urlsplit

import httpx

from .background import Cancelled
from .web_page import UnreadablePage, clean_page, meta_redirect, safe_title

SUPPORTED = (".pdf", ".txt", ".md", ".markdown", ".html", ".htm", ".docx", ".pptx", ".epub")
_BY_TYPE = {
    "application/pdf": ".pdf",
    "text/html": ".html",
    "application/xhtml+xml": ".html",
    "text/plain": ".txt",
    "text/markdown": ".md",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document": ".docx",
    "application/vnd.openxmlformats-officedocument.presentationml.presentation": ".pptx",
    "application/epub+zip": ".epub",
}
_ARXIV_ID = r"(?:\d{4}\.\d{4,5}|[a-z-]+(?:\.[A-Z]{2})?/\d{7})(?:v\d+)?"


SOURCE = "source.url"              # next to a saved web page: the address it came from


def source_of(path: str) -> Optional[str]:
    """The address of a saved web page; None for the reader's own files."""
    try:
        return (Path(path).parent / SOURCE).read_text(encoding="utf-8").strip() or None
    except (OSError, UnicodeDecodeError):
        return None


class DownloadError(Exception):
    """A message that can be shown to the reader as it is."""


def normalize_url(text: str) -> str:
    """What the reader typed -> the address of the document itself.

    An arXiv id, or any arXiv page about a paper (abs, html, pdf), becomes that paper's PDF.
    """
    text = (text or "").strip().strip("<>")
    bare = re.fullmatch(rf"(?:arxiv:\s*)?({_ARXIV_ID})", text, re.IGNORECASE)
    if bare:
        return f"https://arxiv.org/pdf/{bare.group(1)}"
    if "://" not in text:
        if not re.match(r"[\w-]+(\.[\w-]+)+(:\d+)?/", text):
            raise DownloadError("Enter a web link (https://...) or an arXiv id such as 1706.03762.")
        text = "https://" + text
    parts = urlsplit(text)
    if parts.scheme.lower() not in ("http", "https") or not parts.hostname:
        raise DownloadError("Only http and https links can be opened.")
    if parts.hostname in ("arxiv.org", "www.arxiv.org", "export.arxiv.org"):
        paper = re.fullmatch(rf"/(?:abs|pdf|html)/({_ARXIV_ID})(?:\.pdf)?/?", parts.path)
        if paper:
            return f"https://arxiv.org/pdf/{paper.group(1)}"
    return text


def _file_name(url: str, response: httpx.Response, first: bytes) -> str:
    header = Message()
    header["content-disposition"] = response.headers.get("content-disposition", "")
    final = urlsplit(str(response.url))
    name = header.get_filename() or unquote(final.path.rstrip("/").rsplit("/", 1)[-1])
    name = re.sub(r"[^\w.()\- ]+", "_", name).strip(" .")[-120:]
    stem, ext = os.path.splitext(name)

    kind = response.headers.get("content-type", "").split(";")[0].strip().lower()
    if first.startswith(b"%PDF"):
        wanted = ".pdf"
    elif kind == "text/plain" and ext.lower() in SUPPORTED:
        wanted = ext.lower()                        # e.g. a raw .md file served as plain text
    else:
        wanted = _BY_TYPE.get(kind, "")
        if not wanted and kind in ("", "application/octet-stream") and ext.lower() in SUPPORTED:
            wanted = ext.lower()                    # the server does not say what it is: trust the name
    if not wanted:
        raise DownloadError(f"This link is not a document the app can open (it is {kind or 'of an unknown type'}).")

    if urlsplit(url).hostname == "arxiv.org" and "/pdf/" in url:
        return "arxiv_" + url.split("/pdf/", 1)[1].replace("/", "_") + wanted
    if ext.lower() != wanted:                       # keep "paper.v2" whole: that "extension" is part of the name
        stem = name
    return (stem or final.hostname or "document") + wanted


def download(text: str, folder: Path, max_mb: int, progress: Optional[Callable[[str], None]] = None,
             cancel: Optional[threading.Event] = None, transport: Optional[httpx.BaseTransport] = None,
             redirects: int = 3) -> str:
    """Return the path of the local copy of the document at ``text``."""
    url = normalize_url(text)
    target = Path(folder).expanduser() / hashlib.sha256(url.encode()).hexdigest()[:16]
    if target.is_dir():
        for file in sorted(target.iterdir()):
            if file.suffix.lower() in SUPPORTED:
                if file.suffix.lower() == ".html" and not (target / SOURCE).exists():       # saved by an earlier version
                    (target / SOURCE).write_text(url, encoding="utf-8")
                return str(file)

    limit = max_mb * 1024 * 1024
    too_big = DownloadError(f"The file is larger than {max_mb} MB.")
    part = None
    try:
        with httpx.Client(follow_redirects=True, timeout=30, transport=transport,
                          headers={"User-Agent": "doc-explainer"}) as client, client.stream("GET", url) as response:
            if response.status_code >= 400:
                raise DownloadError(f"The site answered {response.status_code} {response.reason_phrase} for {url}")
            total = int(response.headers.get("content-length") or 0)
            if total > limit:
                raise too_big
            target.mkdir(parents=True, exist_ok=True)
            name, size, shown = None, 0, -1
            with tempfile.NamedTemporaryFile(dir=target, suffix=".part", delete=False) as out:
                part = Path(out.name)
                for chunk in response.iter_bytes(64 * 1024):
                    if cancel is not None and cancel.is_set():
                        raise Cancelled()
                    name = name or _file_name(url, response, chunk)
                    size += len(chunk)
                    if size > limit:
                        raise too_big
                    out.write(chunk)
                    step = size // (512 * 1024)
                    if progress and step != shown:
                        shown = step
                        progress(f"Downloading... {size / 1048576:.1f} MB")
            if not size:
                raise DownloadError("The link returned an empty file.")
            if name.lower().endswith((".html", ".htm")):
                if progress:
                    progress("Preparing the page...")
                onward = meta_redirect(part.read_bytes(), str(response.url))
                if onward:
                    if not redirects:
                        raise DownloadError("The page keeps redirecting.")
                    return download(onward, folder, max_mb, progress, cancel, transport, redirects - 1)
                title, page = clean_page(part.read_bytes(), str(response.url), target, client,
                                         response.charset_encoding, cancel)
                part.write_text(page, encoding="utf-8")
                (target / SOURCE).write_text(str(response.url), encoding="utf-8")
                name = (safe_title(title) or os.path.splitext(name)[0]) + ".html"
        final = target / name
        part.replace(final)                         # only a complete download gets a document's name
        return str(final)
    except UnreadablePage as e:
        raise DownloadError(str(e)) from e
    except httpx.HTTPError as e:
        raise DownloadError(f"Could not download {url}: {e}") from e
    except OSError as e:
        raise DownloadError(f"Could not save the download: {e}") from e
    finally:
        if part is not None:
            part.unlink(missing_ok=True)
