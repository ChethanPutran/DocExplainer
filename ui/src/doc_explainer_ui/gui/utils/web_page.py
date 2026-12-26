"""Turn a downloaded web page (e.g. a documentation page) into a readable, self-contained document.

This is what the tutor reads; the reader sees the live page (``WebViewer``), or this copy without a connection. Menus,
sidebars and footers are dropped so they are not explained, links are made absolute, and the pictures are saved next to it.
"""
from __future__ import annotations

import html
import re
import threading
from pathlib import Path
from typing import Optional, Tuple
from urllib.parse import urljoin, urlsplit

import httpx
from bs4 import BeautifulSoup
from PySide6.QtGui import QImage

from .background import Cancelled

MAX_IMAGES, MAX_IMAGE_BYTES, MAX_IMAGE_WIDTH = 150, 5 * 1024 * 1024, 700
_IMAGE_TYPES = {"image/png": ".png", "image/jpeg": ".jpg", "image/gif": ".gif", "image/svg+xml": ".svg",
                "image/webp": ".webp"}
_CHROME = ("script, style, noscript, template, iframe, form, button, nav, aside, header > nav, body > header, "
           "body > footer, [role=navigation], [role=search], [role=banner], [role=contentinfo], [aria-hidden=true], "
           ".headerlink, .sidebar, .sphinxsidebar, .related, .breadcrumbs, .toc-drawer, "
           # Wikipedia / MediaWiki: edit links, citation marks and lists, navigation boxes
           ".mw-editsection, sup.reference, .reflist, .refbegin, ol.references, .navbox, .navbox-styles, .metadata, "
           ".noprint, .mw-jump-link, .catlinks, .shortdescription, #toc, .toc")
_END_SECTIONS = {"notes", "references", "citations", "further reading", "external links", "see also"}


class UnreadablePage(Exception):
    pass


def clean_page(raw: bytes, url: str, folder: Path, client: httpx.Client, encoding: Optional[str] = None,
               cancel: Optional[threading.Event] = None) -> Tuple[str, str]:
    """Return ``(title, html)`` for the page at ``url``; its pictures are written to ``folder/images``."""
    soup = BeautifulSoup(raw, "html.parser", from_encoding=encoding)
    title = " ".join(soup.title.get_text().split()) if soup.title else ""
    scripted = soup.find("script") is not None
    for tag in soup.select(_CHROME):
        tag.decompose()
    if soup.select_one(".mw-parser-output"):
        _drop_end_sections(soup)
    # the part of the page that is the article, when the page says which it is
    found = soup.select("main, [role=main], article")
    body = max(found, key=lambda t: len(t.get_text()), default=None)
    if body is None or len(body.get_text(strip=True)) < 200:
        body = soup.body or soup
    if scripted and len(body.get_text(strip=True)) < 200:
        raise UnreadablePage("This page has no readable text: it is probably built by JavaScript in the browser. "
                             "Save it as a PDF from your browser and open that file.")

    for link in body.find_all("a", href=True):
        if not link["href"].startswith("#"):
            link["href"] = urljoin(url, link["href"])
    _save_images(body, url, folder, client, cancel)

    if body.find("h1") is None and title:
        heading = soup.new_tag("h1")
        heading.string = title
        body.insert(0, heading)
    inner = body.decode_contents()
    return title, (f'<!DOCTYPE html>\n<html><head><meta charset="utf-8"><title>{html.escape(title)}</title></head>\n'
                   f"<body>\n{inner}\n</body></html>\n")


def _drop_end_sections(soup) -> None:
    """An encyclopedia article ends in link lists: not something to read or to be quizzed on."""
    for heading in soup.find_all("h2"):
        if heading.get_text(strip=True).lower() not in _END_SECTIONS:
            continue
        start = heading.parent if "mw-heading" in (heading.parent.get("class") or []) else heading
        for node in list(start.next_siblings):
            if getattr(node, "name", None) == "h2" or "mw-heading2" in (getattr(node, "get", lambda *_: None)("class") or []):
                break
            node.extract()
        start.decompose()


def meta_redirect(raw: bytes, url: str) -> Optional[str]:
    """Where a "Redirecting..." page sends the browser (documentation sites use these for "latest" links)."""
    if len(raw) > 20_000:                            # a real page with a refresh timer is not a redirect
        return None
    for meta in BeautifulSoup(raw, "html.parser").find_all("meta"):
        if str(meta.get("http-equiv", "")).lower() == "refresh":
            match = re.match(r"\s*0\s*;\s*url\s*=\s*['\"]?([^'\"]+)", str(meta.get("content", "")), re.IGNORECASE)
            if match:
                return urljoin(url, match.group(1).strip())
    return None


def _save_images(body, url: str, folder: Path, client: httpx.Client, cancel: Optional[threading.Event]) -> None:
    saved: dict = {}
    for img in body.find_all("img"):
        if cancel is not None and cancel.is_set():
            raise Cancelled()
        source = urljoin(url, img.get("data-src") or img.get("src") or "")
        if source not in saved and len(saved) < MAX_IMAGES:
            saved[source] = _fetch_image(source, folder, len(saved), client)
        local = saved.get(source)
        if not local:
            img.replace_with(f"[image: {img.get('alt') or 'not available'}]")
            continue
        img["src"] = local
        width = QImage(str(folder / local)).width()
        if width > MAX_IMAGE_WIDTH:                  # the viewer has no CSS max-width
            img["width"] = str(MAX_IMAGE_WIDTH)
            img.attrs.pop("height", None)


def _fetch_image(source: str, folder: Path, number: int, client: httpx.Client) -> Optional[str]:
    """A picture that cannot be had is left out; it never stops the page from opening."""
    if urlsplit(source).scheme not in ("http", "https"):
        return None
    try:
        with client.stream("GET", source) as response:
            ext = _IMAGE_TYPES.get(response.headers.get("content-type", "").split(";")[0].strip().lower())
            if response.status_code >= 400 or not ext:
                return None
            data = bytearray()
            for chunk in response.iter_bytes():
                data += chunk
                if len(data) > MAX_IMAGE_BYTES:
                    return None
        (folder / "images").mkdir(exist_ok=True)
        (folder / "images" / f"{number}{ext}").write_bytes(bytes(data))
        return f"images/{number}{ext}"
    except (httpx.HTTPError, OSError):
        return None


def safe_title(title: str) -> str:
    """A page title as a file name (it is what the tab and the Library show)."""
    return re.sub(r"[^\w.()\- ]+", " ", title).strip(" .")[:80].strip()
