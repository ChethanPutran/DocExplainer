"""What a paper's link says about it: title, authors, year, arXiv id, DOI.

Only the address the reader gave is asked, as when it is opened. Paper sites (arXiv, ACL Anthology, PMLR, most publishers) put these
facts into ``citation_...`` tags for search engines; doi.org answers with the same facts as JSON.
"""
from __future__ import annotations

import json
import re
from html.parser import HTMLParser
from typing import Dict, List, Optional
from urllib.parse import parse_qs, quote, unquote, urlsplit

import httpx

from .url_download import DownloadError, normalize_url

_DOI = re.compile(r"(?:doi:\s*|(?:https?://)?(?:dx\.)?doi\.org/)?(10\.\d{4,9}/\S+)", re.I)
_ARXIV_DOI = re.compile(r"10\.48550/arxiv\.(.+)", re.I)
_CSL = "application/vnd.citationstyles.csl+json"
_MOST = 4 * 1024 * 1024                     # the tags are at the top of a page; this only stops endless answers
_TITLE, _AUTHORS = 500, 2000                # what the service accepts


class _Tags(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.found: Dict[str, List[str]] = {}

    def handle_starttag(self, tag, attrs) -> None:
        if tag == "meta":
            given = {k: v or "" for k, v in attrs}
            name, value = (given.get("name") or given.get("property") or "").lower(), " ".join(given.get("content", "").split())
            if name and value:
                self.found.setdefault(name, []).append(value)

    def first(self, *names: str) -> str:
        return next((self.found[n][0] for n in names if n in self.found), "")


def doi_of(text: str) -> str:
    """The DOI that ``text`` is, bare or as a link to doi.org; empty when it is something else."""
    text = (text or "").strip()
    found = _DOI.fullmatch(text)
    if not found:
        return ""
    if "doi.org/" in text.lower().split("10.", 1)[0]:       # in a link, "?" and "#" end the DOI, unless they are written as %3F and %23
        return unquote(re.split(r"[?#]", found.group(1))[0])
    return found.group(1)


def doi_link(doi: str) -> str:
    return "https://doi.org/" + quote(doi, safe="/:;().,<>")


def file_link(url: str) -> str:
    """Where the paper itself is, for a link that ``paper_details`` gave; empty when it leads only to a page about the paper."""
    parts = urlsplit(url)
    if parts.hostname in ("doi.org", "dx.doi.org"):
        return ""
    if parts.hostname == "aclanthology.org" and re.fullmatch(r"/[^/]+/", parts.path):
        return url.rstrip("/") + ".pdf"
    if parts.hostname == "openreview.net" and parts.path == "/forum":
        return url.replace("/forum", "/pdf", 1)
    return url


def _address(text: str) -> str:
    """The page that describes the paper, when the link is to its file."""
    text = (text or "").strip().strip("<>")
    doi = doi_of(text)
    if doi:
        arxiv = _ARXIV_DOI.fullmatch(doi)
        if not arxiv:
            return doi_link(doi)
        text = arxiv.group(1)
    url = normalize_url(text)
    parts = urlsplit(url)
    if parts.hostname == "arxiv.org" and parts.path.startswith("/pdf/"):
        return "https://arxiv.org/abs/" + re.sub(r"v\d+$", "", parts.path.removeprefix("/pdf/"))
    if parts.hostname == "openreview.net" and parts.path == "/pdf" and parse_qs(parts.query).get("id"):
        return f"https://openreview.net/forum?id={parse_qs(parts.query)['id'][0]}"
    if parts.hostname == "aclanthology.org" and parts.path.endswith(".pdf"):
        return url.removesuffix(".pdf") + "/"
    return url


def _authors(people: List[str]) -> str:
    """"Vaswani, Ashish" and "Ashish Vaswani" both become the second form."""
    shown = [" ".join(reversed([part.strip() for part in p.split(",", 1)])).strip() for p in people if p.strip()]
    text = ", ".join(shown)
    return text if len(text) <= _AUTHORS else text[:_AUTHORS - 20].rsplit(",", 1)[0] + " and others"


def _details(url: str, title: str, people: List[str], date: str, doi: str) -> dict:
    year = re.search(r"\b(?:1[5-9]|20)\d\d\b", date)
    arxiv = urlsplit(url).path.removeprefix("/abs/") if url.startswith("https://arxiv.org/abs/") else ""
    known = _DOI.fullmatch(doi.strip())
    return {"title": " ".join(title.split())[:_TITLE], "authors": _authors(people), "year": int(year.group()) if year else 0, "arxiv_id": arxiv,
            "doi": known.group(1) if known else "", "url": url}


def _from_json(url: str, data: dict) -> dict:
    title = data.get("title") or ""
    people = [" ".join(v for v in (a.get("given"), a.get("family")) if v) or a.get("literal") or a.get("name") or "" for a in data.get("author") or []]
    dates = (data.get("issued") or {}).get("date-parts") or [[]]
    return _details(url, title if isinstance(title, str) else " ".join(title[:1]), people, str((dates[0] or [""])[0]), doi_of(url))


def _from_page(url: str, page: str) -> dict:
    tags = _Tags()
    tags.feed(page)
    people = [p for v in tags.found.get("citation_author") or tags.found.get("citation_authors") or tags.found.get("dc.creator") or [] for p in v.split(";")]
    return _details(url, tags.first("citation_title", "dc.title", "og:title"), people,
                    tags.first("citation_publication_date", "citation_date", "citation_online_date", "citation_year", "dc.date"), tags.first("citation_doi"))


def paper_details(link: str, transport: Optional[httpx.BaseTransport] = None) -> dict:
    """``{title, authors, year, arxiv_id, doi, url}``; what the site does not say is empty. Raises ``DownloadError``, ready to be shown."""
    url = _address(link)
    by_doi = url.startswith("https://doi.org/")
    try:
        with httpx.Client(follow_redirects=True, timeout=20, transport=transport,
                          headers={"User-Agent": "doc-explainer", **({"Accept": _CSL} if by_doi else {})}) as client, client.stream("GET", url) as response:
            if response.status_code >= 400:
                raise DownloadError(f"The site answered {response.status_code} {response.reason_phrase}. Fill in the title yourself.")
            body = b""
            for chunk in response.iter_bytes():
                body += chunk
                if body.startswith(b"%PDF"):
                    raise DownloadError("This link is the PDF itself, which does not say who wrote it. Paste the link of the paper's page instead.")
                if len(body) > _MOST:
                    break
            if by_doi and "json" in response.headers.get("content-type", ""):
                found = _from_json(url, json.loads(body))
            else:
                found = _from_page(url, body.decode(response.charset_encoding or "utf-8", errors="replace"))
    except httpx.HTTPError as e:
        raise DownloadError(f"Could not reach the site: {e}") from e
    except (ValueError, LookupError) as e:
        raise DownloadError("The site's answer could not be read. Fill in the title yourself.") from e
    if not found["title"]:
        raise DownloadError("The page does not say which paper it is. Fill in the title yourself.")
    return found
