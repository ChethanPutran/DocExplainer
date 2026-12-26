"""The abstract of one paper from arXiv, asked for only when the reader presses the button (docs/design/d23-quick-pass.md). What leaves the computer is its arXiv id."""
from __future__ import annotations

import re
from typing import Optional
from xml.etree import ElementTree

import httpx

from .url_download import DownloadError

_ARXIV, _ATOM = "https://export.arxiv.org/api/query", "{http://www.w3.org/2005/Atom}"


def arxiv_abstract(arxiv_id: str, transport: Optional[httpx.BaseTransport] = None) -> str:
    try:
        with httpx.Client(follow_redirects=True, timeout=20, transport=transport, headers={"User-Agent": "doc-explainer"}) as client:
            response = client.get(_ARXIV, params={"id_list": arxiv_id, "max_results": 1})
        if response.status_code >= 400:
            raise DownloadError(f"arXiv answered {response.status_code} {response.reason_phrase}. Try again in a minute.")
        if re.search(r"<!DOCTYPE|<!ENTITY", response.text, re.I):       # never in its answers
            raise DownloadError("arXiv's answer could not be read.")
        text = ElementTree.fromstring(response.text).findtext(f"{_ATOM}entry/{_ATOM}summary") or ""
    except httpx.HTTPError as e:
        raise DownloadError(f"Could not reach arXiv: {e}") from e
    except ElementTree.ParseError as e:
        raise DownloadError("arXiv's answer could not be read.") from e
    if not text.strip():
        raise DownloadError("arXiv has no abstract for this paper.")
    return " ".join(text.split())
