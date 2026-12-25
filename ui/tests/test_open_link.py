"""Opening a document from a web link: what is fetched, how it is named, and what is refused."""
from pathlib import Path

import httpx
import pytest

from doc_explainer_ui.gui.utils.url_download import DownloadError, download, normalize_url


def serve(body=b"%PDF-1.7 x", status=200, **headers):
    seen = []

    def handler(request):
        seen.append(str(request.url))
        return httpx.Response(status, content=body, headers={k.replace("_", "-"): v for k, v in headers.items()})

    return httpx.MockTransport(handler), seen


@pytest.mark.parametrize("typed", [
    "1706.03762", "arXiv:1706.03762", "https://arxiv.org/abs/1706.03762", "arxiv.org/abs/1706.03762",
    "http://www.arxiv.org/pdf/1706.03762.pdf", "https://arxiv.org/html/1706.03762",
])
def test_every_way_of_naming_an_arxiv_paper_gives_its_pdf(typed):
    assert normalize_url(typed) == "https://arxiv.org/pdf/1706.03762"


@pytest.mark.parametrize("typed", ["", "notes", "file:///etc/passwd", "ftp://host/a.pdf", "/home/me/a.pdf"])
def test_what_is_not_a_web_link_is_refused(typed):
    with pytest.raises(DownloadError):
        normalize_url(typed)


def test_a_paper_is_saved_once_under_a_readable_name(tmp_path):
    transport, seen = serve(content_type="application/pdf")
    path = download("1706.03762v7", tmp_path, 1, transport=transport)
    assert path.endswith("arxiv_1706.03762v7.pdf")
    assert download("https://arxiv.org/abs/1706.03762v7", tmp_path, 1, transport=transport) == path
    assert len(seen) == 1


@pytest.mark.parametrize("url,headers,body,name", [
    ("https://x.org/get?id=3", {"content_type": "application/octet-stream"}, b"%PDF-1.4", "get.pdf"),
    ("https://x.org/post", {"content_type": "text/html; charset=utf-8"}, b"<html></html>", "post.html"),
    ("https://x.org/README.md", {"content_type": "text/plain"}, b"# hi", "README.md"),
    ("https://x.org/d", {"content_disposition": 'attachment; filename="../../Deck.pptx"'}, b"PK", "_.._Deck.pptx"),
])
def test_the_type_decides_the_extension_and_the_name_stays_inside_the_folder(tmp_path, url, headers, body, name):
    path = download(url, tmp_path, 1, transport=serve(body, **headers)[0])
    assert path.endswith(name)
    assert tmp_path in Path(path).resolve().parents


@pytest.mark.parametrize("kwargs", [
    {"status": 404}, {"body": b"\x89PNG", "content_type": "image/png"}, {"body": b"%PDF" + b"0" * (2 << 20)},
    {"body": b""},
])
def test_a_failed_download_leaves_no_file_behind(tmp_path, kwargs):
    with pytest.raises(DownloadError):
        download("https://x.org/a.pdf", tmp_path, 1, transport=serve(**kwargs)[0])
    assert not [p for p in tmp_path.rglob("*") if p.is_file()]


PAGE = ("<html><head><title>Errors | Docs</title><script>x()</script></head><body><nav>MENU</nav>"
        "<div role=main><p>" + "Exceptions are raised. " * 20 + "</p><a href='../ref.html'>ref</a>"
        "<img src='fig.png' alt='flow'><img src='gone.png' alt='lost'></div><footer>FOOT</footer></body></html>")


def site(page):
    def handler(request):
        if request.url.path.endswith("fig.png"):
            return httpx.Response(200, content=b"\x89PNG", headers={"content-type": "image/png"})
        if request.url.path.endswith("gone.png"):
            return httpx.Response(404)
        return httpx.Response(200, content=page.encode(), headers={"content-type": "text/html; charset=utf-8"})

    return httpx.MockTransport(handler)


def test_a_documentation_page_keeps_its_text_and_pictures_and_loses_the_menus(tmp_path):
    path = Path(download("https://docs.x.org/3/tutorial/errors.html", tmp_path, 1, transport=site(PAGE)))
    saved = path.read_text(encoding="utf-8")
    assert path.name == "Errors   Docs.html" and "Exceptions are raised" in saved
    assert "MENU" not in saved and "FOOT" not in saved and "x()" not in saved
    assert 'href="https://docs.x.org/3/ref.html"' in saved
    assert 'src="images/0.png"' in saved and (path.parent / "images" / "0.png").exists()
    assert "[image: lost]" in saved


def test_a_page_that_needs_javascript_says_so(tmp_path):
    with pytest.raises(DownloadError, match="JavaScript"):
        download("https://x.org/app", tmp_path, 1, transport=site("<html><body><div id=root></div><script></script></body></html>"))


def test_a_wikipedia_article_loses_citations_and_link_lists(tmp_path):
    article = ("<html><head><title>T - Wikipedia</title></head><body><main><div class=mw-parser-output><p>"
               + "A transformer is a model. " * 20 + "<sup class=reference>[1]</sup></p>"
               "<div class='mw-heading mw-heading2'><h2>See also</h2></div><ul><li>OTHER</li></ul>"
               "<div class='mw-heading mw-heading2'><h2>History</h2></div><p>KEPT</p>"
               "<div class='mw-heading mw-heading2'><h2>External links</h2></div><ul><li>LINKS</li></ul></div></main></body></html>")
    saved = Path(download("https://en.wikipedia.org/wiki/T", tmp_path, 1, transport=site(article))).read_text()
    assert "KEPT" in saved and not any(x in saved for x in ("[1]", "OTHER", "LINKS", "See also"))


def test_a_redirecting_page_is_followed(tmp_path):
    def handler(request):
        page = PAGE if "/2.0/" in request.url.path else '<meta http-equiv="refresh" content="0; url=../2.0/a.html">'
        return httpx.Response(200, content=page.encode(), headers={"content-type": "text/html"})

    saved = download("https://x.org/stable/a.html", tmp_path, 1, transport=httpx.MockTransport(handler))
    assert "Exceptions are raised" in Path(saved).read_text()
