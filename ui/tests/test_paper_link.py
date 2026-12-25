"""Title, authors and year from a paper's link, against made-up pages."""
import httpx
import pytest

from doc_explainer_ui.gui.utils.paper_link import paper_details
from doc_explainer_ui.gui.utils.url_download import DownloadError

ARXIV = """<html><head><title>[1706.03762] x</title><meta name="citation_title" content="Attention Is All You Need" />
<meta name="citation_author" content="Vaswani, Ashish" /><meta name="citation_author" content="Shazeer, Noam" />
<meta name="citation_date" content="2017/06/12" /></head></html>"""
ACL = """<meta content="BERT: Pre-training &amp; more" name=citation_title><meta content="Jacob Devlin" name=citation_author>
<meta content="2019/6" name=citation_publication_date><meta content="10.18653/v1/N19-1423" name=citation_doi>"""


def site(body, kind="text/html", status=200):
    asked = []

    def answer(request):
        asked.append(request)
        return httpx.Response(status, content=body, headers={"content-type": kind})
    return httpx.MockTransport(answer), asked


@pytest.mark.parametrize("link", ["1706.03762", "arXiv:1706.03762v5", "https://arxiv.org/pdf/1706.03762v5", "arxiv.org/abs/1706.03762",
                                  "https://doi.org/10.48550/arXiv.1706.03762"])
def test_every_form_of_an_arxiv_link_gives_the_same_paper(link):
    transport, asked = site(ARXIV)
    assert paper_details(link, transport) == {"title": "Attention Is All You Need", "authors": "Ashish Vaswani, Noam Shazeer", "year": 2017,
                                              "arxiv_id": "1706.03762", "doi": "", "url": "https://arxiv.org/abs/1706.03762"}
    assert [str(r.url) for r in asked] == ["https://arxiv.org/abs/1706.03762"]


def test_the_file_of_a_known_site_leads_to_its_page():
    transport, asked = site(ACL)
    found = paper_details("https://aclanthology.org/N19-1423.pdf", transport)
    assert (found["title"], found["authors"], found["year"], found["doi"]) == ("BERT: Pre-training & more", "Jacob Devlin", 2019, "10.18653/v1/N19-1423")
    paper_details("https://openreview.net/pdf?id=abc", transport)
    assert [str(r.url) for r in asked] == ["https://aclanthology.org/N19-1423/", "https://openreview.net/forum?id=abc"]


def test_a_doi_is_answered_by_its_registry():
    transport, asked = site('{"title": "Deep learning", "author": [{"given": "Yann", "family": "LeCun"}], "issued": {"date-parts": [[2015, 5]]}}',
                            "application/vnd.citationstyles.csl+json")
    found = paper_details("10.1038/nature14539", transport)
    assert found == {"title": "Deep learning", "authors": "Yann LeCun", "year": 2015, "arxiv_id": "", "doi": "10.1038/nature14539",
                     "url": "https://doi.org/10.1038/nature14539"}
    assert "json" in asked[0].headers["accept"]


@pytest.mark.parametrize("link, asks, doi", [
    ("https://doi.org/10.1000/xyz?utm_source=mail", "https://doi.org/10.1000/xyz", "10.1000/xyz"),
    ("https://doi.org/10.1000/a%23b", "https://doi.org/10.1000/a%23b", "10.1000/a#b")])
def test_what_belongs_to_the_link_and_what_to_the_doi(link, asks, doi):
    transport, asked = site('{"title": "T"}', "application/json")
    assert paper_details(link, transport)["doi"] == doi and str(asked[0].url) == asks


@pytest.mark.parametrize("body, status, words", [(b"%PDF-1.7", 200, "PDF itself"), (b"<html></html>", 200, "does not say which paper"),
                                                 (b"", 403, "answered 403")])
def test_what_cannot_be_read_is_explained(body, status, words):
    with pytest.raises(DownloadError, match=words):
        paper_details("https://site.example/paper", site(body, status=status)[0])
    with pytest.raises(DownloadError, match="Enter a web link"):
        paper_details("not a link")
