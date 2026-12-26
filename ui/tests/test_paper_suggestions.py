"""Prerequisite and follow-up papers from the citation indexes, against made-up answers in their format."""
import httpx
import pytest

from doc_explainer_ui.gui.utils.paper_suggestions import FOLLOW_UPS, PREREQUISITES, known_as, suggest
from doc_explainer_ui.gui.utils.url_download import DownloadError

PAPER = {"id": "p", "title": "Mamba: a model", "authors": "Secret Reader Note", "arxiv_id": "2312.00752", "doi": "", "doc_id": "d-private"}


def scholar(title, arxiv="", doi="", cited=1, key=False, inside="citedPaper"):
    ids = {k: v for k, v in (("ArXiv", arxiv), ("DOI", doi)) if v}
    return {"isInfluential": key, inside: {"title": title, "authors": [{"name": "Ann Lee"}, {"name": None}], "year": 2020, "externalIds": ids, "citationCount": cited}}


def alex(title, doi=None, arxiv=None, cited=1):
    return {"title": title, "doi": doi, "ids": {"arxiv": arxiv} if arxiv else {}, "publication_year": 2021, "cited_by_count": cited,
            "authorships": [{"author": {"display_name": "Bo Chen"}}]}


class Indexes:
    """Answers by host and path; a list is used up one answer at a time."""

    def __init__(self, answers):
        self.answers, self.asked, self.waits = answers, [], []

    def __call__(self, request):
        self.asked.append(request)
        for part, answer in self.answers.items():
            if part in str(request.url):
                if isinstance(answer, list):
                    answer = answer.pop(0)
                if isinstance(answer, Exception):
                    raise answer
                return httpx.Response(answer) if isinstance(answer, int) else httpx.Response(200, json=answer)
        return httpx.Response(404, json={"error": "Not Found"})

    def suggest(self, kind, paper=PAPER):
        return suggest(paper, kind, httpx.MockTransport(self), self.waits.append)


def titles(answer):
    return [p["title"] for p in answer[1]]


def test_prerequisites_are_the_references_with_the_influential_ones_first():
    web = Indexes({"ARXIV:2312.00752/references": {"data": [
        scholar("Famous", cited=900), scholar("Leaned on", "2111.00396", "10.48550/arXiv.2111.00396", 5, True), scholar("Famous", cited=900),
        scholar(None), scholar("MAMBA, a model", "2312.00752")]}})
    source, found = web.suggest(PREREQUISITES)
    assert source == "Semantic Scholar" and [f["title"] for f in found] == ["Leaned on", "Famous"]      # once each, not the paper itself
    assert found[0] == {"title": "Leaned on", "authors": "Ann Lee", "year": 2020, "arxiv_id": "2111.00396", "doi": "",
                        "url": "https://arxiv.org/abs/2111.00396", "citations": 5, "key": True}


def test_follow_ups_are_the_most_cited_papers_that_cite_it():
    web = Indexes({"works/doi": {"id": "https://openalex.org/W1"}, "filter=cites%3AW1": {"results": [
        alex("Jamba &amp; <i>more</i>", "https://doi.org/10.1/abc", "https://arxiv.org/abs/2403.19887", 70), alex("Other", "https://doi.org/10.1234/x")]}})
    source, found = web.suggest(FOLLOW_UPS)
    assert source == "OpenAlex" and [(f["title"], f["arxiv_id"], f["doi"], f["url"]) for f in found] == [
        ("Jamba & more", "2403.19887", "", "https://arxiv.org/abs/2403.19887"), ("Other", "", "10.1234/x", "https://doi.org/10.1234/x")]
    assert web.asked[-1].url.params["sort"] == "cited_by_count:desc"


def test_only_the_id_leaves_the_computer():
    web = Indexes({"/references": {"data": [scholar("One")]}})
    web.suggest(PREREQUISITES)
    sent = " ".join(f"{r.url} {dict(r.headers)} {r.content}" for r in web.asked)
    assert "2312.00752" in sent and not any(word in sent for word in ("Mamba", "Secret", "d-private"))


def test_a_busy_index_is_asked_again_and_then_the_other_one():
    web = Indexes({"/references": [429, {"data": [scholar("One")]}]})
    assert titles(web.suggest(PREREQUISITES)) == ["One"] and web.waits == [1.5]
    web = Indexes({"semanticscholar": 429, "works/doi": {"id": "https://openalex.org/W1"}, "filter=cited_by%3AW1": {"results": [alex("Two")]}})
    assert web.suggest(PREREQUISITES)[0] == "OpenAlex" and len(web.waits) == 2


def test_a_paper_without_an_id_is_found_by_exactly_its_title():
    paper = {**PAPER, "arxiv_id": ""}
    web = Indexes({"search/match": {"data": [{"paperId": "s1", "title": "Mamba - A Model"}]}, "/s1/references": {"data": [scholar("One")]}})
    assert titles(web.suggest(PREREQUISITES, paper)) == ["One"]
    other = Indexes({"search/match": {"data": [{"paperId": "s2", "title": "Mamba: another model"}]}, "/s2/references": {"data": [scholar("Wrong")]},
                     "title.search": {"results": [{"id": "https://openalex.org/W9", "title": "Mamba snakes"}]}})
    with pytest.raises(DownloadError, match="Semantic Scholar does not know this paper; OpenAlex does not know this paper.*adding its link"):
        other.suggest(PREREQUISITES, paper)


@pytest.mark.parametrize("answer, said", [(500, "answered 500"), (httpx.ConnectError("no network"), "could not be reached"),
                                          ({"data": None}, "lists no references"), ({"data": ["?"]}, "could not be read")])
def test_no_answer_is_explained_and_never_looks_like_an_empty_list(answer, said):
    with pytest.raises(DownloadError, match=f"Semantic Scholar .*{said}"):
        Indexes({"semanticscholar": answer}).suggest(PREREQUISITES)


def test_a_paper_of_the_list_is_recognised_like_the_service_does():
    mine = [{"id": "a", "title": "Same title", "arxiv_id": "1111.11111", "doi": ""}, {"id": "b", "title": "B", "arxiv_id": "", "doi": "10.1234/ABC"}]
    def look(**f): return (known_as({"title": "", "arxiv_id": "", "doi": "", **f}, mine) or {}).get("id")      # noqa: E704
    assert (look(arxiv_id="1111.11111"), look(doi="10.1234/abc"), look(title="same  Title!")) == ("a", "b", "a")
    assert look(title="Same title", arxiv_id="2222.22222") is None                       # another paper with that name
