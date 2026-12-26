"""BibTeX in and out (docs/design/d16-literature-review.md, section 5)."""
import time

import pytest

from doc_explainer.core.common import latex
from doc_explainer.core.research import References, ResearchError, ResearchService, SqliteResearchStore, bibtex
from test_sdk_contract import PROTOCOLS, _close_services, make_app, sdk, sync_client  # noqa: F401 (the fixture closes the services)

ZOTERO = r"""
@misc{vaswani_attention_2023,
	title = {Attention {Is} {All} {You} {Need}},
	url = {http://arxiv.org/abs/1706.03762},
	doi = {10.48550/arXiv.1706.03762},
	abstract = {We use 100\% attention, with nested {braces {here}} and a comma, too.},
	urldate = {2026-01-05},
	publisher = {arXiv},
	author = {Vaswani, Ashish and Shazeer, Noam and Parmar, Niki},
	month = aug,
	year = {2023},
	note = {arXiv:1706.03762 [cs]},
	keywords = {Computer Science - Computation and Language},
	file = {Preprint PDF:/home/somebody/Zotero/storage/X/paper.pdf:application/pdf},
}

@inproceedings{he_deep_2016,
	address = {Las Vegas, NV, USA},
	title = {Deep {Residual} {Learning} for {Image} {Recognition}},
	isbn = {978-1-4673-8851-1},
	doi = {10.1109/CVPR.2016.90},
	booktitle = {2016 {IEEE} {Conference} on {Computer} {Vision} and {Pattern} {Recognition} ({CVPR})},
	author = {He, Kaiming and Zhang, Xiangyu},
	year = {2016},
	pages = {770--778},
}
"""
SCHOLAR = """@article{kingma2014adam,
  title={Adam: A method for stochastic optimization},
  author={Kingma, Diederik P and Ba, Jimmy},
  journal={arXiv preprint arXiv:1412.6980},
  year={2014}
}
"""


@pytest.fixture
def refs(tmp_path):
    return References(ResearchService(SqliteResearchStore(tmp_path / "research.db")))


def states(result):
    return [(e["state"], e["key"]) for e in result["entries"]]


# ----------------------------------------------------------------------------- the format
def test_a_file_goes_through_without_loss():
    entries, problems = bibtex.read(ZOTERO + SCHOLAR)
    assert not problems and [e.type for e in entries] == ["misc", "inproceedings", "article"]
    assert entries[0].fields["abstract"].endswith("nested {braces {here}} and a comma, too.") and len(entries[0].fields) == 12
    again, problems = bibtex.read(bibtex.write(entries))
    assert not problems and [(e.key, e.type, e.fields) for e in again] == [(e.key, e.type, e.fields) for e in entries]
    assert "month = aug," in bibtex.write(entries)


def test_what_the_app_keeps_of_an_entry():
    first, second, third = (bibtex.paper_of(e) for e in bibtex.read(ZOTERO + SCHOLAR)[0])
    assert first == {"title": "Attention Is All You Need", "authors": "Ashish Vaswani, Noam Shazeer, Niki Parmar", "year": 2023, "arxiv_id": "1706.03762",
                     "doi": "10.48550/arXiv.1706.03762", "url": "http://arxiv.org/abs/1706.03762"}
    assert (second["doi"], second["arxiv_id"], second["url"]) == ("10.1109/CVPR.2016.90", "", "") and third["arxiv_id"] == "1412.6980"


@pytest.mark.parametrize("text,fields", [
    ('@article{a, title = "Quoted {"}with{"} braces", year = 2001}', {"title": 'Quoted {"}with{"} braces', "year": "2001"}),
    ('@string{nips = "Advances in " # {NIPS}}\n@misc{a, booktitle = nips # " 30"}', {"booktitle": "Advances in NIPS 30"}),
    ("@Article ( a , Title = {In brackets (yes)} )", {"title": "In brackets (yes)"}),
    ("@comment{jabref {x}}\n@preamble{\"\\x\"}\nwords, me@home.org\n@misc{a,\n title={T},,\n}", {"title": "T"}),
    ("@misc{a, title={T}, title={U}}", {"title": "T"})])
def test_the_ways_a_value_can_be_written(text, fields):
    entries, problems = bibtex.read(text)
    assert not problems and [(e.key, e.fields) for e in entries] == [("a", fields)]


def test_a_broken_entry_does_not_stop_the_others():
    text = "@misc{a, title={One}}\n\n@misc{b,\n title={Two,\n year={2001}\n}\n@misc{c, title={Three}}\n@misc{d, title={Four} year={1}}\n@misc{e, title=}\n@misc{f, title={Six}"
    entries, problems = bibtex.read(text)
    assert [e.key for e in entries] == ["a", "c"] and [p.line for p in problems] == [3, 8, 9, 10]
    assert "brace" in problems[0].why and "comma" in problems[1].why and "value" in problems[2].why


def test_a_hostile_file_is_read_in_a_moment():
    bomb = '@string{a0 = "xxxxxxxxxx"}\n' + "".join(f"@string{{a{i} = {' # '.join([f'a{i - 1}'] * 10)}}}\n" for i in range(1, 12)) + "@misc{z, title = a11}"
    start = time.monotonic()
    entries, problems = bibtex.read(bomb)
    assert "too long" in problems[0].why and len(entries[0].fields["title"]) < bibtex.MOST_CHARS
    bibtex.read("@misc{a, title={" * 20_000)
    bibtex.read("@misc{a," + "x={y}," * 50_000)
    bibtex.read("{" * 200_000 + "@misc{a, t=" + "{" * 200_000)
    assert time.monotonic() - start < 5


@pytest.mark.parametrize("written,text", [
    (r"G{\"o}del and Erd{\H{o}}s", "Gödel and Erdős"), (r"Poincar\'e, \'{E}lie", "Poincaré, Élie"), (r"{\O}rsted \& {\L}ukasz \ss", "Ørsted & Łukasz ß"),
    (r"\v{S}koda, Fran\c cois, na\"{\i}ve", "Škoda, François, naïve"), (r"\emph{Two} words, $O(n^2)$ -- 50\%", "Two words, $O(n^2)$ – 50%"), ("A~B {BERT}", "A B BERT")])
def test_accents_are_read(written, text):
    assert latex.plain(written) == text


def test_what_is_special_in_latex_comes_back():
    text = r"50% of a_b & #1 costs $5 {x} ~ ^ \ end"
    assert latex.escape(text) == r"50\% of a\_b \& \#1 costs \$5 \{x\} \textasciitilde{} \textasciicircum{} \textbackslash{} end"
    assert latex.plain(latex.escape(text)) == text


@pytest.mark.parametrize("shown,written", [
    ("Ashish Vaswani, Noam Shazeer", "Ashish Vaswani and Noam Shazeer"), ("Ashish Vaswani et al.", "Ashish Vaswani and others"),
    ("Ashish Vaswani, Noam Shazeer and others", "Ashish Vaswani and Noam Shazeer and others"), ("A. Vaswani, N. Shazeer and N. Parmar", "A. Vaswani and N. Shazeer and N. Parmar"),
    ("Vaswani, A., Shazeer, N.", "Vaswani, A. and Shazeer, N."), ("Vaswani, Ashish and Shazeer, Noam", "Vaswani, Ashish and Shazeer, Noam"), ("", None)])
def test_authors_are_written_as_bibtex_wants_them(shown, written):
    paper = {"title": "T", "authors": shown, "year": 0, "arxiv_id": "", "doi": "", "url": ""}
    assert bibtex.fields_of(paper)[1].get("author") == written


# ----------------------------------------------------------------------------- keys
def test_keys_are_made_once_and_never_change(refs):
    research = refs._research
    a = research.add_paper("u", "Attention Is All You Need", authors="Ashish Vaswani, Noam Shazeer", year=2017)["id"]
    first = refs.export("u")
    assert "@misc{vaswani2017attention," in first["text"] and "title = {Attention Is All You Need}" in first["text"]
    b = research.add_paper("u", "Attention for Everybody", authors="Eva Vaswani", year=2017)["id"]
    c = research.add_paper("u", "Über die Größe", authors="Jörg Müller")["id"]
    refs.export("u")
    research.update_paper("u", a, authors="Somebody Else", year=2018, title="Changed")
    keys = {i: e.key for i, e in refs.entries("u", [a, b, c]).items()}
    assert keys == {a: "vaswani2017attention", b: "vaswani2017attentiona", c: "mullerüber".replace("ü", "u")}


def test_an_imported_key_cannot_take_the_place_of_one_given_out(refs):
    mine = refs._research.add_paper("u", "Mine", authors="A B", year=2001)["id"]
    key = refs.entries("u", [mine])[mine].key
    result = refs.load("u", f"@misc{{{key.upper()}, title={{Another}}}}\n@article{{newkey, title={{Mine}}, journal={{J}}}}", dry_run=False)
    assert [e["state"] for e in result["entries"]] == ["new", "known"]
    other = result["entries"][0]["paper_id"]
    entries = refs.entries("u", [mine, other])
    assert entries[mine].key == key and entries[other].key == key.upper() + "a"
    assert entries[mine].type == "article" and entries[mine].fields["journal"] == "J"           # what the file knows more is taken


# ----------------------------------------------------------------------------- in
def test_a_dry_run_changes_nothing_and_a_second_import_adds_nothing(refs):
    looked = refs.load("u", ZOTERO + SCHOLAR + "@misc{x, year={2001}}")
    assert states(looked) == [("new", "vaswani_attention_2023"), ("new", "he_deep_2016"), ("new", "kingma2014adam"), ("unreadable", "x")]
    assert not looked["saved"] and refs._research.papers("u") == [] and refs.store.bibliography("u") == {} and looked["entries"][0]["paper_id"] == ""
    saved = refs.load("u", ZOTERO + SCHOLAR, dry_run=False)
    assert [p["title"] for p in refs._research.papers("u")] == [e["title"] for e in saved["entries"]]
    before = refs.export("u")["text"]
    assert [s for s, _ in states(refs.load("u", ZOTERO + SCHOLAR, dry_run=False))] == ["known"] * 3
    assert len(refs._research.papers("u")) == 3 and refs.export("u")["text"] == before


def test_out_and_in_again_is_the_same(refs, tmp_path):
    refs.load("u", ZOTERO + SCHOLAR, dry_run=False)
    refs._research.add_paper("u", "BERT & friends: 100% of $5", authors="Jörg Müller, Ann Lee", year=2019, arxiv_id="1810.04805")
    refs._research.add_paper("u", "In a journal", authors="Ann Lee", year=2020, doi="10.1/ab_c")
    text = refs.export("u")["text"]
    assert text.startswith("@misc{vaswani_attention_2023,\n  title = {Attention {Is} {All} {You} {Need}},") and "file = {Preprint PDF" in text
    other = References(ResearchService(SqliteResearchStore(tmp_path / "other.db")))
    other.load("v", text, dry_run=False)
    kept = ("title", "authors", "year", "arxiv_id", "doi", "url")
    assert [[p[k] for k in kept] for p in other._research.papers("v")] == [[p[k] for k in kept] for p in refs._research.papers("u")]
    assert other.export("v")["text"] == text


def test_only_empty_fields_of_a_known_paper_are_filled(refs):
    research = refs._research
    there = research.add_paper("u", "Deep residual learning for image recognition", authors="My own spelling")["id"]
    [_, item] = refs.load("u", ZOTERO, dry_run=False)["entries"]
    paper = research.paper("u", there)["paper"]
    assert (item["state"], item["paper_id"], item["filled"]) == ("known", there, ["year", "doi"])
    assert (paper["authors"], paper["year"], paper["doi"], paper["title"]) == ("My own spelling", 2016, "10.1109/cvpr.2016.90", "Deep residual learning for image recognition")


def test_an_entry_that_mixes_two_papers_takes_no_id_from_the_other(refs):
    research = refs._research
    research.add_paper("u", "One", arxiv_id="1706.03762")
    research.add_paper("u", "Two", doi="10.1/two")
    [item] = refs.load("u", "@misc{k, title={Which?}, eprint={1706.03762}, doi={10.1/two}}", dry_run=False)["entries"]
    assert item["state"] == "known" and [(p["arxiv_id"], p["doi"]) for p in research.papers("u")] == [("1706.03762", ""), ("", "10.1/two")]


def test_no_address_but_a_web_address_reaches_the_paper(refs):
    refs.load("u", "@misc{a, title={A}, url={file:///etc/passwd}}\n@misc{b, title={B}, url={javascript:x}, eprint={hdl/99}, year={soon}}", dry_run=False)
    assert [(p["url"], p["arxiv_id"], p["year"]) for p in refs._research.papers("u")] == [("", "", 0)] * 2


def test_into_a_collection_after_its_own_papers(refs):
    research = refs._research
    old = research.add_paper("u", "Old")["id"]
    group = research.add_collection("u", name="Models & more")["id"]
    research.update_collection("u", group, paper_ids=[old])
    refs.load("u", SCHOLAR, group)
    assert refs._research.collection_papers("u", group) == [old]
    refs.load("u", SCHOLAR, group, dry_run=False)
    assert refs._research.collection_papers("u", group)[0] == old and len(refs._research.collection_papers("u", group)) == 2
    out = refs.export("u", group)
    assert out["filename"] == "Models  more.bib" and out["count"] == 2 and out["text"].count("@") == 2
    with pytest.raises(ResearchError):
        refs.load("v", SCHOLAR, group)


# ----------------------------------------------------------------------------- out
def test_what_is_missing_is_named_and_not_made_up(refs):
    a = refs._research.add_paper("u", "With a number", doi="10.1/x")["id"]
    refs._research.add_paper("u", "Complete", authors="Ann Lee", year=2020, arxiv_id="2001.00001")
    refs._research.add_paper("u", "Preprint", authors="Ann Lee", year=2020, doi="10.48550/arxiv.2001.00002")
    out = refs.export("u")
    assert out["incomplete"] == [{"paper_id": a, "key": "number", "missing": ["author", "journal", "year"]}]
    assert "@article{" in out["text"] and out["text"].count("@misc{") == 2 and "journal" not in out["text"]
    assert "eprint = {2001.00001},\n  archiveprefix = {arXiv}," in out["text"]


def test_a_deleted_paper_takes_its_reference_with_it(refs):
    refs.load("u", SCHOLAR, dry_run=False)
    refs._research.delete_paper("u", refs._research.papers("u")[0]["id"])
    assert refs.store.bibliography("u") == {}


@pytest.mark.parametrize("protocol", PROTOCOLS)
def test_over_the_sdk(tmp_path, protocol):
    client = sync_client(make_app(tmp_path), protocol)
    group = client.add_collection("Models")
    assert [e.state for e in client.import_references(ZOTERO).entries] == ["new", "new"] and client.research_papers() == []
    read = client.import_references(ZOTERO, group.id, dry_run=False)
    assert read.saved and read.entries[1].line == 17
    out = client.export_references(group.id)
    assert (out.filename, out.count, out.incomplete) == ("Models.bib", 2, []) and client.export_references().count == 2
    with pytest.raises(sdk.NotFoundError):
        client.export_references("nothing")
