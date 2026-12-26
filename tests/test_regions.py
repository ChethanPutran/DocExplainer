"""Equations and figures explained (docs/design/d14-equations-and-figures.md): finding them on a page, and what an explanation may claim."""
import base64

import pymupdf
import pytest
from langchain_core.exceptions import OutputParserException
from langchain_core.outputs import Generation

from doc_explainer.api import ApiSettings
from doc_explainer.api.errors import ServiceError
from doc_explainer.api.service import DocumentApiService
from doc_explainer.core.common.quotes import Finder, normalize
from doc_explainer.core.document.regions import find_regions
from doc_explainer.core.tutor.regions import _latex
from doc_explainer.orchestrator import System, SystemConfig
from doc_explainer.orchestrator.llm_client import _FormulaJson

from fakes import Brain, HashingEmbedder

PROSE = ["We compute the energy of the particle from its mass and the speed", "of light, and use it in all of the experiments that are described below."]
AFTER = ["where the letter m stands for the mass of the particle at rest and", "the constant is the speed of light in empty space, as usual in physics."]


def lines(page, x, y, texts, size=10):
    for i, t in enumerate(texts):
        page.insert_text((x, y + i * 12), t, fontsize=size)
    return y + len(texts) * 12


def formula(page, x, y, label="(1)", right=500):
    """In pieces, as papers have them: left side, sign, a raised part, and the number at the edge."""
    page.insert_text((x, y), "E", fontname="symb", fontsize=10)
    page.insert_text((x + 12, y), "= m", fontname="symb", fontsize=10)
    page.insert_text((x + 34, y - 4), "abg", fontname="symb", fontsize=7)
    if label:
        page.insert_text((right, y), label, fontsize=10)


@pytest.fixture
def pdf():
    doc = pymupdf.open()
    yield doc
    doc.close()


def of_kind(page, kind):
    return [r for r in find_regions(page) if r.kind == kind]


# ----------------------------------------------------------------------------- finding them
def test_an_equation_in_pieces_is_one_region_with_its_number(pdf):
    page = pdf.new_page()
    y = lines(page, 72, 100, PROSE)
    formula(page, 220, y + 20)
    lines(page, 72, y + 50, AFTER)
    [eq] = find_regions(page)
    assert (eq.kind, eq.label, eq.page) == ("equation", "1", 1)
    assert eq.bbox[0] < 222 and eq.bbox[2] > 505 and eq.bbox[1] > y and eq.bbox[3] < y + 45
    assert eq.above == PROSE[1] and eq.below == AFTER[0]
    assert find_regions(page)[0].id == eq.id


def test_a_formula_in_a_sentence_is_no_region(pdf):
    page = pdf.new_page()
    y = lines(page, 72, 100, PROSE)
    page.insert_text((72, y), "and here we set the value of", fontsize=10)
    page.insert_text((205, y), "abg = m", fontname="symb", fontsize=10)
    page.insert_text((250, y), "for each of the runs that follow in this part.", fontsize=10)
    lines(page, 72, y + 12, AFTER)
    assert find_regions(page) == []


def test_equations_side_by_side_in_two_columns_stay_apart(pdf):
    page = pdf.new_page()
    short = ["We compute the energy from its", "mass and the speed of light and", "use it in all the experiments that", "are described in the text below."]
    for x in (50, 320):
        y = lines(page, x, 100, short)
        formula(page, x + 60, y + 20, "(1)" if x == 50 else "(2)", right=x + 210)
        lines(page, x, y + 50, short)
    assert [(r.label, r.bbox[2] < 306 or r.bbox[0] > 306) for r in of_kind(page, "equation")] == [("1", True), ("2", True)]


def draw(page, x, y):
    for i in range(6):
        page.draw_line((x + i * 30, y + 100), (x + i * 30 + 30, y + 100 - i * 18))
    page.draw_rect(pymupdf.Rect(x, y, x + 180, y + 100))


def test_a_figure_made_of_lines_with_the_caption_below(pdf):
    page = pdf.new_page()
    y = lines(page, 72, 100, PROSE)
    draw(page, 200, y + 10)
    page.insert_text((200, y + 126), "Figure 3: The energy grows with the mass of the particle.", fontsize=10)
    lines(page, 72, y + 160, AFTER)
    [figure] = find_regions(page)
    assert (figure.kind, figure.label) == ("figure", "3") and figure.text.startswith("Figure 3: The energy")
    assert figure.bbox[1] >= y and figure.bbox[3] <= y + 118 and figure.bbox[0] <= 200 and figure.bbox[2] >= 380


def test_a_picture_with_the_caption_above(pdf):
    page = pdf.new_page()
    y = lines(page, 72, 100, PROSE)
    page.insert_text((200, y + 14), "Figure 4: A photograph of the machine that was used.", fontsize=10)
    pixels = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 60, 40), False)
    pixels.clear_with(90)
    page.insert_image(pymupdf.Rect(200, y + 24, 380, y + 144), pixmap=pixels)
    lines(page, 72, y + 170, AFTER)
    [figure] = find_regions(page)
    assert figure.label == "4" and figure.bbox[1] >= y + 14 and figure.bbox[3] >= y + 140


def test_the_grid_of_a_plot_does_not_cut_it_in_two_and_the_line_under_the_page_head_is_not_in_it(pdf):
    page = pdf.new_page()
    page.draw_line((72, 60), (540, 60))
    draw(page, 80, 100)
    page.draw_rect(pymupdf.Rect(80, 100, 530, 220))
    for y in (130, 160, 190):
        page.draw_line((85, y), (525, y))
    page.insert_text((80, 236), "Figure 5: Loss of the model after each of the steps.", fontsize=10)
    [figure] = find_regions(page)
    assert 95 < figure.bbox[1] <= 100 and figure.bbox[3] >= 219


def test_a_table_below_its_caption(pdf):
    page = pdf.new_page()
    y = lines(page, 72, 100, PROSE)
    page.insert_text((72, y + 14), "Table 2: Results on the two sets.", fontsize=10)
    for i in range(4):
        page.draw_line((72, y + 24 + i * 20), (400, y + 24 + i * 20))
        if i < 3:
            for x, t in ((80, "row"), (180, "81.2"), (300, "79.9")):
                page.insert_text((x, y + 38 + i * 20), t, fontsize=10)
    lines(page, 72, y + 130, AFTER)
    assert [(r.kind, r.label) for r in find_regions(page)] == [("table", "2")]


def test_a_page_without_text_gives_nothing(pdf):
    page = pdf.new_page()
    page.draw_rect(pymupdf.Rect(100, 100, 300, 300))
    assert find_regions(page) == []


# ----------------------------------------------------------------------------- quotes and formulas
def test_a_quote_is_found_though_the_file_has_one_sign_for_two_letters():
    class P:
        page, text = 4, "the coe\ufb03cient \U0001d6fc is de\ufb01ned below"
    assert normalize("\ufb01") == "fi" and Finder([P()]).find("coefficient α is defined") == 4
    assert Finder([P()]).locate("something else entirely") is None


@pytest.mark.parametrize("read, meant", [("\frac{a}{b}", r"\frac{a}{b}"), ("\beta\theta\rho", r"\beta\theta\rho"), ("\nabla f \neq 0", r"\nabla f \neq 0"),
                                         (r"$\sum_i x$", r"\sum_i x"), ("a\nb", "a\nb"), (r"\frac12", r"\frac12")])
def test_what_json_ate_of_a_formula_is_given_back(read, meant):
    assert _latex(read, 100) == meant


def test_json_with_single_backslashes_is_read():
    parse = lambda text: _FormulaJson().parse_result([Generation(text=text)])  # noqa: E731
    assert parse(r'{"latex": "\sum_i \underbrace{x} \\alpha", "n": "a\"b"}') == {"latex": r"\sum_i \underbrace{x} \alpha", "n": 'a"b'}
    with pytest.raises(OutputParserException):
        parse("no json at all")


# ----------------------------------------------------------------------------- explaining
class Seer(Brain):
    def __init__(self, answer):
        super().__init__(script={})
        self.answer, self.seen = answer, []

    def ask_json(self, system, user, image=None):
        if image is None:
            return super().ask_json(system, user)
        self.seen.append((user, base64.b64decode(image)))
        return self.answer


ANSWER = {"latex": "$$E = m c^2$$", "in_words": "Energy is mass times the speed of light squared.", "purpose": "It gives the energy.",
          "symbols": [{"symbol": "m", "meaning": "the mass at rest", "quote": "the letter m stands for the mass of the particle at rest"},
                      {"symbol": "c", "meaning": "the speed of light", "quote": "c denotes the velocity of photons in this paper"},
                      {"symbol": "", "meaning": "nothing"}, "rubbish"]}


@pytest.fixture
def paper(tmp_path):
    """Page 1: an equation, page 2: a figure, page 3: what the reader has not seen."""
    path, doc = tmp_path / "paper.pdf", pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 70), "1 Energy", fontsize=16)
    y = lines(page, 72, 100, PROSE)
    formula(page, 220, y + 20)
    lines(page, 72, y + 50, AFTER)
    page = doc.new_page()
    y = lines(page, 72, 100, ["As Figure 1 shows, heavier particles have more energy, which is", "what the theory of the previous page leads one to expect of them."])
    draw(page, 200, y + 10)
    page.insert_text((200, y + 126), "Figure 1: The energy grows with the mass of the particle.", fontsize=10)
    page = doc.new_page()
    lines(page, 72, 100, ["SECRET: in Figure 1 the letter m stands for the mass of a galaxy, which", "is only told to the readers who came as far as this very last page."])
    doc.save(path)
    doc.close()
    return path


@pytest.fixture
def service(tmp_path, paper):
    brain = Seer(ANSWER)
    system = System(SystemConfig(data_dir=tmp_path / "system"), llm=brain, embedder=HashingEmbedder())
    s = DocumentApiService(system, ApiSettings(data_dir=tmp_path / "api"))
    job = s.register_document("me", "paper.pdf", paper.read_bytes(), build_graph=False)
    for _ in range(500):
        job = s.get_job("me", job.job_id)
        if job.state in ("succeeded", "failed"):
            break
        __import__("time").sleep(0.02)
    s.doc, s.brain = job.document.doc_id, brain
    yield s
    s.close()


def region(service, page, kind):
    return next(r for r in service.regions.list("me", service.doc, page).regions if r.kind == kind)


def test_a_symbol_gets_its_place_and_an_invented_quote_gets_none(service):
    out = service.regions.explain("me", service.doc, region(service, 1, "equation").id)
    assert out.latex == "E = m c^2" and [s.symbol for s in out.symbols] == ["m", "c"]
    m, c = out.symbols
    assert m.place.page == 1 and "stands for the mass" in m.place.passage and m.place.sentence
    assert c.meaning == "the speed of light" and c.place is None
    [(prompt, picture)] = service.brain.seen
    assert picture.startswith(b"\x89PNG") and PROSE[0][:30] in prompt and "where the letter m" in prompt and "SECRET" not in prompt


def test_the_second_request_makes_no_call_and_again_does(service):
    eq = region(service, 1, "equation").id
    first = service.regions.explain("me", service.doc, eq)
    assert service.regions.explain("me", service.doc, eq) == first and len(service.brain.seen) == 1
    service.brain.answer = {**ANSWER, "purpose": "Another one."}
    assert service.regions.explain("me", service.doc, eq, again=True).purpose == "Another one." and len(service.brain.seen) == 2
    assert service.regions.explain("me", service.doc, eq).purpose == "Another one."


def test_a_figure_is_explained_from_its_caption_and_what_was_said_of_it_so_far(service):
    service.brain.answer = {"shows": "A rising line.", "parts": [{"name": "x axis", "meaning": "mass"}], "finding": "Heavier means more energy.",
                            "quote": "heavier particles have more energy", "caution": ""}
    out = service.regions.explain("me", service.doc, region(service, 2, "figure").id)
    assert out.shows == "A rising line." and out.place.page == 2 and out.parts[0].name == "x axis" and out.latex == ""
    prompt = service.brain.seen[0][0]
    assert "Figure 1: The energy grows" in prompt and "As Figure 1 shows" in prompt and "SECRET" not in prompt


def test_an_empty_answer_is_an_error_and_is_not_kept(service):
    eq, service.brain.answer = region(service, 1, "equation").id, {"symbols": []}
    with pytest.raises(ServiceError) as e:
        service.regions.explain("me", service.doc, eq)
    assert e.value.code == "processing_failed" and "no explanation" in e.value.message
    service.brain.answer = ANSWER
    assert service.regions.explain("me", service.doc, eq).latex


def test_others_and_unknown_regions_are_not_found(service):
    eq = region(service, 1, "equation").id
    for user, name, code in (("you", eq, "document_not_found"), ("me", "equation-1-1-1", "region_not_found"), ("me", "x", "region_not_found"),
                             ("me", "equation-99-1-1", "region_not_found")):
        with pytest.raises(ServiceError) as e:
            service.regions.explain(user, service.doc, name)
        assert e.value.code == code
    assert not service.brain.seen and service.regions.list("me", service.doc, 99).regions == []


def test_a_page_that_is_not_processed_yet_is_not_explained(service):
    rec = service._registry.get(service.doc, "me")
    service._registry.add(service.doc, {**rec, "indexed_pages": 1})
    with pytest.raises(ServiceError) as e:
        service.regions.explain("me", service.doc, region(service, 2, "figure").id)
    assert e.value.code == "not_processed" and not service.brain.seen


def test_a_file_that_is_gone_is_said_and_other_formats_have_none(service, tmp_path):
    from pathlib import Path
    from fakes import BOOK
    job = service.register_document("me", "book.md", BOOK.encode(), build_graph=False)
    while (job := service.get_job("me", job.job_id)).state not in ("succeeded", "failed"):
        __import__("time").sleep(0.02)
    assert service.regions.list("me", job.document.doc_id, 1).regions == []
    Path(service._registry.get(service.doc, "me")["path"]).unlink()
    with pytest.raises(ServiceError) as e:
        service.regions.list("me", service.doc, 1)
    assert e.value.code == "file_missing" and "Open the document again" in e.value.message


def test_the_structure_stays_as_it_was_and_deleting_the_document_deletes_the_explanations(service):
    system, before = service._sys, service._sys.structure(service.doc).to_dict()
    service.regions.explain("me", service.doc, region(service, 1, "equation").id)
    system.structures.forget(service.doc)
    assert system.structure(service.doc).to_dict() == before
    count = lambda: system.region_store._db.execute("SELECT COUNT(*) FROM explanations").fetchone()[0]  # noqa: E731
    assert count() == 1
    service.delete_document("me", service.doc)
    assert count() == 0


@pytest.mark.parametrize("protocol", ["rest", "rpc"])
def test_the_sdk_over_both_protocols(service, protocol):
    sdk = pytest.importorskip("doc_explainer_sdk")
    from fastapi.testclient import TestClient
    from doc_explainer.api import create_app
    app = create_app(service=service, settings=service._settings)
    c = sdk.DocExplainerClient("http://testserver", protocol=protocol, http_client=TestClient(app), user_id="me")
    [eq] = c.get_regions(service.doc, 1)
    assert eq.kind == "equation" and len(eq.bbox) == 4
    assert c.explain_region(service.doc, eq.id).symbols[0].place.page == 1
    with pytest.raises(sdk.NotFoundError):
        c.explain_region(service.doc, "equation-1-0-0", again=True)


# ----------------------------------------------------------------------------- a quick pass (D23)
@pytest.mark.parametrize("protocol", ["rest", "rpc"])
def test_a_glance_over_the_wire(service, protocol):
    import doc_explainer_sdk as sdk
    from fastapi.testclient import TestClient
    from doc_explainer.api import create_app
    c = sdk.DocExplainerClient("http://testserver", protocol=protocol, http_client=TestClient(create_app(service=service, settings=service._settings)), user_id="me")
    assert c.glance(service.doc).model_dump() == service.regions.glance("me", service.doc).model_dump()
    with pytest.raises(sdk.NotFoundError):
        c.glance("nothing")


def test_a_glance_has_the_first_figure_and_makes_no_request(service):
    out = service.regions.glance("me", service.doc)
    assert out.figure.page == 2 and out.figure.caption.startswith("Figure 1: The energy") and base64.b64decode(out.figure.picture).startswith(b"\x89PNG")
    assert (out.conclusion, out.conclusion_page) == ("", 0) and service.brain.seen == []
    with pytest.raises(ServiceError):
        service.regions.glance("you", service.doc)


@pytest.mark.parametrize("heading, found", [("5 Conclusion", True), ("Conclusions", True), ("VI. CONCLUSION AND FUTURE WORK", True), ("Discussion and Conclusion", True), ("6. Concluding Remarks", True),
                                            ("Summary and Conclusions", True), ("6 Discussion", True), ("Discussion of the Data", False), ("Inconclusive Results", False), ("Drawing a conclusion", False)])
def test_the_conclusion_is_found_by_its_heading_and_ends_before_the_references(tmp_path, heading, found):
    system = System(SystemConfig(data_dir=tmp_path / "s"), llm=Seer(ANSWER), embedder=HashingEmbedder())
    text = f"# A Paper\n\n## Introduction\n\nHow it begins.\n\n## {heading}\n\nWhat we learned.\n\n### Outlook\n\nWhat comes next.\n\n## References\n\n[1] Somebody. Something."
    path = tmp_path / "p.md"
    path.write_text(text)
    system.ingest(path, "d", build_knowledge=False)
    said, page = system.papers.conclusion("d")
    assert (said == "What we learned.\n\nWhat comes next." and page) if found else (said, page) == ("", 0)


def test_an_abstract_is_shown_to_its_end(tmp_path):
    system = System(SystemConfig(data_dir=tmp_path / "s"), llm=Seer(ANSWER), embedder=HashingEmbedder())
    path = tmp_path / "p.md"
    path.write_text("# A Paper\n\n## Abstract\n\n" + "Many words are here. " * 90 + "The end.\n\n## Discussion\n\nNo.\n\n## Conclusion\n\nYes.\n\n## Discussion\n\nLater.")
    system.ingest(path, "d", build_knowledge=False)
    assert system.summaries.whole("d").endswith("The end.") and len(system.summaries("d")) == 1200 and system.papers.conclusion("d")[0] == "Yes."
