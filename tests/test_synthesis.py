"""Compare papers (docs/design/d15-compare-papers.md): cards whose quotes are checked, and tables made from them."""
import csv
import io
import re
import time

import pytest

from doc_explainer.api import ApiSettings
from doc_explainer.api.errors import ServiceError
from doc_explainer.api.schemas import CardBody, CollectionBody, ComparisonBody, ComparisonChanges, PaperBody, PaperRef
from doc_explainer.api.service import DocumentApiService
from doc_explainer.core.common.ports import LLMError
from doc_explainer.core.synthesis import COLUMNS, Cell, Entry, as_csv, as_markdown, cards
from doc_explainer.core.usage import scope
from doc_explainer.orchestrator import System, SystemConfig

from fakes import Brain, HashingEmbedder


def paper(name, score):
    return (f"# {name}\n\n## Abstract\n\nThe {name} model wants to translate sentences faster than the older networks do.\n\n"
            f"## Method\n\nThe {name} model replaces recurrence with a stack of simple layers.\nIt was trained with the {name}Optimiser for ten days.\n\n"
            f"## Results\n\nOn the news test set the {name} model reaches a score of {score} points.\n\n"
            f"## Conclusion\n\nThe {name} model is slow on very long inputs, which we leave to future work.\nCode is at https://github.com/{name.lower()}/model today.\n\n"
            f"## References\n\n[1] SECRET-{name} in the list of references.\n")


class Reader(Brain):
    """Answers for the paper that is in the prompt."""

    def __init__(self):
        super().__init__(script={})
        self.asked, self.fail, self.invent, self.leave_out, self.charges = [], set(), set(), set(), []

    def ask_json(self, system, user, image=None):
        if system != cards.SYSTEM:
            return super().ask_json(system, user)
        self.charges.append(scope.current_charge())
        name = re.search(r"The (\w+) model", user).group(1)
        head = user.split("THE PAPER")[0]
        columns = [c for c in COLUMNS if f'"{c}"' in head]
        questions = dict(re.findall(r"^(question_\d+): (.*)$", head, re.M))
        self.asked.append((name, columns + list(questions.values()), user))
        if name in self.fail:
            raise LLMError("the model is down")
        score = re.search(r"score of ([\d.]+)", user).group(1)
        answer = {"problem": [{"value": "Slow translation", "quote": f"The {name} model wants to translate sentences faster"}],
                  "method": [{"value": f"Simple layers ({name})", "quote": f"The {name} model replaces recurrence with a stack of simple layers"}],
                  "data": [],
                  "results": [{"metric": "score", "value": score, "dataset": "news", "setting": "test set", "quote": f"reaches a score of {score} points"}],
                  "limitations": [{"value": "Slow on long inputs", "quote": "slow on very long inputs"}],
                  "code": [{"value": f"https://github.com/{name.lower()}/model", "quote": f"Code is at https://github.com/{name.lower()}/model"}]}
        if name in self.invent:
            answer["method"] = [{"value": "Magic", "quote": "we use a great deal of magic in all the layers"}]
            answer["code"] = [{"value": "https://github.com/somebody/else", "quote": f"Code is at https://github.com/{name.lower()}/model"}]
        for key, question in questions.items():
            answer[key] = [{"value": f"{name}Optimiser", "quote": f"trained with the {name}Optimiser"}] if "optimiser" in question else []
        return {k: v for k, v in answer.items() if (k in columns or k in questions) and k not in self.leave_out}


def register(service, name, text, user="me"):
    job = service.register_document(user, f"{name}.md", text.encode(), build_graph=False)
    for _ in range(1000):
        job = service.get_job(user, job.job_id)
        if job.state in ("succeeded", "failed"):
            return job.document.doc_id
        time.sleep(0.01)
    raise AssertionError("not processed")


@pytest.fixture
def service(tmp_path):
    brain = Reader()
    s = DocumentApiService(System(SystemConfig(data_dir=tmp_path / "system"), llm=brain, embedder=HashingEmbedder()), ApiSettings(data_dir=tmp_path / "api"))
    s.brain = brain
    s.docs = {n: register(s, n, paper(n, score)) for n, score in (("Alpha", 28.4), ("Beta", 30.1), ("Gamma", 25))}
    yield s
    s.close()


def refs(service, *names):
    return [PaperRef(doc_id=service.docs[n]) for n in names]


def compare(service, *names, **more):
    return service.synthesis.create("me", ComparisonBody(name="Three models", papers=refs(service, *names), **more))


def read_missing(service, comparison):
    for m in comparison.missing:
        service.synthesis.read_card("me", m.doc_id, CardBody(columns=m.columns))
    return service.synthesis.comparison("me", comparison.id)


# ----------------------------------------------------------------------------- cards
def test_each_entry_has_its_place_and_an_invented_quote_is_unconfirmed(service):
    service.brain.invent = {"Beta"}
    table = read_missing(service, compare(service, "Alpha", "Beta", "Gamma"))
    alpha, beta, gamma = table.rows
    assert table.missing == [] and [r.state for r in table.rows] == ["ready"] * 3
    method = alpha.cells["method"].entries[0]
    assert (method.state, method.page, method.section) == ("stated", 1, "Method") and method.quote in method.passage
    assert beta.cells["method"].state == "unconfirmed" and (beta.cells["method"].entries[0].page, beta.cells["method"].entries[0].quote) == (0, "")
    assert beta.cells["code"].state == "unconfirmed"                        # the quote is there, but it names another address
    assert alpha.cells["code"].state == gamma.cells["code"].state == "stated"
    assert alpha.cells["results"].entries[0].value == "score: 28.4, news (test set)"
    assert gamma.cells["data"].state == "not_stated" and gamma.cells["data"].entries == []


def test_not_read_yet_and_not_stated_are_two_things(service):
    table = compare(service, "Alpha", columns=["data", "Which optimiser?"])
    assert [table.rows[0].cells[c].state for c in table.columns] == ["unread", "unread"] and service.brain.asked == []
    assert table.missing[0].columns == ["data", "Which optimiser?"]
    service.brain.leave_out = {"question_1"}
    table = read_missing(service, table)
    assert table.rows[0].cells["data"].state == "not_stated" and table.rows[0].cells["Which optimiser?"].state == "unread"
    assert table.missing[0].columns == ["Which optimiser?"]                  # the model did not answer it: that is no "not stated"


def test_one_request_sees_one_paper_and_not_its_references(service):
    read_missing(service, compare(service, "Alpha", "Beta"))
    assert [name for name, _, _ in service.brain.asked] == ["Alpha", "Beta"]
    prompts = {name: p for name, _, p in service.brain.asked}
    assert "Beta" not in prompts["Alpha"] and "Alpha" not in prompts["Beta"] and "SECRET" not in "".join(prompts.values())
    assert {(c.user_id, c.activity, c.doc_id) for c in service.brain.charges} == {("me", "synthesis", service.docs[n]) for n in ("Alpha", "Beta")}


def test_the_same_papers_again_cost_nothing_and_a_new_column_one_request_for_each(service):
    first = read_missing(service, compare(service, "Alpha", "Beta"))
    assert compare(service, "Beta", "Alpha").missing == [] and len(service.brain.asked) == 2
    wider = service.synthesis.update("me", first.id, ComparisonChanges(columns=[*first.columns, "Which optimiser?"]))
    assert [m.columns for m in wider.missing] == [["Which optimiser?"]] * 2
    wider = read_missing(service, wider)
    assert [(n, c) for n, c, _ in service.brain.asked[2:]] == [("Alpha", ["Which optimiser?"]), ("Beta", ["Which optimiser?"])]
    assert wider.rows[1].cells["Which optimiser?"].entries[0].value == "BetaOptimiser" and wider.rows[1].cells["method"].state == "stated"


def test_what_the_reader_wrote_survives_reading_again(service):
    doc = service.docs["Alpha"]
    service.synthesis.read_card("me", doc, CardBody())
    card = service.synthesis.change_card("me", doc, {"method": "My own words", "Which optimiser?": "Adam"})
    assert card.cells["method"].state == "by_reader" and card.cells["method"].entries[0].value == "My own words"
    card = service.synthesis.read_card("me", doc, CardBody(columns=["method", "problem", "Which optimiser?"], again=True))
    assert service.brain.asked[-1][1] == ["problem"] and card.cells["method"].entries[0].value == "My own words"
    card = service.synthesis.change_card("me", doc, {"method": " "})
    assert "method" not in card.cells
    assert service.synthesis.read_card("me", doc, CardBody(columns=["method"])).cells["method"].state == "stated"


def test_what_the_reader_writes_while_the_paper_is_read_stays(service):
    doc, ask = service.docs["Alpha"], service.brain.ask_json

    def meanwhile(system, user, image=None):
        service.synthesis.change_card("me", doc, {"method": "Mine"})
        return ask(system, user)
    service.brain.ask_json = meanwhile
    card = service.synthesis.read_card("me", doc, CardBody())
    assert card.cells["method"].entries[0].value == "Mine" and card.cells["problem"].state == "stated"


def test_one_paper_that_fails_does_not_stop_the_others(service):
    table = compare(service, "Alpha", "Beta", "Gamma")
    service.brain.fail = {"Beta"}
    for m in table.missing:
        try:
            service.synthesis.read_card("me", m.doc_id, CardBody(columns=m.columns))
        except ServiceError as e:
            assert e.code == "processing_failed"
    table = service.synthesis.comparison("me", table.id)
    assert [m.doc_id for m in table.missing] == [service.docs["Beta"]] and table.rows[2].cells["method"].state == "stated"
    service.brain.fail, before = set(), len(service.brain.asked)
    assert read_missing(service, table).missing == [] and len(service.brain.asked) == before + 1


def test_an_answer_with_nothing_in_it_is_an_error(service):
    service.brain.leave_out = set(COLUMNS)
    with pytest.raises(ServiceError) as e:
        service.synthesis.read_card("me", service.docs["Alpha"], CardBody())
    assert e.value.code == "processing_failed" and service.synthesis.card("me", service.docs["Alpha"]).cells == {}


def test_a_long_paper_sends_what_the_card_needs_first():
    class P:
        def __init__(self, heading, text):
            self.page, self.heading, self.text = 1, heading, text
    text = cards.prompt([P("Related work", "r" * 900), P("Method", "m" * 500), P("Limitations", "l" * 400)], ["problem"], 1000)
    assert "m" * 500 in text and "l" * 400 in text and "r" * 900 not in text


# ----------------------------------------------------------------------------- comparisons
def test_rows_follow_what_happens_to_the_papers(service):
    research = service.research
    closed = research.add_paper("me", PaperBody(title="Never opened"))
    opened = research.add_paper("me", PaperBody(title="Delta", doc_id=service.docs["Alpha"]))
    group = research.add_collection("me", CollectionBody(name="Models"))
    table = service.synthesis.create("me", ComparisonBody(name="Mixed", collection_id=group.id, papers=[
        PaperRef(paper_id=closed.id), PaperRef(paper_id=opened.id), *refs(service, "Beta")]))
    assert [(r.state, r.title) for r in table.rows] == [("not_opened", "Never opened"), ("ready", "Delta"), ("ready", "Beta")]
    assert [m.doc_id for m in table.missing] == [service.docs["Alpha"], service.docs["Beta"]]
    read_missing(service, table)
    service.delete_document("me", service.docs["Beta"])
    assert service._sys.cards.card("me", service.docs["Beta"]) == {}
    table = service.synthesis.comparison("me", table.id)
    assert (table.rows[2].state, table.rows[2].title, table.rows[2].cells) == ("deleted", "Beta", {})
    table = service.synthesis.update("me", table.id, ComparisonChanges(papers=[PaperRef(doc_id=service.docs["Beta"]), PaperRef(paper_id=opened.id)]))
    assert [r.title for r in table.rows] == ["Beta", "Delta"]                # a row whose document is gone may stay, and be moved
    service.research.delete_collection("me", group.id)
    assert service.synthesis.comparison("me", table.id).collection_id == ""
    service.synthesis.delete("me", table.id)
    assert service.synthesis.comparisons("me").comparisons == [] and service.synthesis.card("me", service.docs["Alpha"]).cells


def test_what_belongs_to_others_is_not_found(service):
    table, doc = compare(service, "Alpha"), service.docs["Alpha"]
    mine = service.research.add_paper("me", PaperBody(title="Mine"))
    for call, code in ((lambda: service.synthesis.card("you", doc), "document_not_found"), (lambda: service.synthesis.read_card("you", doc, CardBody()), "document_not_found"),
                       (lambda: service.synthesis.change_card("you", doc, {"method": "x"}), "document_not_found"),
                       (lambda: service.synthesis.comparison("you", table.id), "comparison_not_found"), (lambda: service.synthesis.delete("you", table.id), "comparison_not_found"),
                       (lambda: service.synthesis.update("you", table.id, ComparisonChanges(name="x")), "comparison_not_found"),
                       (lambda: service.synthesis.export("you", table.id, "md"), "comparison_not_found"),
                       (lambda: service.synthesis.create("you", ComparisonBody(name="x", papers=[PaperRef(doc_id=doc)])), "document_not_found"),
                       (lambda: service.synthesis.create("you", ComparisonBody(name="x", papers=[PaperRef(paper_id=mine.id)])), "paper_not_found"),
                       (lambda: service.synthesis.create("me", ComparisonBody(name="x", papers=refs(service, "Alpha"), collection_id="none")), "collection_not_found"),
                       (lambda: service.synthesis.create("me", ComparisonBody(name="x", papers=[PaperRef()])), "invalid_params")):
        with pytest.raises(ServiceError) as e:
            call()
        assert e.value.code == code
    assert not service.brain.asked and service.synthesis.comparisons("you").comparisons == []


def test_what_a_request_usually_costs_is_told_with_what_is_missing(service):
    usage, table = service._sys.usage, compare(service, "Alpha")
    assert table.request_cost is None
    for cost in (0.02, 0.04, None):
        usage.record(scope.Charge("me", "synthesis", "d"), "p", "m", 10, 10, cost)
    usage.record(scope.Charge("you", "synthesis", "d"), "p", "m", 10, 10, 9.0)
    assert service.synthesis.comparison("me", table.id).request_cost == pytest.approx(0.03)


# ----------------------------------------------------------------------------- export
def test_formulas_in_a_csv_are_harmless():
    values = ['=HYPERLINK("http://x")', "+1", "-0.3 points", "@SUM(A1)", "\t=1", " =1", 'a "quoted", value\nand a line', "28.4"]
    rows = [("=cmd()", "", {"method": Cell("stated", [Entry(v, "stated")])}) for v in values]
    read = list(csv.reader(io.StringIO(as_csv(["method", "=evil?"], rows))))
    assert read[0] == ["Paper", "Method", "'=evil?"] and all(r[0] == "'=cmd()" for r in read[1:])
    assert [r[1] for r in read[1:]] == ["'" + v for v in values[:6]] + values[6:] and {r[2] for r in read[1:]} == {"Not read yet"}


def test_the_markdown_table_keeps_its_cells_apart_and_says_what_is_certain():
    cells = {"method": Cell("unconfirmed", [Entry("a | b", "stated", "q", 4), Entry("two\nlines", "unconfirmed")]), "data": Cell("not_stated"),
             "code": Cell("by_reader", [Entry("mine", "by_reader")])}
    text = as_markdown("My table", ["method", "data", "code", "Fast?"], [("One", "", cells), ("Two", "Not opened yet", {})])
    lines = text.splitlines()
    assert lines[0] == "# My table" and lines[2] == "| Paper | Method | Data | Code | Fast? |"
    assert lines[4] == "| One | a \\| b (p. 4)<br>two<br>lines (not confirmed) | Not stated | mine (my note) | Not read yet |"
    assert lines[5].startswith("| Two | Not opened yet |") and len(lines) == 6


# ----------------------------------------------------------------------------- the SDK
@pytest.mark.parametrize("protocol", ["rest", "rpc"])
def test_the_sdk_over_both_protocols(service, protocol):
    sdk = pytest.importorskip("doc_explainer_sdk")
    from fastapi.testclient import TestClient
    from doc_explainer.api import create_app
    c = sdk.DocExplainerClient("http://testserver", protocol=protocol, user_id="me",
                               http_client=TestClient(create_app(service=service, settings=service._settings)))
    doc = service.docs["Alpha"]
    table = c.create_comparison("Pair", [{"doc_id": doc}, {"doc_id": service.docs["Beta"]}], columns=["method", "Which optimiser?"])
    assert [m.columns for m in table.missing] == [["method", "Which optimiser?"]] * 2
    assert c.read_card(doc, table.columns).cells["Which optimiser?"].entries[0].page == 1
    assert c.change_card(doc, {"method": "Mine"}).cells["method"].state == "by_reader" and c.get_card(doc).cells["method"].state == "by_reader"
    assert c.change_card(doc, {"method": None}).cells.keys() == {"Which optimiser?"}
    assert c.update_comparison(table.id, name="Renamed").columns == table.columns
    assert [(i.name, i.papers) for i in c.list_comparisons()] == [("Renamed", 2)] and c.get_comparison(table.id).rows[1].title == "Beta"
    assert c.export_comparison(table.id, "csv").filename == "Renamed.csv" and "| Paper |" in c.export_comparison(table.id).text
    c.delete_comparison(table.id)
    with pytest.raises(sdk.NotFoundError):
        c.get_comparison(table.id)
