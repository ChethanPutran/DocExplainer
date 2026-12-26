"""The daily review: when a concept is due, one session over all documents, the export for Anki (docs/design/d13-daily-review.md, section 7)."""
import csv
from datetime import datetime, timezone
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import pytest

from doc_explainer.api import ApiSettings
from doc_explainer.api.schemas import ReviewQuestionsBody
from doc_explainer.api.service import DocumentApiService
from doc_explainer.core.common.learner import Evidence, EvidenceKind
from doc_explainer.core.learner.anki import Card, to_text
from doc_explainer.core.learner.schedule import INTERVALS, review
from doc_explainer.core.usage import scope
from doc_explainer.orchestrator import System, SystemConfig
from doc_explainer.orchestrator.review import _mixed

from fakes import Brain, HashingEmbedder, c

DAY, UTC = 86400.0, timezone.utc
START = datetime(2026, 3, 2, 12, tzinfo=UTC).timestamp()


# ----------------------------------------------------------------------------- the schedule
def at(day, hour=12):
    return START + day * DAY + (hour - 12) * 3600


@pytest.mark.parametrize("answers,interval", [
    ([], 1), ([(0, True)], 3), ([(0, True), (3, True)], 7), ([(0, True), (3, True), (10, True)], 16),
    ([(0, True), (3, True), (10, False)], 1), ([(0, True), (3, False), (4, True)], 3),
    ([(d, True) for d in range(9)], 60)])
def test_each_right_answer_in_a_row_moves_the_next_review_further_away(answers, interval):
    r = review([(at(d), ok) for d, ok in answers], at(0), at(20), UTC)
    assert r.interval == interval and r.last_seen == at(answers[-1][0] if answers else 0)


def test_right_answers_on_one_day_count_once_and_the_day_is_the_readers():
    three = [(at(0, h), True) for h in (9, 12, 23)]
    assert review(three, 0, at(0), UTC).interval == INTERVALS[1]
    assert review(three, 0, at(0), ZoneInfo("Asia/Kolkata")).interval == INTERVALS[2]          # there, 23:00 UTC is the next day
    assert review([(at(0, 9), False), (at(0, 10), True), (at(0, 11), True)], 0, at(0), UTC).interval == INTERVALS[1]


def test_it_is_due_from_midnight_and_then_60_percent_are_left():
    answers = [(at(0, 23), True)]
    before, on = review(answers, 0, at(2, 23.9), UTC), review(answers, 0, at(3, 0), UTC)
    assert not before.due and before.retention > 0.6 and on.due and on.retention == pytest.approx(0.6)
    assert on.due_at == at(3, 0) and review(answers, 0, at(0, 23.5), UTC).retention == 1


# ----------------------------------------------------------------------------- over the reader's documents
WORDS = ("candle", "river", "marble", "violin", "saffron", "glacier", "lantern")


def script(prefix, *extra):
    return {"concepts": [*(c(f"{prefix} {w}", "defines", definition=f"What {prefix} says about a {w}.") for w in WORDS), *extra], "relations": []}


SHARED = "One thing that all of them explain in the same words."
SCRIPT = {"Alpha": script("alpha", c("shared", "defines", definition=SHARED)), "Beta": script("beta", c("shared", "defines", definition=SHARED)),
          "Gamma": script("gamma", c("vague")), "Later": {"concepts": [c("secret", "defines", definition="Only told at the end.")], "relations": []}}


@pytest.fixture
def now():
    return SimpleNamespace(t=START)


@pytest.fixture
def service(tmp_path, now):
    system = System(SystemConfig(data_dir=tmp_path / "system"), llm=Brain(SCRIPT), embedder=HashingEmbedder())
    system.tracker.clock = system.quiz.clock = lambda: now.t
    s = DocumentApiService(system, ApiSettings(data_dir=tmp_path / "api"))
    yield s
    s.close()


def add(service, tmp_path, *titles, user="u"):
    ids = []
    for title in titles:
        path = tmp_path / f"{title}-{user}.md"
        path.write_text(f"# {title}\n\n{title} is about {title} ideas, by {user}.\n\n## Later\n\nLATERTEXT: a secret idea is told here.\n", encoding="utf-8")
        d = f"{title.lower()}-{user}"
        service._sys.ingest(path, d)
        service._registry.add(d, {"doc_id": d, "user_id": user, "title": title, "filename": path.name, "uploaded_at": "2026-03-01"})
        service._sys.tracker.advance_position(user, d, service._sys.structure(d).nodes[1].ordinal + 1)
        ids.append(d)
    return ids


def cid(service, doc, name):
    return next(x.id for x in service._sys.knowledge_store.concepts(doc) if x.name == name)


def show(service, doc, *names, correct=True, user="u"):
    for name in names:
        service._sys.tracker.record(user, doc, Evidence(EvidenceKind.QUIZ_ANSWER, [cid(service, doc, name)], correct=correct))


def item(service, now, doc, name):
    return next((i for i in service.learning.review("u", doc, 200, "UTC", now.t).items if i.name == name), None)


def today(service, now, user="u"):
    return service.learning.daily_review(user, "UTC", now.t)


def questions(service, now, user="u", **kw):
    return service.learning.review_questions(user, ReviewQuestionsBody(time_zone="UTC", **kw), now.t).questions


def quiz_prompts(service):
    return [user for system, user in service._sys.llm.calls if "multiple-choice" in system]


def test_asking_about_a_concept_does_not_postpone_its_review(service, now, tmp_path):
    [a] = add(service, tmp_path, "Alpha")
    show(service, a, "alpha river")
    before = item(service, now, a, "alpha river").due_at
    now.t += DAY
    for _ in range(3):
        service._sys.learner.question_asked("u", a, "what is alpha river?", [cid(service, a, "alpha river")])
    assert item(service, now, a, "alpha river").due_at == before


def test_what_was_only_asked_about_is_due_the_next_day_and_what_was_only_read_never(service, now, tmp_path):
    [a] = add(service, tmp_path, "Alpha")
    service._sys.learner.question_asked("u", a, "what is it?", [cid(service, a, "alpha river")])
    service._sys.learner.read_section("u", a, [cid(service, a, "alpha marble")])
    assert not item(service, now, a, "alpha river").due and item(service, now, a, "alpha marble") is None
    now.t += DAY
    assert item(service, now, a, "alpha river").due


def test_an_answer_counts_for_its_concept_not_for_those_it_only_reached_in_the_graph(service, now, tmp_path):
    [a] = add(service, tmp_path, "Alpha")
    one, two = cid(service, a, "alpha river"), cid(service, a, "alpha marble")
    service._sys.tracker.graph = SimpleNamespace(prerequisites_of=lambda d, x: [(two, 1.0)] if x == one else [], dependents_of=lambda d, x: [])
    show(service, a, "alpha river")
    assert service._sys.learner_store.get_beliefs("u", a, [two])[two].evidence == 1            # it did reach it
    assert item(service, now, a, "alpha river") and item(service, now, a, "alpha marble") is None


def fifteen(service, now, tmp_path):
    docs = add(service, tmp_path, "Alpha", "Beta", "Gamma")
    for d in docs:
        show(service, d, *(f"{d.split('-')[0]} {w}" for w in WORDS))
    now.t += 3 * DAY
    return docs


def test_one_document_and_all_agree_and_the_rest_waits(service, now, tmp_path):
    docs = fifteen(service, now, tmp_path)
    r = today(service, now)
    assert (r.due, r.today, len(r.items)) == (21, 15, 21) and {i.title for i in r.items} == {"Alpha", "Beta", "Gamma"}
    single = {(d, i.concept_id): (i.due_at, i.retention) for d in docs for i in service.learning.review("u", d, 200, "UTC", now.t).items}
    assert {(i.doc_id, i.concept_id): (i.due_at, i.retention) for i in r.items} == single


def test_fifteen_questions_from_three_documents_are_three_calls(service, now, tmp_path):
    fifteen(service, now, tmp_path)
    charges, ask = [], service._sys.llm.ask_json
    service._sys.llm.ask_json = lambda *a: (charges.append(scope._current.get()), ask(*a))[1]
    asked, have = [], []
    for _ in range(3):
        batch = questions(service, now, have=have)
        assert len(batch) == 5
        asked, have = asked + batch, have + [q.id for q in batch[-2:]]
        for q in batch[:-2]:
            assert service.learning.answer("u", q.doc_id, q.id, 0).explanation == "because"     # some are answered, two are still there
    assert len(quiz_prompts(service)) == 3 and len({(q.doc_id, q.concept_id) for q in asked}) == 15
    assert all(x.doc_id != y.doc_id for x, y in zip(asked, asked[1:]))
    for q in asked:                                                 # a question never lands in another document
        assert q.concept.startswith(q.doc_id.split("-")[0]) and q.title.lower() == q.doc_id.split("-")[0] and q.page == 1
    assert {(x.activity, x.user_id) for x in charges} == {("quiz", "u")}
    assert questions(service, now, have=have) == []                 # that was today's


def test_questions_that_were_not_reached_are_kept_and_the_limit_is_for_the_day(service, now, tmp_path):
    fifteen(service, now, tmp_path)
    first = questions(service, now)
    assert {q.id for q in questions(service, now)} == {q.id for q in first} and len(quiz_prompts(service)) == 1     # stopped, and started again
    for q in first:
        service.learning.answer("u", q.doc_id, q.id, 0)
    assert (today(service, now).due, today(service, now).today) == (16, 10)
    now.t += DAY
    assert today(service, now).today == 15


def test_a_question_answered_wrongly_comes_back_as_it_was(service, now, tmp_path):
    [a] = add(service, tmp_path, "Alpha")
    show(service, a, "alpha river")
    now.t += 3 * DAY
    [q] = questions(service, now)
    r = service.learning.answer("u", a, q.id, next(i for i, o in enumerate(q.options) if o != "right"))
    assert not r.correct and "alpha" in r.passage.lower() and r.page == 1
    assert today(service, now).due == 0
    now.t += DAY
    [again] = questions(service, now)
    assert (again.question, again.options) == (q.question, q.options) and again.id != q.id and len(quiz_prompts(service)) == 1
    assert service.learning.answer("u", a, again.id, again.options.index("right")).correct
    now.t += 3 * DAY
    questions(service, now)
    assert len(quiz_prompts(service)) == 2                          # known now: a new question


def test_the_same_concept_is_asked_once_and_the_answer_counts_in_both(service, now, tmp_path):
    a, b = add(service, tmp_path, "Alpha", "Beta")
    show(service, a, "shared")
    show(service, b, "shared")
    show(service, b, "shared")
    now.t += 3 * DAY
    r = today(service, now)
    assert (r.due, r.items[0].doc_id) == (1, b)                      # the one with the most evidence
    [q] = questions(service, now)
    service.learning.answer("u", b, q.id, q.options.index("right"))
    assert today(service, now).due == 0 and not item(service, now, a, "shared").due
    linked = service._sys.learner_store.events("u", a)[-1]["payload"]
    assert linked["linked"] == b and service._sys.learner_store.reviewed("u") == [now.t]        # one question of the day, not two


def test_nothing_after_the_reading_position_is_used(service, now, tmp_path):
    [a] = add(service, tmp_path, "Alpha")
    show(service, a, "alpha river", "secret")
    now.t += 3 * DAY
    assert [q.concept for q in questions(service, now)] == ["alpha river"]
    assert not any("LATERTEXT" in p or "Only told at the end" in p for p in quiz_prompts(service))
    service._sys.learner_store._db.execute("DELETE FROM positions")                             # never said how far they are: up to that section
    questions(service, now, anyway=True)
    assert not any("LATERTEXT" in p for p in quiz_prompts(service)[:1])


def test_two_readers_have_two_lists(service, now, tmp_path):
    [a], [b] = add(service, tmp_path, "Alpha"), add(service, tmp_path, "Alpha", user="v")
    show(service, a, "alpha river")
    now.t += 3 * DAY
    assert today(service, now).due == 1 and today(service, now, "v").due == 0 and questions(service, now, "v") == []
    [q] = questions(service, now)
    assert len(questions(service, now, "v", have=[q.id])) == 0
    assert b not in service.learning.export_review("u").text


def test_nothing_due_says_when_and_can_be_practised_anyway(service, now, tmp_path):
    [a] = add(service, tmp_path, "Alpha")
    assert today(service, now).model_dump() == {"due": 0, "today": 0, "items": [], "next_due_at": None}
    show(service, a, "alpha river", "alpha marble")
    now.t += DAY
    assert today(service, now).next_due_at == datetime(2026, 3, 5, tzinfo=UTC).timestamp()
    assert questions(service, now) == [] and len(questions(service, now, anyway=True)) == 2
    show(service, a, "alpha marble")
    assert [q.concept for q in questions(service, now, anyway=True)] == ["alpha river"]        # the other one was asked today


def test_a_document_without_a_graph_or_deleted_has_nothing_to_review(service, now, tmp_path):
    a, b = add(service, tmp_path, "Alpha", "Beta")
    show(service, a, "alpha river")
    show(service, b, "beta river")
    now.t += 3 * DAY
    service._sys.remove(a)
    assert [i.doc_id for i in today(service, now).items] == [b]


@pytest.mark.parametrize("docs,expected", [("aaabbb", "ababab"), ("aaab", "abaa"), ("abbb", "babb"), ("aabbbb", "babbab")])
def test_questions_of_one_document_are_kept_apart_where_possible(docs, expected):
    out = "".join(i.doc_id for i in _mixed([SimpleNamespace(doc_id=d) for d in docs]))
    pairs = sum(x == y for x, y in zip(out, out[1:]))
    assert sorted(out) == sorted(docs) and pairs == sum(x == y for x, y in zip(expected, expected[1:]))


# ----------------------------------------------------------------------------- Anki
def read(text):
    return list(csv.reader((line for line in text.splitlines(keepends=True) if not line.startswith("#")), delimiter="\t"))


def test_the_anki_file_survives_tabs_quotes_and_line_breaks():
    back = 'A "quoted"\tword\nand a second line'
    [row] = read(to_text([Card("d\nx", "x", back, "My  Book")]))
    assert row[1:] == ["x", back, "My-Book"]
    assert to_text([Card("d\nx", "x", "new", "t")]).splitlines()[-1].split("\t")[0] == row[0]    # another definition, the same card


def test_the_export_has_the_concepts_met_so_far_and_says_what_it_leaves_out(service, now, tmp_path):
    [_, g] = add(service, tmp_path, "Alpha", "Gamma")
    out = service.learning.export_review("u", g)
    rows = read(out.text)
    assert (out.cards, out.left_out, len(rows)) == (7, 1, 7) and out.filename == "Gamma - Anki.txt"
    assert rows[0][1:] == ["gamma candle", "What gamma says about a candle.\n\n(Gamma)", "Gamma"] and "secret" not in out.text
    assert service.learning.export_review("u", g).text == out.text and service.learning.export_review("u").cards == 15
    assert not quiz_prompts(service)
