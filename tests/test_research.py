"""The research journey without the API: storage, the graph of papers, time and progress."""
import datetime as dt

import pytest

from doc_explainer.core.research import ResearchError, ResearchService, SqliteResearchStore, difficulty, graph
from doc_explainer.core.research.estimate import base_minutes, personal_factor
from doc_explainer.core.research.models import Depth, Paper, ReadingSession, Status

NOW = dt.datetime(2026, 12, 23, 12).timestamp()         # a Wednesday
DAY = 86400


@pytest.fixture
def research(tmp_path):
    return ResearchService(SqliteResearchStore(tmp_path / "research.db"), clock=lambda: NOW)


def add(research, *titles, user="u"):
    return [research.add_paper(user, t)["id"] for t in titles]


def needs(research, paper, *prerequisites, **kw):
    for p in prerequisites:
        research.set_dependency("u", paper, p, **kw)


def ready(research, paper):
    return research.paper("u", paper)["paper"]["readiness"]


# ---------------------------------------------------------------- papers
def test_a_paper_exists_once_however_it_is_found(research):
    first = research.add_paper("u", "Attention Is All You Need", arxiv_id="arXiv:1706.03762v5")
    assert first["arxiv_id"] == "1706.03762" and first["url"].endswith("/abs/1706.03762")
    assert research.add_paper("u", "Attention is all you need!", authors="Vaswani")["id"] == first["id"]
    again = research.add_paper("u", "Another title", arxiv_id="1706.03762v7", doi="https://doi.org/10.1/ABC", doc_id="d1", words=9000)
    assert again["id"] == first["id"] and again["title"] == "Attention Is All You Need" and again["authors"] == "Vaswani"
    assert (again["doi"], again["doc_id"], again["words"]) == ("10.1/abc", "d1", 9000)
    other = research.add_paper("u", "Attention is all you need", arxiv_id="2001.00001")      # same title, another id
    assert other["id"] != first["id"]
    with pytest.raises(ResearchError) as e:
        research.update_paper("u", other["id"], arxiv_id="1706.03762")
    assert e.value.code == "paper_exists" and len(research.papers("u")) == 2


def test_readers_do_not_see_each_others_papers(research):
    mine, = add(research, "Mine")
    theirs, = add(research, "Mine", user="v")
    assert mine != theirs and len(research.papers("v")) == 1
    for call in (lambda: research.paper("v", mine), lambda: research.set_dependency("v", theirs, mine),
                 lambda: research.enqueue("v", [mine]), lambda: research.delete_paper("v", mine)):
        with pytest.raises(ResearchError) as e:
            call()
        assert e.value.code == "paper_not_found"


def test_deleting_the_document_keeps_the_paper_and_deleting_the_paper_frees_the_others(research):
    a, b = add(research, "A", "B")
    needs(research, b, a)
    research.add_paper("u", "A", doc_id="d1")
    research.forget_document("d1")
    assert research.paper("u", a)["paper"]["doc_id"] == "" and ready(research, b) == "blocked"
    research.delete_paper("u", a)
    assert ready(research, b) == "ready" and research.paper("u", b)["prerequisites"] == []


# ---------------------------------------------------------------- the graph
def test_a_cycle_is_refused_and_the_message_names_the_papers(research):
    a, b, c = add(research, "A", "B", "C")
    needs(research, b, a)
    needs(research, c, b, strength="optional")                       # weak dependencies count too
    with pytest.raises(ResearchError) as e:
        research.set_dependency("u", a, c)
    assert e.value.code == "dependency_cycle" and "“C” → “B” → “A”" in str(e.value)
    assert research.paper("u", a)["prerequisites"] == []
    with pytest.raises(ResearchError):
        research.set_dependency("u", a, a)
    research.set_dependency("u", a, c, state="suggested")            # a suggestion is not part of the graph
    with pytest.raises(ResearchError):
        research.set_dependency("u", a, c, state="accepted")         # until someone tries to accept it


def test_only_accepted_required_unwaived_prerequisites_block(research):
    a, b, c, d = add(research, "A", "B", "C", "D")
    needs(research, d, a, strength="recommended")
    needs(research, d, b, state="suggested")
    assert ready(research, d) == "ready"
    needs(research, d, c)
    assert research.paper("u", d)["paper"]["blocked_by"] == [c]
    research.set_dependency("u", d, c, waived=True)
    assert ready(research, d) == "ready"
    research.set_dependency("u", d, c, waived=False)
    research.update_paper("u", c, status="skimmed")
    assert ready(research, d) == "blocked"                           # skimming does not unlock
    research.update_paper("u", c, status="read")
    assert ready(research, d) == "ready" and ready(research, c) == "completed"
    research.update_paper("u", c, status="in_progress")              # completed by mistake
    assert ready(research, d) == "blocked" and research.paper("u", c)["paper"]["completed_at"] == 0


def test_reading_order_respects_every_path_even_through_papers_left_out():
    needed = {"d": ["b", "c"], "b": ["a"], "c": ["a"], "e": ["x"], "x": ["d"]}
    order = graph.reading_order(["e", "d", "c", "b", "a"], needed, key=lambda i: i)
    assert order == ["a", "b", "c", "d", "e"]
    assert graph.reading_order(["b", "c", "a"], needed, key=lambda i: {"c": 0}.get(i, 1)) == ["a", "c", "b"]
    assert graph.unlock_counts(needed, {}) == {"a": 5, "b": 3, "c": 3, "d": 2, "x": 1}


# ---------------------------------------------------------------- the queue
def test_the_queue_keeps_the_readers_order_and_never_changes_a_dependency(research):
    a, b, c = add(research, "A", "B", "C")
    needs(research, b, a)
    assert [q["paper"]["id"] for q in research.enqueue("u", [b, a])] == [a, b]
    research.update_paper("u", c, priority="high")
    research.enqueue("u", [c, a])
    queue = research.reorder("u", [b])
    assert [q["paper"]["id"] for q in queue] == [b, a, c]
    assert queue[0]["read_first"] == [a] and [q["recommended_rank"] for q in queue] == [3, 2, 1]
    assert research.paper("u", b)["prerequisites"][0]["prerequisite_id"] == a
    assert queue[0]["paper"]["status"] == "queued"
    assert [q["paper"]["id"] for q in research.dequeue("u", b)] == [a, c]
    assert research.paper("u", b)["paper"]["status"] == "not_started"
    research.update_paper("u", a, status="understood")
    assert [q["paper"]["id"] for q in research.queue("u")] == [c]
    with pytest.raises(ResearchError):
        research.reorder("u", [a])


def test_a_change_that_fails_half_way_changes_nothing(research):
    a, b = add(research, "A", "B")
    with pytest.raises(ResearchError):
        research.enqueue("u", [a, "missing"])
    assert research.queue("u") == []
    c = research.add_collection("u", "SSM")
    with pytest.raises(ResearchError):
        research.update_collection("u", c["id"], name="Renamed", paper_ids=[b, "missing"])
    assert research.collections("u")[0]["name"] == "SSM"


# ---------------------------------------------------------------- collections, time, progress
def test_a_paper_in_two_collections_counts_once_overall(research):
    a, b, s = add(research, "A", "B", "Skipped")
    one = research.add_collection("u", "One", objective="learn", target_date="2027-01-31")
    two = research.add_collection("u", "Two")
    research.update_collection("u", one["id"], paper_ids=[b, a, s])
    research.update_collection("u", two["id"], paper_ids=[a])
    research.update_paper("u", a, status="read")
    research.update_paper("u", s, status="skipped")
    first, second = research.collections("u")
    assert first["paper_ids"] == [b, a, s] and first["target_date"] == "2027-01-31"
    assert (first["progress"]["total"], first["progress"]["percent"], first["progress"]["skipped"]) == (2, 50.0, 1)
    assert second["progress"]["percent"] == 100.0
    overall = research.progress("u")
    assert (overall["total"], overall["completed"], overall["remaining"]) == (2, 1, 1)
    research.delete_collection("u", one["id"])
    assert len(research.papers("u")) == 3
    with pytest.raises(ResearchError):
        research.update_collection("u", two["id"], target_date="soon")


def test_a_collection_knows_its_recommended_order_and_what_stands_too_early(research):
    a, b, c, d = add(research, "A", "B", "C", "D")
    needs(research, c, b)
    needs(research, b, a)
    research.update_paper("u", d, priority="high")
    k = research.add_collection("u", "Topic")["id"]
    view = research.update_collection("u", k, paper_ids=[c, a, d])          # c builds on a through b, which is not in the collection
    assert view["recommended_order"] == [d, a, c] and view["read_first"] == {c: [a]} and view["paper_ids"] == [c, a, d]
    view = research.update_collection("u", k, paper_ids=view["recommended_order"])
    assert view["paper_ids"] == [d, a, c] and view["read_first"] == {}
    research.update_collection("u", k, paper_ids=[c, a])
    research.update_paper("u", a, status="read")
    assert research.collections("u")[0]["read_first"] == {}                 # nothing to warn about any more


def test_time_spent_weekly_activity_and_projection(research):
    a, b = add(research, "A", "B")
    research.store.save_paper("u", Paper(id=a, title="A", words=1800))          # 10 minutes at normal depth
    research.store.save_paper("u", Paper(id=b, title="B", words=18000))         # 100 minutes
    assert research.progress("u")["projected_date"] == ""                       # nothing to judge by yet
    for ago, minutes in ((0, 20), (7, 30), (13.9, 20), (300, 500)):
        research.store.add_session("u", ReadingSession(b, NOW - ago * DAY, minutes * 60))
    p = research.progress("u")
    assert p["spent_minutes"] == 570 and p["weekly_minutes"][-3:] == [20, 30, 20]
    assert p["remaining_minutes"] == 10                                         # B took longer than estimated: not negative
    assert p["projected_date"] == "2026-12-25"                                  # 70 minutes in 14 days: 5 a day, 10 left


def test_estimates_follow_length_depth_difficulty_and_the_readers_own_speed():
    paper = Paper(id="p", title="P", words=1800)
    assert base_minutes(paper) == 10
    paper.depth, paper.difficulty = Depth.DEEP, 1.5
    assert round(base_minutes(paper), 1) == 38.6
    assert personal_factor([(10, 20), (10, 20)]) == 1.0                         # too little history
    assert personal_factor([(10, 20), (10, 15), (10, 90)]) == 2.0
    assert personal_factor([(10, 100)] * 3) == 2.5
    prose = "the model reads the text and answers the question " * 40
    assert difficulty(prose) == 1.0 < difficulty(prose + "x_t = α ∑ β_i + ∇ f(x) = 0 " * 40) <= 2.0


def test_the_readers_speed_changes_the_estimate_of_the_next_paper(research):
    ids = add(research, "A", "B", "C", "D")
    for i in ids:
        research.store.save_paper("u", Paper(id=i, title=i, words=1800))
    for i in ids[:3]:
        research.store.add_session("u", ReadingSession(i, NOW, 15 * 60))
        research.update_paper("u", i, status=Status.READ.value)
    assert research.paper("u", ids[3])["paper"]["estimated_minutes"] == 15


def test_reading_starts_a_waiting_paper_but_does_not_reopen_a_finished_one(research):
    waiting, paused, finished = add(research, "A", "B", "C")
    research.enqueue("u", [waiting])
    research.update_paper("u", paused, status="paused")
    research.update_paper("u", finished, status="read")
    assert [research.add_reading_time("u", i, 60)["status"] for i in (waiting, paused, finished)] == ["in_progress", "in_progress", "read"]
    assert research.queue("u")[0]["paper"]["id"] == waiting and research.progress("u")["spent_minutes"] == 3
    with pytest.raises(ResearchError):
        research.add_reading_time("someone else", waiting, 60)


def test_a_week_begins_when_it_does_for_the_reader(tmp_path):
    from zoneinfo import ZoneInfo
    monday_in_india = dt.datetime(2026, 12, 27, 19, 0, tzinfo=dt.timezone.utc).timestamp()          # 00:30 on the 28th there
    now = [monday_in_india - 3600]
    research = ResearchService(SqliteResearchStore(tmp_path / "r.db"), clock=lambda: now[0])
    a, = add(research, "A")
    research.add_reading_time("u", a, 600)
    now[0] = monday_in_india
    c = research.add_collection("u", "C")["id"]
    research.update_collection("u", c, paper_ids=[a])
    for zone, weeks in (("Asia/Kolkata", [10.0, 0.0]), ("UTC", [0.0, 10.0])):
        assert research.progress("u", ZoneInfo(zone))["weekly_minutes"][-2:] == weeks
        assert research.collections("u", ZoneInfo(zone))[0]["progress"]["weekly_minutes"][-2:] == weeks
