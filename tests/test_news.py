"""The bell (docs/design/d22-news.md): which days, which papers, and what of the model's sentences can be kept."""
import datetime as dt
import threading

import pytest

from doc_explainer.api import ApiSettings
from doc_explainer.api.errors import ServiceError
from doc_explainer.api.schemas import NewsBody, NewsChanges, NewsSummaryBody, PaperBody, PlacementBody
from doc_explainer.api.service import DocumentApiService
from doc_explainer.core.common.ports import LLMError
from doc_explainer.core.news import choice, summary
from doc_explainer.core.news.periods import before, days, latest
from doc_explainer.core.research.models import ReadingSession
from doc_explainer.core.usage import scope
from doc_explainer.orchestrator import System, SystemConfig
from test_sdk_contract import PROTOCOLS, _close_services, make_app, sdk, sync_client  # noqa: F401 (the fixture closes the services)

from fakes import Brain, HashingEmbedder

D = dt.date.fromisoformat
NOW = dt.datetime(2026, 12, 22, 9, tzinfo=dt.timezone.utc).timestamp()              # a Tuesday
START, END = "2026-12-14", "2026-12-20"


# ----------------------------------------------------------------------------- the days
@pytest.mark.parametrize("every, today, start, end", [
    ("week", "2026-12-21", "2026-12-07", "2026-12-13"),         # Monday: the weekend is not listed yet
    ("week", "2026-12-22", "2026-12-14", "2026-12-20"),
    ("week", "2026-12-27", "2026-12-14", "2026-12-20"),
    ("half", "2026-12-24", "2026-12-17", "2026-12-20"),         # Thursday: Wednesday is not listed yet
    ("half", "2026-12-25", "2026-12-21", "2026-12-23"),
    ("half", "2026-12-28", "2026-12-21", "2026-12-23"),
    ("half", "2026-12-29", "2026-12-24", "2026-12-27"),
    ("week", "2027-01-05", "2026-12-28", "2027-01-03"),         # over the change of year
])
def test_the_last_period_that_is_over_and_listed(every, today, start, end):
    period = latest(every, D(today))
    assert period == (D(start), D(end)) and period[1] <= D(today) - dt.timedelta(days=2)
    assert days(period)[0] == D(start) and days(period)[-1] == D(end)
    assert all(a.weekday() == period[0].weekday() and b.weekday() == period[1].weekday() and b < period[0] for a, b in before(period)) and len(before(period)) == 4


# ----------------------------------------------------------------------------- the choice
def test_growth_is_only_said_when_chance_does_not_explain_it():
    assert choice.growth(18, 60) == {"new": 18, "usual": 15, "trend": "same"}
    assert choice.growth(60, 100)["trend"] == "more" and choice.growth(5, 100)["trend"] == "fewer"
    assert choice.growth(1, 0)["trend"] == "same" and choice.growth(9, 0)["trend"] == "more"
    assert choice.growth(None, 60) == {"new": None, "usual": None, "trend": ""} and choice.growth(7, None) == {"new": 7, "usual": None, "trend": ""}


def test_votes_and_comments_count_and_a_paper_counts_once():
    p = lambda i, v, c=0: {"arxiv_id": i, "title": i, "abstract": "", "votes": v, "comments": c}  # noqa: E731
    assert [x["arxiv_id"] for x in choice.discussed([p("a", 5), p("b", 3, 9), p("a", 8)])] == ["b", "a"]


# ----------------------------------------------------------------------------- the sentences
def test_a_sentence_needs_a_paper_of_the_list_and_numbers_that_paper_has():
    papers = [{"arxiv_id": "1", "title": "Fast", "abstract": "It is 3.50 times faster on 1,000 tasks."}, {"arxiv_id": "2", "title": "Slow", "abstract": "Uses 7 agents."}]
    say = lambda text, *names: {"text": text, "papers": list(names)}  # noqa: E731
    sentences, why = summary.read({"summary": [say("Two papers (P1, P2) look at speed.", "P1", "P2"), say("3.5 times faster on 1000 tasks.", "P1"), say("It uses 7 agents.", "P1"),
                                               say("Nobody knows.", "P9"), say("No paper."), "text", say(None, "P1")],
                                   "why": {"P1": "It is 99 times faster.", "P2": "Agents help each other.", "P3": "?"}}, papers)
    assert sentences == [{"text": "Two papers look at speed.", "papers": ["1", "2"]}, {"text": "3.5 times faster on 1000 tasks.", "papers": ["1"]}]
    assert why == {"2": "Agents help each other."}
    assert summary.read({"summary": "no", "why": []}, papers) == ([], {}) and summary.read({}, papers) == ([], {})


# ----------------------------------------------------------------------------- the service
class Writer(Brain):
    def __init__(self):
        super().__init__(script={})
        self.sent, self.fail, self.charges, self.during = [], False, [], None
        self.answer = {"summary": [{"text": "Agents work in teams.", "papers": ["P1"]}], "why": {"P1": "Teams without a leader."}}

    def ask_json(self, system, user, image=None):
        if system != summary.SYSTEM:
            return super().ask_json(system, user)
        self.sent.append(user)
        self.charges.append(scope.current_charge())
        if self.during:
            self.during()
        if self.fail:
            raise LLMError("the model is down")
        return self.answer


PAPERS = [{"arxiv_id": "2612.00001", "title": "Agent teams", "abstract": "Teams of agents.", "votes": 90, "comments": 5},
          {"arxiv_id": "2612.00002", "title": "Selective state space sequence modelling", "abstract": "state space sequence", "votes": 9},
          {"arxiv_id": "2612.00003", "title": "Cooking recipes with herbs", "abstract": "kitchen onions", "votes": 50},
          {"arxiv_id": "2612.00004", "title": "Secretly mine: state space sequence", "abstract": "state space", "votes": 8}]


@pytest.fixture
def service(tmp_path):
    brain = Writer()
    s = DocumentApiService(System(SystemConfig(data_dir=tmp_path / "system"), llm=brain, embedder=HashingEmbedder()), ApiSettings(data_dir=tmp_path / "api"))
    s.brain, s.system = brain, s._sys
    s._sys.news._clock = lambda: NOW
    s.mine = s.research.add_paper("me", PaperBody(title="State space sequence modelling of my secret topic")).id
    s.research.add_paper("me", PaperBody(title="Something of mine", arxiv_id="2612.00004"))
    yield s
    s.close()


def body(**more):
    return NewsBody(**{"start": START, "end": END, "papers": PAPERS, "counts": [{"area_id": "architectures", "new": 60, "before": 100}], "time_zone": "UTC", **more})


def code_of(call):
    with pytest.raises(ServiceError) as e:
        call()
    return e.value.code


def test_an_issue_from_due_to_read(service):
    due = service.news.news("me", "week", "UTC").due
    assert (due.start, due.end, len(due.days), len(due.before)) == (START, END, 7, 4) and due.areas[0].search and len(due.areas) == 8
    issue = service.news.make("me", body())
    assert issue.discussed.arxiv_id == "2612.00001" and issue.discussed.why == "Teams without a leader." and not issue.read
    assert [(p.arxiv_id, p.near_title) for p in issue.close] == [("2612.00002", "State space sequence modelling of my secret topic")]   # not the herbs, not what is in the list
    assert [s.text for s in issue.summary] == ["Agents work in teams."] and issue.titles == {"2612.00001": "Agent teams"} and issue.summary_state == "written"
    grown = {g.area_id: g for g in issue.growth}
    assert (grown["architectures"].usual, grown["architectures"].trend) == (25, "more") and grown["training"].new is None and issue.missing == ["growth"]
    assert "secret topic" not in service.brain.sent[0] and "Something of mine" not in service.brain.sent[0]
    assert (service.brain.charges[0].user_id, service.brain.charges[0].activity) == ("me", "news")
    service.research.enqueue("me", [service.mine])
    now = service.news.news("me", "week", "UTC")
    assert now.due is None and now.unread == 1 and now.next_paper.title.startswith("State space")
    assert service.news.news("me", "half", "UTC").due is None               # Thursday to Sunday were in it
    service.news.change("me", issue.id, NewsChanges(read=True))
    assert service.news.news("me").unread == 0


def test_the_same_days_twice_are_one_issue_and_one_request(service):
    gate, made = threading.Event(), []
    service.brain.during = lambda: gate.wait(5)
    threads = [threading.Thread(target=lambda: made.append(service.news.make("me", body()).id)) for _ in range(2)]
    [t.start() for t in threads]
    gate.set()
    [t.join() for t in threads]
    assert made[0] == made[1] and len(service.brain.sent) == 1


def test_a_deleted_issue_is_not_made_again_and_other_readers_see_nothing(service):
    issue = service.news.make("me", body())
    assert service.news.news("you").issues == [] and code_of(lambda: service.news.delete("you", issue.id)) == "news_not_found"
    service.news.delete("me", issue.id)
    now = service.news.news("me", "week", "UTC")
    assert now.issues == [] and now.due is None and now.unread == 0 and code_of(lambda: service.news.make("me", body())) == "news_not_due"
    assert code_of(lambda: service.news.change("me", issue.id, NewsChanges(read=True))) == "news_not_found"


def test_only_what_is_due_is_made(service):
    assert code_of(lambda: service.news.make("me", body(start="2026-12-07", end="2026-12-13"))) == "news_not_due"
    assert code_of(lambda: service.news.make("me", body(papers=None, counts=[]))) == "invalid_params"
    assert service.brain.sent == [] and service.news.news("me", "week", "UTC").due is not None         # it can be tried again


def test_without_the_papers_the_growth_is_shown_and_nothing_is_asked(service):
    issue = service.news.make("me", body(papers=None))
    assert issue.discussed is None and issue.missing == ["papers", "growth"] and issue.summary_state == "none" and service.brain.sent == []


def test_the_model_can_fail_and_be_asked_again(service):
    service.brain.fail = True
    issue = service.news.make("me", body())
    assert issue.summary_state == "missing" and issue.discussed.title == "Agent teams"
    assert code_of(lambda: service.news.write("me", issue.id, NewsSummaryBody())) == "processing_failed"
    service.brain.fail = False
    assert service.news.write("me", issue.id, NewsSummaryBody(language="Kannada")).summary_state == "written" and "Kannada" in service.brain.sent[-1]
    asked = len(service.brain.sent)
    service.news.write("me", issue.id, NewsSummaryBody())
    assert len(service.brain.sent) == asked                                 # it is there


def test_a_removed_issue_does_not_come_back_with_its_summary(service):
    service.brain.fail = True
    issue = service.news.make("me", body())
    service.brain.fail, service.brain.during = False, lambda: service.news.delete("me", issue.id)
    assert code_of(lambda: service.news.write("me", issue.id, NewsSummaryBody())) == "news_not_found"
    assert service.news.news("me").issues == []


def test_your_week_counts_only_these_days(service):
    inside, outside = NOW - 4 * 86400, NOW
    store = service.system.research.store
    store.add_session("me", ReadingSession(service.mine, inside, 1800))
    store.add_session("me", ReadingSession(service.mine, outside, 6000))
    service.system.research.clock = lambda: inside
    service.research.update_paper("me", service.mine, _status("read"))
    service.system.placements._clock = lambda: outside
    service.research.save_placement("me", service.mine, PlacementBody(kind="survey"))
    week = service.news.make("me", body()).week
    assert (week.minutes, week.finished, week.placed) == (30, ["State space sequence modelling of my secret topic"], 0)


def _status(value):
    from doc_explainer.api.schemas import PaperChanges
    return PaperChanges(status=value)


@pytest.mark.parametrize("protocol", PROTOCOLS)
def test_over_the_wire(tmp_path, protocol):
    app = make_app(tmp_path, brain=Writer())
    app.state.service._sys.news._clock = lambda: NOW
    client = sync_client(app, protocol)
    due = client.news(time_zone="UTC").due
    issue = client.make_news(due.start, due.end, papers=PAPERS, counts=[{"area_id": "training", "new": 3, "before": 12}], time_zone="UTC")
    assert issue.discussed.why and client.write_news(issue.id).id == issue.id and client.update_news(issue.id, True).read
    with pytest.raises(sdk.InvalidRequestError):
        client.make_news("2020-01-06", "2020-01-12", papers=[])
    client.delete_news(issue.id)
    assert client.news().issues == []
    with pytest.raises(sdk.NotFoundError):
        client.delete_news(issue.id)
