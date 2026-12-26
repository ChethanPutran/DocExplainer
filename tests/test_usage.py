"""What the model costs: read from the replies, kept with what it was for, and added up."""
import datetime as dt
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from zoneinfo import ZoneInfo

import pytest

from doc_explainer.core.common.ports import LLMFormatError
from doc_explainer.core.llm.wrappers.airouter import AIRouterWrapper
from doc_explainer.core.usage import Charge, UsageLedger, charged_to, current_charge, within
from doc_explainer.orchestrator.llm_client import LLMJsonClient
from fakes import Brain
from test_api import doc_id as register
from test_sdk_contract import PROTOCOLS, _close_services, make_app, sync_client  # noqa: F401 (the fixture closes the services)

NOON = dt.datetime(2026, 12, 26, 12, tzinfo=dt.timezone.utc).timestamp()
DAY = 86400


def no_prices(provider, model):
    return None


# ---------------------------------------------------------------- what a reply says
class Gateway:
    """Answers like AIRouter; ``reply`` is the text and ``usage`` what it reports (None = nothing)."""

    def __init__(self, reply='{"ok": true}', usage=None):
        self.bodies, outer = [], self

        class H(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.bodies.append(body)
                if body.get("stream"):
                    pieces = [{"choices": [{"index": 0, "delta": {"role": "assistant", "content": c}, "finish_reason": None}]} for c in reply]
                    if usage:           # some gateways repeat the figures: with the last piece and once more by themselves
                        pieces[-1]["usage"] = {**usage, "total_cost": 0.0}
                        pieces.append({"choices": [], "usage": usage})
                    data = "".join(f"data: {json.dumps({'id': 'x', 'object': 'chat.completion.chunk', 'created': 0, 'model': 'm', **p})}\n\n"
                                   for p in pieces) + "data: [DONE]\n\n"
                else:
                    data = json.dumps({"id": "x", "object": "chat.completion", "created": 0, "model": "m", **({"usage": usage} if usage else {}),
                                       "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": reply}}]})
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream" if body.get("stream") else "application/json")
                self.send_header("Content-Length", str(len(data.encode())))
                self.end_headers()
                self.wfile.write(data.encode())

            def log_message(self, *a):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_port}/v1"


@pytest.fixture
def ask(tmp_path):
    """(ledger, a function that gives a client of a gateway)"""
    ledger, started = UsageLedger(tmp_path / "usage.db", clock=lambda: NOON), []

    def client(**kw):
        gateway = Gateway(**kw)
        started.append(gateway)
        wrapper = AIRouterWrapper(model_name="m", api_key="k", base_url=gateway.url, max_tokens=100, max_retries=0, max_tokens_cap=400, token_retries=1)
        wrapper.provider = "airouter"
        return LLMJsonClient(wrapper, usage=ledger), gateway
    yield ledger, client
    for g in started:
        g.server.shutdown()
        g.server.server_close()


USAGE = {"prompt_tokens": 24, "completion_tokens": 14, "total_tokens": 38, "total_cost": 0.00019}


def test_the_reported_cost_is_recorded_for_answers_and_streams(ask):
    ledger, client = ask
    llm, gateway = client(usage=USAGE)
    with charged_to("u", "quiz", "d"):
        assert llm.ask_json("s", "u") == {"ok": True}
        assert "".join(llm.stream_text("s", "u")) == '{"ok": true}'
    assert gateway.bodies[1]["stream_options"] == {"include_usage": True}
    report = ledger.report("u", no_prices)
    assert report["total"] == {"cost": pytest.approx(0.00038), "estimated": 0, "requests": 2, "input_tokens": 48, "output_tokens": 28, "unpriced": 0}
    assert list(report["by_place"]) == [("d", "", "quiz")] and report["models"][0]["provider"] == "airouter"


def test_replies_that_are_thrown_away_were_paid_for_too(ask):
    ledger, client = ask
    llm, gateway = client(reply="not json", usage=USAGE)
    with charged_to("u", "knowledge", "d"), pytest.raises(LLMFormatError):
        llm.ask_json("s", "u")
    assert ledger.report("u", no_prices)["total"]["requests"] == len(gateway.bodies) == 2


def test_a_stream_without_figures_or_broken_off_is_estimated(ask):
    ledger, client = ask
    llm, _ = client(reply="x" * 40)
    with charged_to("u", "chat", "d"):
        assert len("".join(llm.stream_text("s" * 40, "u" * 40))) == 40
        broken = client(reply="y" * 40, usage=USAGE)[0].stream_text("s" * 40, "u" * 40)
        for _ in range(8):
            next(broken)
    broken.close()                                                          # outside: it still belongs to the reader
    total = ledger.report("u", lambda p, m: (1_000_000, 2_000_000))["total"]
    assert (total["requests"], total["input_tokens"], total["output_tokens"]) == (2, 40, 12)
    assert total["cost"] == total["estimated"] == 40 + 24
    assert ledger.report("u", no_prices)["total"]["unpriced"] == 2


def test_a_ledger_that_fails_does_not_stop_the_answer(ask):
    ledger, client = ask
    ledger.record = lambda *a: 1 / 0
    llm, _ = client(usage=USAGE)
    assert llm.ask_json("s", "u") == {"ok": True} and "".join(llm.stream_text("s", "u")) == '{"ok": true}'


def test_a_stream_keeps_its_reader_whatever_thread_takes_the_pieces():
    seen, closed = [], []

    def pieces():
        try:
            for n in range(3):
                seen.append(current_charge())
                yield n
        finally:
            closed.append(current_charge())
    charge = Charge("u", "chat", "d", "s")
    stream, got = within(charge, pieces()), []
    for _ in range(2):
        t = threading.Thread(target=lambda: got.append(next(stream)))
        t.start()
        t.join()
    stream.close()
    assert got == [0, 1] and seen == [charge] * 2 and closed == [charge] and current_charge() == Charge()


# ---------------------------------------------------------------- adding up
def test_days_begin_where_the_reader_is(tmp_path):
    at = [NOON - 3 * DAY]
    ledger = UsageLedger(tmp_path / "u.db", clock=lambda: at[0])
    for when, cost in ((NOON - 3 * DAY, 1.0), (NOON - 17 * 3600, 2.0), (NOON, 4.0)):         # 19:00 UTC on the 25th is the 26th in India
        at[0] = when
        ledger.record(Charge("u", "chat"), "p", "m", 1, 1, cost)
    ledger.record(Charge("other", "chat"), "p", "m", 1, 1, 100.0)
    india = ledger.report("u", no_prices, zone=ZoneInfo("Asia/Kolkata"))
    assert [(d["day"], d["cost"]) for d in india["days"]] == [("2026-12-23", 1), ("2026-12-24", 0), ("2026-12-25", 0), ("2026-12-26", 6)]
    assert [d["cost"] for d in ledger.report("u", no_prices, zone=dt.timezone.utc)["days"]] == [1, 0, 2, 4]
    today = ledger.report("u", no_prices, days=1, zone=dt.timezone.utc)
    assert today["total"]["cost"] == 4 and len(today["days"]) == 1 and today["since"] == NOON - 3 * DAY
    assert ledger.report("nobody", no_prices)["days"] == []


def test_what_is_left_of_a_balance(tmp_path):
    at = [NOON - 10 * DAY]
    ledger = UsageLedger(tmp_path / "u.db", clock=lambda: at[0])

    def spend(cost, user="u", provider="p", activity="chat"):
        ledger.record(Charge(user, activity), provider, "m", 1_000_000, 0, cost)
    assert ledger.balance("u", "p", no_prices) is None
    spend(1.0)
    at[0] += 1
    ledger.set_balance("p", 20.0)
    first = ledger.balance("u", "p", no_prices)
    assert first["left"] == 20.0                                            # what was spent before is in that figure already
    assert first["days_left"] is None                                       # one day says nothing about the next weeks
    at[0] = NOON - 5 * DAY
    spend(2.0)
    spend(3.0, user="other", activity="knowledge")                          # the account is one
    spend(None)                                                             # by its listed price: 1 dollar
    spend(50.0, provider="q")
    at[0] = NOON

    def prices(provider, model):
        return 1.0, 1.0
    b = ledger.balance("u", "p", prices)
    assert b["left"] == pytest.approx(first["left"] - 6) and b["given"] == 20.0 and b["given_at"] == NOON - 10 * DAY + 1
    assert b["a_day"] == pytest.approx(0.7) and b["days_left"] == pytest.approx(b["left"] / 0.7)
    assert b["a_question"] == pytest.approx(4 / 3) and b["questions_left"] == int(b["left"] / (4 / 3))
    left = b["left"]
    ledger.set_balance("p", left - 2.5)
    assert ledger.balance("u", "p", prices)["elsewhere"] == pytest.approx(2.5)
    at[0] = NOON + 1
    ledger.set_balance("p", 100.0)                                          # credits were bought
    assert ledger.balance("u", "p", prices)["elsewhere"] is None
    ledger.set_balance("p", None)
    assert ledger.balance("u", "p", prices) is None


# ---------------------------------------------------------------- the service
class Paid(Brain):
    """Writes a line in the ledger for each request, as the real client does."""
    ledger = None

    def _pay(self):
        self.ledger.record(current_charge(), "airouter", "m", 10, 5, 0.01)

    def ask_json(self, system, user):
        self._pay()
        return super().ask_json(system, user)

    def stream_text(self, system, user, image=None):
        self._pay()
        yield from super().stream_text(system, user, image)


@pytest.mark.parametrize("protocol", PROTOCOLS)
def test_spending_is_shown_by_document_conversation_and_activity(tmp_path, protocol):
    config = tmp_path / "llm.yaml"
    config.write_text("llm:\n  provider: airouter\n")
    brain = Paid()
    app = make_app(tmp_path, brain, llm_config_path=str(config))
    brain.ledger = app.state.service._sys.usage
    client = sync_client(app, protocol)
    book = register(client._http)
    session = client.create_session(book, "First questions")
    gone = client.create_session(book, "To delete")
    for s in (session, session, gone):
        for _ in client.chat_stream(book, "What is ATP?", session_id=s.id):
            pass
    client.summarize_session(book, session.id)
    client.delete_session(book, gone.id)
    client.start_diagnostic(book)
    report = client.usage(time_zone="Asia/Kolkata")
    doc, = report.documents
    parts = {(p.kind, p.title or p.activity): p.requests for p in doc.parts}
    assert parts == {("session", "First questions"): 3, ("deleted_session", ""): 1, ("activity", "knowledge"): parts[("activity", "knowledge")],
                     ("activity", "quiz"): 1}
    assert doc.doc_id == book and doc.title and doc.requests == report.total.requests == sum(parts.values())
    assert {a.activity for a in report.activities} == {"chat", "summary", "knowledge", "quiz"} and parts[("activity", "knowledge")] >= 3
    assert report.total.cost == pytest.approx(0.01 * report.total.requests) == pytest.approx(report.days[-1].cost)
    assert report.logs_url.startswith("https://www.airouter.in/") and report.balance is None

    client.set_balance(5)
    time.sleep(0.01)
    list(client.chat_stream(book, "And now?", session_id=session.id))
    assert client.usage().balance.left == pytest.approx(4.99) and client.usage().balance.questions_left == 499
    client.set_balance(None)
    assert client.usage().balance is None

    client.delete_document(book)
    after = client.usage(days=30)
    assert [(d.kind, d.title, d.parts) for d in after.documents] == [("deleted", "", [])] and after.total.requests == report.total.requests + 1
