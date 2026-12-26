"""Settings > Usage: what it shows of a report and what it asks the server."""
import datetime as dt

from PySide6.QtWidgets import QInputDialog

from doc_explainer_sdk import UsageReport
from doc_explainer_ui.gui.utils import clock
from doc_explainer_ui.gui.windows.usage_page import SpendingChart, UsagePage, count, money


def amount(cost, requests=1, **more):
    return {"cost": cost, "requests": requests, "input_tokens": 1500, "output_tokens": 300, **more}


def report(days=3, **more):
    first = dt.date(2026, 12, 26) - dt.timedelta(days=days - 1)
    return UsageReport.model_validate({
        "since": 1798000000.0, "total": amount(1.5, 12), "provider": "airouter", "logs_url": "https://x/logs", "credits_url": "https://x/credits",
        "days": [{"day": (first + dt.timedelta(days=n)).isoformat(), **amount(float(n))} for n in range(days)],
        "documents": [{"kind": "document", "doc_id": "d", "title": "Attention", **amount(1.2, 10), "parts": [
            {"kind": "session", "session_id": "s", "title": "First questions", **amount(1.0, 8)},
            {"kind": "activity", "activity": "knowledge", **amount(0.2, 2, estimated=0.2)}]},
            {"kind": "deleted", **amount(0.3, 2)}],
        "activities": [{"activity": "chat", **amount(1.5)}], "models": [{"provider": "airouter", "model": "m", **amount(0.0, unpriced=1)}], **more})


def rows(item):
    return [(item.child(i).text(0), item.child(i).text(1)) for i in range(item.childCount())]


class Client:
    def __init__(self, answer=None):
        self.asked, self.balance, self.answer = [], [], answer or report()

    def usage(self, days, time_zone):
        self.asked.append((days, time_zone))
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer

    def set_balance(self, value):
        self.balance.append(value)


def test_small_amounts_are_not_shown_as_nothing():
    assert [money(v) for v in (0, 0.00001, 0.00019, 0.25, 1234.5)] == ["$0", "under $0.0001", "$0.0002", "$0.2500", "$1,234.50"]
    assert [count(n) for n in (999, 1500, 999_960, 2_300_000)] == ["999", "1.5K", "1.0M", "2.3M"]


def test_spending_is_listed_by_document_with_its_conversations(qapp):
    page = UsagePage(Client())
    page.show_report(report())
    assert page.total.text() == "$1.50" and "12 requests, 1.5K tokens read" in page.details.text()
    root = page.tree.invisibleRootItem()
    assert rows(root) == [("Attention", "$1.20"), ("Deleted documents", "$0.3000")]
    assert rows(root.child(0)) == [("Conversation: First questions", "$1.00"), ("Knowledge graph", "about $0.2000")]
    page.view.setCurrentIndex(1)
    assert rows(root) == [("Questions and explanations", "$1.50")]
    page.view.setCurrentIndex(2)
    assert rows(root) == [("m  (airouter)", "not known")]


def test_what_is_estimated_or_missing_is_said(qapp):
    page = UsagePage(Client())
    page.show_report(report(total=amount(1.0, 3, estimated=0.4, unpriced=1)))
    assert page.total.text() == "about $1.00" and "$0.4000 of it is estimated" in page.details.text() and "1 request is not known" in page.details.text()
    page.show_report(UsageReport())
    assert page.total.text() == "$0" and "next question" in page.status.text() and page.logs_page.isHidden()


def test_what_is_left_is_told_and_can_be_corrected(qapp, pump, monkeypatch):
    client = Client()
    page = UsagePage(client)
    page.show_report(report())
    assert "Enter it once" in page.left.text() and page.forget.isHidden()
    balance = {"given": 20.0, "given_at": 1798000000.0, "left": 14.0, "a_day": 0.7, "days_left": 20.4, "a_question": 0.01, "questions_left": 1400,
               "elsewhere": 2.5}
    page.show_report(report(balance=balance))
    text = page.left.text()
    assert "About $14.00 left" in text and "about 20 days" in text and "about 1,400 questions" in text and "$2.50 was spent outside" in text
    page.show_report(report(balance={**balance, "left": -1.0, "elsewhere": None}))
    assert "Nothing should be left" in page.left.text() and "days" not in page.left.text() and "outside" not in page.left.text()
    monkeypatch.setattr(QInputDialog, "getDouble", lambda *a: (9.5, True))
    page.set_balance.click()
    pump(lambda: client.balance and client.asked)
    monkeypatch.setattr(QInputDialog, "getDouble", lambda *a: (1.0, False))
    page.set_balance.click()
    page.forget.click()
    pump(lambda: len(client.balance) == 2)
    assert client.balance == [9.5, None]


def test_it_asks_when_it_is_looked_at_and_for_the_chosen_period(qapp, pump):
    client = Client()
    page = UsagePage(client)
    assert client.asked == []
    page.show()
    pump(lambda: page.report)
    page.period.setCurrentIndex(3)
    pump(lambda: len(client.asked) == 2)
    assert client.asked == [(30, clock.zone_name()), (0, clock.zone_name())]
    client.answer = RuntimeError("no server")
    page.reload.click()
    pump(lambda: "no server" in page.status.text())
    page.close()


def test_long_periods_are_drawn_in_weeks_and_months(qapp):
    chart = SpendingChart()
    chart.resize(700, 200)
    for days, bars, last in ((31, 31, "26 Dec"), (90, 13, "20 Dec to 26 Dec"), (365, 13, "27 Nov to 26 Dec"), (1, 1, "26 Dec")):
        chart.set_days(report(days).days)
        assert (len(chart.values), chart.label(bars - 1)) == (bars, last) and sum(chart.values) == sum(range(days))
        assert not chart.grab().isNull()
    chart.set_days([])
    assert not chart.grab().isNull()
