"""Changing calendar events: only after 👍, and exactly what was shown."""

import pytest

import gp_agent.google as google_mod
import gp_agent.tools as tools_mod
from gp_agent.google import GoogleApi
from gp_agent.state import StateStore
from tests.test_google import FakeTable, _rt, react
from tests.test_runtime import FakeAgent

DINNER = {"id": "dinner123", "summary": "Dinner with Maya", "location": "Lark",
          "start": {"dateTime": "2026-12-26T03:00:00Z"}, "end": {"dateTime": "2026-12-26T05:00:00Z"},
          "organizer": {"self": True}}  # Fri Dec 25, 19:00-21:00 in Los Angeles


class FakeCalendar:
    event = DINNER
    patched = []

    def __init__(self, token):
        pass

    def calendar_event(self, event_id):
        return dict(self.event)

    def calendar_patch(self, event_id, changes):
        FakeCalendar.patched.append((event_id, changes))
        return {}

    def gmail_message(self, mid):
        raise AssertionError("not used")


@pytest.fixture(autouse=True)
def fake_calendar(monkeypatch):
    FakeCalendar.event, FakeCalendar.patched = DINNER, []
    monkeypatch.setattr(tools_mod, "GoogleApi", FakeCalendar)
    monkeypatch.setattr(google_mod, "GoogleApi", FakeCalendar)


def _change(*calls):
    agent = FakeAgent(reply="Ready.", tool_calls=[("calendar_change", {"event_id": "dinner123", **c}) for c in calls])
    rt = _rt(agent, state=StateStore(FakeTable()))
    return rt, agent, rt.handle_invocation({"user_id": "owner", "message": "move dinner to 8"})


def test_move_waits_for_approval_and_keeps_the_length():
    rt, _, out = _change({"start": "2026-12-25T20:00"})
    assert FakeCalendar.patched == []
    notice = out["notices"][0]
    assert "Now: Fri Dec 25, 2026, 19:00 to 21:00" in notice and "When: Fri Dec 25, 2026, 20:00 to 22:00" in notice
    assert react(rt, out)["text"] == "✅ Calendar updated: “Dinner with Maya”."
    tz = "America/Los_Angeles"
    assert FakeCalendar.patched == [("dinner123", {
        "start": {"date": None, "dateTime": "2026-12-25T20:00:00", "timeZone": tz},
        "end": {"date": None, "dateTime": "2026-12-25T22:00:00", "timeZone": tz}})]
    react(rt, out)
    assert len(FakeCalendar.patched) == 1


def test_cancel_drops_the_change():
    rt, _, out = _change({"title": "Supper"})
    assert react(rt, out, "cancel")["text"] == "❌ Cancelled. Nothing was changed."
    react(rt, out)
    assert FakeCalendar.patched == []


def test_only_one_change_fits_in_a_reply():
    rt, agent, out = _change({"title": "Supper"}, {"title": "Brunch"})
    assert len(out["notices"]) == 1 and agent.tool_results[1].startswith("Not prepared")
    react(rt, out)
    assert FakeCalendar.patched == [("dinner123", {"summary": "Supper"})]


def test_someone_elses_event_is_refused_but_own_guests_are_mentioned():
    guests = [{"self": True}, {"email": "maya@example.com"}]
    FakeCalendar.event = {**DINNER, "attendees": guests, "organizer": {"email": "maya@example.com"}}
    _, agent, out = _change({"title": "Supper"})
    assert "someone else organizes" in agent.tool_results[0] and not out.get("notices")
    FakeCalendar.event = {**DINNER, "attendees": guests, "recurringEventId": "r"}
    _, _, out = _change({"title": "Supper"})
    assert "1 other guest(s)" in out["notices"][0] and "Only this occurrence" in out["notices"][0]


def test_all_day_events():
    FakeCalendar.event = {**DINNER, "start": {"date": "2026-12-25"}, "end": {"date": "2026-12-27"}}
    rt, _, out = _change({"start": "2026-12-28"})
    assert "Fri Dec 25, 2026 to Sat Dec 26 (all day)" in out["notices"][0]
    react(rt, out)
    assert FakeCalendar.patched[0][1]["end"] == {"date": "2026-12-30", "dateTime": None, "timeZone": None}
    _, agent, _ = _change({"start": "2026-12-28T10:00"})
    assert "Give the end too" in agent.tool_results[0]


@pytest.mark.parametrize("args,reply", [
    ({"start": "tomorrow"}, "Times must be"), ({"end": "2026-12-25T18:00"}, "The end must be after"),
    ({"title": "Dinner with Maya"}, "Nothing to change"), ({}, "Nothing to change"),
    ({"notes": "card 4111 1111 1111 1111"}, "Refused"), ({"notes": "⟦vault:ssn⟧"}, "Refused"),
])
def test_bad_changes_are_refused(args, reply):
    _, agent, out = _change(args)
    assert agent.tool_results[0].startswith(reply) and not out.get("notices")


def test_patch_request(monkeypatch):
    calls = []
    monkeypatch.setattr(google_mod, "_request", lambda *a, **k: calls.append((a, k)) or {})
    GoogleApi("tok").calendar_patch("abc123_20261225T030000Z", {"summary": "x"})
    (method, url, _), kwargs = calls[0]
    assert method == "PATCH" and url.endswith("/events/abc123_20261225T030000Z?sendUpdates=none")
    assert kwargs["body"] == {"summary": "x"}
    with pytest.raises(google_mod.GoogleError):
        GoogleApi("tok").calendar_patch("../../other", {})
