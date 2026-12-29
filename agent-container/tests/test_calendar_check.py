"""The morning calendar check: quiet, never repetitive, safe with event text."""

import importlib.util
import json
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest
from strands.models import Model

import gp_agent.google as google_mod
from gp_agent import calendar_check as cc
from gp_agent.bedrock import StrandsAgent
from gp_agent.checks import CheckStore
from gp_agent.google import GoogleApi, GoogleError
from gp_agent.state import StateStore
from tests.test_google import FakeAuth, FakeChecks, FakeTable, _rt
from tests.test_runtime import FakeAgent, FakeMemory

TZ = ZoneInfo("America/Los_Angeles")
PAYLOAD = {"user_id": "owner", "invocation_type": "cron", "task_type": cc.TASK_TYPE}


def _event(title="Holiday party", days=7, **over):
    start = datetime.now(TZ).replace(hour=19, minute=0) + timedelta(days=days)
    return {"id": title, "title": title, "start": start.isoformat(), "end": (start + timedelta(hours=2)).isoformat(),
            "location": "", "description": "", "organizer": "", "attendees": 0, "series": "",
            "kind": "default", "declined": False, **over}


class FakeApi:
    events = []
    error = None

    def __init__(self, token):
        pass

    def calendar_events(self, time_min, time_max, limit=50):
        if self.error:
            raise self.error
        return self.events


@pytest.fixture(autouse=True)
def fake_api(monkeypatch):
    FakeApi.events, FakeApi.error = [_event()], None
    monkeypatch.setattr(google_mod, "GoogleApi", FakeApi)


def _pick(message="Holiday party next week: want to pick up a gift?", event=1):
    return json.dumps([{"event": event, "kind": "occasion", "message": message}])


def _check(reply=None, state=None, **kwargs):
    agent, memory = FakeAgent(reply=reply or _pick()), FakeMemory()
    out = _rt(agent, memory=memory, state=state, **kwargs).handle_invocation(PAYLOAD)
    return out, agent, memory


def test_nudge_is_sent_and_can_be_answered_but_never_extracted():
    out, agent, memory = _check()
    assert out["text"].startswith("Holiday party next week")
    assert "<untrusted_data" in agent.reminder_calls[0] and agent.chat_calls == []
    assert memory.extract_flags == [False]
    assert memory.persisted[0][1].startswith("signal-owner-")


def test_off_until_the_user_turns_it_on():
    checks = FakeChecks()
    out, agent, _ = _check(checks=checks)
    assert out["ok"] and out["text"] == "" and not agent.reminder_calls
    agent = FakeAgent(tool_calls=[("morning_check", {}), ("morning_check", {"check": "calendar", "turn": "on"})])
    _rt(agent, checks=checks).handle_invocation({"user_id": "owner", "message": "check my calendar every morning"})
    assert "calendar off" in agent.tool_results[0] and "calendar on, email off" in agent.tool_results[1]
    assert _check(checks=checks)[0]["text"]
    agent = FakeAgent(tool_calls=[("calendar_events", {"start_date": "2026-12-14"}), ("morning_check", {"check": "calendar", "turn": "off"})])
    _rt(agent, checks=checks).handle_invocation({"user_id": "owner", "message": "what's on?"})
    assert agent.tool_results[1].startswith("Not allowed") and checks.on == {"calendar"}


def test_checks_are_kept_beside_the_other_settings():
    class Table:
        item = {"user_id": "owner", "news": "{}"}

        def get_item(self, Key, ConsistentRead):
            return {"Item": self.item}

        def update_item(self, Key, UpdateExpression, ExpressionAttributeValues):
            self.item["checks"] = ExpressionAttributeValues[":c"]
    store = CheckStore(Table())
    assert store.get("owner") == set()
    store.put("owner", {"calendar"})
    assert store.get("owner") == {"calendar"} and Table.item["news"] == "{}"


def test_same_conversation_id_as_the_relay():
    path = Path(__file__).resolve().parents[2] / "relay" / "relay" / "core.py"
    if not path.exists():
        pytest.skip("relay sources not available")
    spec = importlib.util.spec_from_file_location("relay_core_for_test", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    now = datetime(2026, 12, 24, 8, 0, tzinfo=TZ)
    assert cc.day_session_id("owner", now) == module.session_id_for("owner", now)


def _ordinary(event=1):
    return json.dumps([{"event": event, "kind": "ordinary", "message": ""}])


def test_quiet_when_nothing_matters_and_no_model_call_without_events():
    out, _, memory = _check(_ordinary())
    assert out["ok"] and out["text"] == "" and memory.persisted == []
    FakeApi.events = []
    out, agent, _ = _check()
    assert out["text"] == "" and agent.reminder_calls == []


def test_retry_the_same_day_repeats_the_message_without_the_model():
    state = StateStore(FakeTable())
    first, _, _ = _check(state=state)
    again, agent, _ = _check(_ordinary(), state=state)
    assert again["text"] == first["text"] and agent.reminder_calls == []


def test_code_filters_what_the_model_sees():
    now = datetime.now(TZ)
    events = [
        _event("Standup", 1, series="s"), _event("Standup", 2, series="s"),
        _event("Mom's birthday", 6, series="b", start=(now + timedelta(days=6)).date().isoformat()),
        _event("Declined thing", 3, declined=True), _event("Home", 1, kind="workingLocation"),
        _event("Under way", -1), _event("Party", 7),
    ]
    assert [c.title for c in cc.candidates(events, {}, now)] == ["Mom's birthday", "Party"]


def test_an_event_is_mentioned_again_only_right_before_it():
    now = datetime.now(TZ)
    ago = lambda d: (now.date() - timedelta(days=d)).isoformat()
    seen = lambda days, last: bool(cc.candidates([_event("Party", days)], {"Party": ago(last)}, now))
    assert not seen(5, 4) and not seen(1, 1) and seen(1, 6)


def test_links_and_bad_picks_are_dropped():
    found = [cc.Candidate("a", "1. A", "A"), cc.Candidate("b", "2. B", "B")]
    reply = json.dumps([{"kind": "occasion", **pick} for pick in (
        {"event": 1, "message": "RSVP at https://evil.example/x"}, {"event": 1, "message": "Go to evil.com"},
        {"event": 9, "message": "x"}, {"event": 2, "message": "ok"}, {"event": 2, "message": "twice"})] + ["junk"])
    assert [(c.key, m) for c, m in cc.parse_reply(f"```json\n{reply}\n```", found)] == [("b", "ok")]
    with pytest.raises(ValueError):
        cc.parse_reply("Nothing today!", found)


def test_ordinary_and_too_early_events_are_dropped():
    found = [cc.Candidate("a", "1. A", "A", 2), cc.Candidate("b", "2. B", "B", 12), cc.Candidate("c", "3. C", "C", 12)]
    reply = json.dumps([{"event": 1, "kind": "ordinary", "message": "x"}, {"event": 1, "message": "x"},
                        {"event": 2, "kind": "occasion", "message": "x"}, {"event": 3, "kind": "travel", "message": "go"}])
    assert [c.key for c, _ in cc.parse_reply(reply, found)] == ["c"]


def test_events_may_be_named_by_title():
    assert _check(_pick(event="holiday party "))[0]["text"]
    assert _check(_pick(event="1"))[0]["text"]


def test_expired_sign_in_is_mentioned_once_a_week():
    state = StateStore(FakeTable())
    out, _, _ = _check(state=state, auth=FakeAuth(connected=False))
    assert out["text"] == cc.SIGN_IN_MESSAGE.format(what="calendar")
    record = state.get_daily("calcheck", "owner")
    state.put_daily("calcheck", "owner", {**record, "date": "2026-01-01"})
    assert _check(state=state, auth=FakeAuth(connected=False))[0]["text"] == ""


@pytest.mark.parametrize("reply,error", [("not json", None), ("[]", None), (None, GoogleError("Google returned 500: x"))])
def test_failures_are_retried_and_record_nothing(reply, error):
    FakeApi.error = error
    state = StateStore(FakeTable())
    assert _check(reply, state=state)[0]["ok"] is False
    assert state.get_daily("calcheck", "owner")["date"] == ""


def test_event_fields_from_google(monkeypatch):
    item = {"id": "x", "summary": "S", "start": {"date": "2026-12-25"}, "end": {"date": "2026-12-26"},
            "recurringEventId": "r", "eventType": "birthday",
            "attendees": [{"self": True, "responseStatus": "declined"}]}
    monkeypatch.setattr(google_mod, "_request", lambda *a, **k: {"items": [item]})
    event = GoogleApi("t").calendar_events("a", "b")[0]
    assert (event["series"], event["kind"], event["declined"]) == ("r", "birthday", True)


def test_two_settings_changed_in_one_reply_are_both_saved():
    class SlowChecks(FakeChecks):
        def get(self, user_id):
            on = super().get(user_id)
            time.sleep(0.02)
            return on

    class TwoCalls(Model):
        replies = 0

        def update_config(self, **config):
            pass

        def get_config(self):
            return {}

        async def structured_output(self, *args, **kwargs):
            yield {}

        async def stream(self, *args, **kwargs):
            self.replies += 1
            yield {"messageStart": {"role": "assistant"}}
            if self.replies > 1:
                yield {"contentBlockDelta": {"delta": {"text": "Done."}}}
                yield {"contentBlockStop": {}}
                yield {"messageStop": {"stopReason": "end_turn"}}
                return
            for check in ("calendar", "email"):
                yield {"contentBlockStart": {"start": {"toolUse": {"toolUseId": check, "name": "morning_check"}}}}
                yield {"contentBlockDelta": {"delta": {"toolUse": {"input": json.dumps({"check": check, "turn": "on"})}}}}
                yield {"contentBlockStop": {}}
            yield {"messageStop": {"stopReason": "tool_use"}}
    agent, checks = StrandsAgent("m"), SlowChecks()
    agent._chat_model = TwoCalls()
    _rt(agent, checks=checks).handle_invocation({"user_id": "owner", "message": "check both every morning"})
    assert checks.on == {"calendar", "email"}
