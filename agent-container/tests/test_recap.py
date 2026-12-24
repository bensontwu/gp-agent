"""News recaps: running stories over days, the Sunday review, "catch me up"."""

import json
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

import pytest

from gp_agent import news, recap, runtime
from gp_agent.news import Item, NewsSettings, Story
from gp_agent.state import StateStore
from gp_agent.tools import _apply_news_change
from tests.test_google import FakeTable
from tests.test_news import PAYLOAD, FakeNews, _rt, _topics
from tests.test_runtime import FakeAgent, FakeMemory

SUNDAY = date(2026, 12, 27)
TOPICS = _topics("World news", "US news")


def _story(label, *outlets, topics=(0,)):
    return Story(label, list(topics), [Item(o, f"{label} by {o}", f"https://{o}.example/{label}".replace(" ", "-"),
                                            f"About {label}", None, trusted=True) for o in outlets])


def _archive(state, days):
    for back, stories in days.items():
        recap.archive_day(state, "owner", SUNDAY - timedelta(days=back), stories, TOPICS)


@pytest.fixture
def state():
    return StateStore(FakeTable())


@pytest.fixture
def clock(monkeypatch):
    class Clock(datetime):
        day = SUNDAY

        @classmethod
        def now(cls, tz=None):
            return datetime(cls.day.year, cls.day.month, cls.day.day, 8, 5, tzinfo=tz or ZoneInfo("UTC"))
    monkeypatch.setattr(runtime, "datetime", Clock)
    return Clock


class Writer(FakeAgent):
    """Joins stories as told by ``joins``; narrates with a fixed text."""

    def __init__(self, groups="[]", joins="[]", choice="[1, 2]", check=None, **kwargs):
        super().__init__(**kwargs)
        self.groups, self.joins, self.choice = groups, joins, choice
        self.check = check or json.dumps([{"situation": "All of it", "items": list(range(1, 10))}])

    def compose_reminder(self, *, system_prompt, message):
        super().compose_reminder(system_prompt=system_prompt, message=message)
        if message.startswith("Write the"):
            return "First this.\n\nThen https://evil.example/x that."
        if message.startswith("Check"):
            return self.check
        if message.startswith("Choose"):
            return self.choice
        return self.joins if message.startswith("Prepare") else self.groups


def _joins(*groups):
    return json.dumps([{"items": list(i), "label": label} for label, i in groups])


def test_archive_round_trip(state):
    _archive(state, {2: [_story("Quake", "a")], 0: [_story("Vote", "a"), _story("Talks", "a", "b", topics=(0, 1))]})
    told = recap.read_days(state, "owner", SUNDAY - timedelta(days=6), SUNDAY)
    assert [(t.day.day, t.story.label, t.topics) for t in told] == [
        (25, "Quake", ["World news"]), (27, "Talks", ["World news", "US news"]), (27, "Vote", ["World news"])]
    assert told[0].story.best.link == "https://a.example/Quake"


def test_running_stories_are_joined_in_order_and_ranked_by_coverage(state):
    _archive(state, {3: [_story("War strike", "a", "b", topics=(1,))], 1: [_story("War talks", "a")],
                     0: [_story("War truce", "a"), _story("Quake", "a", "b", "c")]})
    told = recap.read_days(state, "owner", SUNDAY - timedelta(days=6), SUNDAY)
    agent = Writer(joins=_joins(("The war", ["4 War truce", "1 War strike", "2 War talks"])))
    ask = lambda p: agent.compose_reminder(system_prompt="", message=p)
    world, us = recap.join(told, TOPICS, ask)
    assert [r.label for r in world] == ["The war", "Quake"] and us == []  # filed under World most days
    assert [s.story.label for s in world[0].steps] == ["War strike", "War talks", "War truce"]
    prompt = recap.build_narration_prompt("World news", world)
    assert prompt.index("Thu Dec 24 [a] War strike") < prompt.index("Sat Dec 26 [a] War talks") < prompt.index("Sun Dec 27 [a] War truce")
    text, _ = recap.compose(told, TOPICS, ask)
    assert "evil" not in text and "First this.\n\nThen that." in text
    assert "https://a.example/War-truce" in text and "War-strike" not in text  # the latest article is linked
    assert "**US news**\nNo big news." in text


def test_a_wrong_number_does_not_join_a_stranger(state):
    _archive(state, {1: [_story("War talks", "a"), _story("Actor dies", "a")], 0: [_story("War truce", "a")]})
    told = recap.read_days(state, "owner", SUNDAY - timedelta(days=1), SUNDAY)
    numbers = {t.story.label: n for n, t in enumerate(told, 1)}
    reply = _joins(("The war", [f"{numbers['War talks']} War talks", f"{numbers['Actor dies']} War truce", "99 War", "x"]))
    assert [r.label for r in recap.parse_joins(reply, told)] == ["War talks", "Actor dies", "War truce"]
    reply = _joins(("The war", [f"{numbers['War talks']}. War talks", f"{numbers['War truce']}: War truce"]))
    assert [len(r.steps) for r in recap.parse_joins(reply, told)] == [2, 1]


def test_the_most_important_stories_are_chosen(state):
    _archive(state, {0: [_story("Minor", "a", "b"), _story("Major", "a"), _story("Other", "a")]})
    told = recap.read_days(state, "owner", SUNDAY, SUNDAY)
    chosen = lambda reply: [r.label for r in recap.choose(TOPICS[0], recap.parse_joins("[]", told), lambda p: reply)]
    assert chosen("[2, 9]") == ["Major"] and chosen("Sorry") == ["Minor", "Major", "Other"]


def test_a_long_story_is_told_even_if_not_picked(state):
    _archive(state, {n: [_story(f"War day{n}", "a"), _story(f"Thing{n}", "a", "b")] for n in range(3)})
    told = recap.read_days(state, "owner", SUNDAY - timedelta(days=2), SUNDAY)
    numbers = [f"{n} {t.story.label}" for n, t in enumerate(told, 1) if t.story.label.startswith("War")]
    stories = recap.parse_joins(_joins(("The war", numbers)), told)
    ranked = sorted(stories, key=lambda r: r.rank, reverse=True)
    other = next(n for n, r in enumerate(ranked, 1) if r.label != "The war")
    chosen = recap.choose(TOPICS[0], stories, lambda p: f"[{other}]")
    assert [r.label for r in chosen] == ["The war", ranked[other - 1].label]


def test_stories_of_dropped_topics_are_left_out(state):
    _archive(state, {0: [_story("Old topic", "a", topics=(1,))]})
    told = recap.read_days(state, "owner", SUNDAY, SUNDAY)
    assert recap.join(told, _topics("World news"), lambda p: pytest.fail("nothing to ask")) == [[]]


def test_sunday_is_a_review_of_the_week(monkeypatch, state, clock):
    today = [Item("a", "Truce", "https://a.example/truce", "s", None), Item("b", "Quake", "https://b.example/quake", "s", None)]
    monkeypatch.setattr(news, "fetch_all", lambda topics, now: (today, set()))
    _archive(state, {2: [_story("War talks", "a")]})
    groups = json.dumps([{"items": [n], "topics": [1], "label": label} for n, label in ((1, "Truce"), (2, "Quake"))])
    agent = Writer(groups=groups, joins=_joins(("The war", ["1 War talks", "2 Truce"])), choice="[1]")
    store = FakeNews(NewsSettings(topics=TOPICS))
    text = _rt(agent, store, state).handle_invocation(PAYLOAD)["text"]
    assert text.startswith("📰 **The week in news** (Fri Dec 25 to Sun Dec 27)")
    assert "**Also new since yesterday**\n• Quake (b)\nhttps://b.example/quake" in text
    assert set(state.get_daily("news", "owner")["mentioned"]) == {i.link for i in today}
    assert _rt(FakeAgent(raises=True), store, state).handle_invocation(PAYLOAD)["text"] == text  # a retry


@pytest.mark.parametrize("recap_day,archived", [("", 2), ("monday", 2), ("sunday", None)])
def test_other_days_and_the_first_day_are_normal_digests(monkeypatch, state, clock, recap_day, archived):
    monkeypatch.setattr(news, "fetch_all", lambda topics, now: ([], set()))
    if archived:
        _archive(state, {archived: [_story("War", "a")]})
    out = _rt(Writer(), FakeNews(NewsSettings(topics=TOPICS, recap_day=recap_day)), state).handle_invocation(PAYLOAD)
    assert out["text"].startswith("📰 **Morning news**")


def test_a_quiet_spell_gets_one_offer(monkeypatch, state, clock):
    monkeypatch.setattr(news, "fetch_all", lambda topics, now: ([], set()))
    store = FakeNews(NewsSettings(topics=TOPICS))
    offers = []
    clock.day = date(2026, 12, 1)
    _rt(FakeAgent(), store, state).handle_invocation({"user_id": "owner", "message": "hi"})
    for day in range(2, 6):
        clock.day = date(2026, 12, day)
        offers.append("catch me up" in _rt(Writer(), store, state).handle_invocation(PAYLOAD)["text"])
    assert offers == [False, False, True, False]
    assert recap.catch_up_start(state, "owner", clock.day) == date(2026, 12, 1)


def test_catch_me_up_sends_the_recap_since_the_last_visit(state, clock):
    memory = FakeMemory()
    state.put_daily("seen", "owner", {"date": "2026-12-23"})
    _archive(state, {5: [_story("Too old", "a")], 3: [_story("War talks", "a")], 1: [_story("War truce", "a")]})
    agent = Writer(joins=_joins(("The war", ["1 War talks", "2 War truce"])), tool_calls=[("news_catch_up", {}), ("news_catch_up", {}), ("news_change", {"action": "turn_off"})])
    out = _rt(agent, FakeNews(NewsSettings(topics=TOPICS)), state, memory).handle_invocation(
        {"user_id": "owner", "message": "catch me up"})
    assert out["notices"][0].startswith("📰 What you missed (Thu Dec 24 to Sat Dec 26)\n\nWorld news\nFirst this.")
    assert len(out["notices"]) == 1 and not any("Too old" in c for c in agent.reminder_calls)
    assert "say so" in agent.tool_results[0] and "Already done" in agent.tool_results[1]
    assert agent.tool_results[2].startswith("Not allowed") and memory.extract_flags == [False]


def test_catch_up_from_a_named_day_or_with_nothing_saved(state, clock):
    store = FakeNews(NewsSettings(topics=TOPICS))
    agent = Writer(tool_calls=[("news_catch_up", {"since": "2026-12-25"}), ("news_catch_up", {"since": "Friday"})])
    out = _rt(agent, store, state).handle_invocation({"user_id": "owner", "message": "news since friday?"})
    assert "nothing to recap" in agent.tool_results[0] and "YYYY-MM-DD" in agent.tool_results[1] and not out["notices"]


def test_changing_the_recap_day():
    store = FakeNews()
    agent = FakeAgent(tool_calls=[("news_change", {"action": "recap_day", "value": v}) for v in ("Saturday", "someday")])
    _rt(agent, store).handle_invocation({"user_id": "owner", "message": "recap on saturday"})
    assert store.settings.recap_day == "saturday" and "weekday" in agent.tool_results[1]


def test_historic_stories_are_always_told_and_scores_are_kept(state):
    stories = [_story(f"Thing{n}", "a", "b") for n in range(5)] + [Story("Coup", [0], _story("Coup", "a", "b").items, 5)]
    _archive(state, {1: stories})
    told = recap.read_days(state, "owner", SUNDAY - timedelta(days=2), SUNDAY)
    chosen = recap.choose(TOPICS[0], recap.parse_joins("[]", told), lambda p: "[2, 3, 4, 5]")
    assert len(chosen) == recap.TOPIC_STORIES and (chosen[0].label, chosen[0].impact) == ("Coup", 5)


def test_a_group_that_only_shares_a_theme_is_split(state):
    _archive(state, {2: [_story("Flood in Peru", "a")], 1: [_story("Flood in Ecuador", "a")], 0: [_story("Peru buries dead", "a")]})
    told = recap.read_days(state, "owner", SUNDAY - timedelta(days=2), SUNDAY)
    group = recap.Running("Floods", told)
    parts = lambda *replies: [(r.label, [s.story.label for s in r.steps])
                              for r in recap.split(group, lambda p, left=list(replies): left.pop(0))]
    reply = lambda *groups: json.dumps([{"situation": name, "items": list(items)} for name, items in groups])
    assert parts(reply(("Peru flood", [1, 3]), ("Ecuador flood", [2]))) == [
        ("Peru flood", ["Flood in Peru", "Peru buries dead"]), ("Flood in Ecuador", ["Flood in Ecuador"])]
    whole = [("Floods", [t.story.label for t in told])]
    assert parts(reply(("All", [1, 2, 3]))) == whole
    assert parts("Sorry", reply(("Peru flood", [1]))) == whole  # unusable twice, or items left out: kept as it was
    assert parts(reply(("X", [1, 2, 9]), ("Y", [2, 3])))[1] == ("Peru buries dead", ["Peru buries dead"])


def test_the_last_days_main_article_is_linked(state):
    _archive(state, {1: [_story("War strike", "a")], 0: [_story("War truce", "a", "b"), _story("War ballet", "a")]})
    told = recap.read_days(state, "owner", SUNDAY - timedelta(days=1), SUNDAY)
    assert recap.Running("The war", told).latest.title == "War truce by a"


def test_a_past_period_can_be_looked_up(state, clock):
    _archive(state, {40: [_story("March war", "a")], 38: [_story("March vote", "a")], 0: [_story("Today only", "a")]})
    day = lambda back: (clock.day - timedelta(days=back)).isoformat()
    agent = Writer(tool_calls=[("news_catch_up", {"since": day(41), "until": day(38)})])
    text = "".join(_rt(agent, FakeNews(NewsSettings(topics=TOPICS)), state).handle_invocation({"user_id": "owner", "message": "news back then?"})["notices"])
    assert "The news (" in text and "March vote" in text and "Today only" not in text
    agent = Writer(tool_calls=[("news_catch_up", {"since": day(300)})])
    out = _rt(agent, FakeNews(NewsSettings(topics=TOPICS)), state).handle_invocation({"user_id": "owner", "message": "the whole year"})
    assert "At most 31 days" in agent.tool_results[0] and out["notices"] == []


def test_a_month_reads_only_each_days_biggest_stories(state):
    for back in range(31):
        _archive(state, {back: [Story(f"Minor{n}", [0], _story(f"Minor{n}", "a").items, 2) for n in range(20)]
                         + [Story("Quake", [0], _story("Quake", "a").items, 4)]})
    told = recap.read_days(state, "owner", SUNDAY - timedelta(days=30), SUNDAY)
    assert len(told) == 31 * recap.DAY_STORIES <= recap.MAX_STORIES
    assert sum(t.story.label == "Quake" for t in told) == 31
    assert len(recap.read_days(state, "owner", SUNDAY - timedelta(days=6), SUNDAY)) == 7 * 21  # a week keeps them all


def test_a_renamed_topic_keeps_its_past_news(state):
    _archive(state, {1: [_story("Chip law", "a", topics=(1,)), _story("War talks", "a")]})
    settings = NewsSettings(topics=_topics("World news", "US news"))
    for old, new in (("US news", "America"), ("America", "Home")):
        _apply_news_change(settings, "rename_topic", old, new, 0)
    _apply_news_change(settings, "add_topic", "US news", "", 0)  # a new topic by the old name gets the old stories
    _apply_news_change(settings, "add_topic", "Chess", "", 0)
    told = recap.read_days(state, "owner", SUNDAY - timedelta(days=1), SUNDAY)
    write = lambda prompt: "[]" if prompt.startswith("Prepare") else "It passed."
    home, chess = settings.topics[1], settings.topics[3]
    text, _ = recap.compose(told, [settings.topics[0], home, chess], write)
    assert "**Home**\nIt passed.\n• Chip law" in text and "**Chess**\nNo saved news" in text
    assert "**US news**\nIt passed." in recap.compose(told, settings.topics, write)[0]
