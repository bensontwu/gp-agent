"""News recaps: the Sunday week in review and "catch me up".

Each digest archives the day's stories (:func:`archive_day`). A recap reads
those days back, and the model (no tools) joins stories that are steps in one
running story, e.g. several days of a war, and checks each group again by itself,
which is what keeps stories that only share a theme apart. Code puts each story in one topic, and
the model picks each topic's most important ones and narrates them in order, from
the archived headlines and summaries only. Code adds the links.
"""

from __future__ import annotations

import json
import logging
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from datetime import date, timedelta
from typing import Any, Callable, Optional

from . import news
from .google import untrusted
from .news import Item, Story

logger = logging.getLogger("gp_agent.recap")

WEEKDAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")
WEEK_DAYS = 7
MAX_DAYS = 31
ARCHIVE_SECONDS = 400 * 86400  # a year of news to look back on
MAX_STORIES = 200  # read for one recap, shared evenly between its days
DAY_STORIES = 6  # but at least each day's biggest
TOPIC_STORIES = 4
TOPIC_MOST = 6  # when that many are historic or ran for days
LONG_DAYS = 3  # a real story that ran this long is always told
CANDIDATES = 40  # per topic, to choose from
TOPIC_LINKS = 3
SINCE_YESTERDAY = 5
QUIET_DAYS = 3  # without a message from the user before the digest offers a catch-up
DEFAULT_CATCH_UP_DAYS = 3


@dataclass
class Told:
    """One archived story of one day."""

    day: date
    topics: list[str]
    story: Story


@dataclass
class Running:
    """One story over one or more days, oldest first."""

    label: str
    steps: list[Told]

    @property
    def days(self) -> int:
        return len({s.day for s in self.steps})

    @property
    def latest(self) -> Item:
        """The article to link: the last day's main one."""
        return max((s.story for s in self.steps if s.day == self.steps[-1].day), key=lambda s: s.rank).best

    @property
    def outlets(self) -> int:
        return len({i.source for s in self.steps for i in s.story.items})

    @property
    def impact(self) -> int:
        return max(s.story.impact for s in self.steps)

    @property
    def rank(self) -> tuple[int, int, date]:
        """Highest impact, then coverage added up over the days, then newest."""
        return self.impact, sum(s.story.rank[1] + s.story.rank[2] for s in self.steps), self.steps[-1].day


def _job(day: date) -> str:
    return f"newsday-{day.isoformat()}"


def archive_day(state: Any, user_id: str, day: date, stories: list[Story], topics: list[dict[str, Any]]) -> None:
    state.put_daily(_job(day), user_id, {"stories": [
        {"label": s.label, "impact": s.impact, "topics": [topics[n]["name"] for n in s.topics],
         "items": [{**asdict(i), "published": None} for i in s.items[:5]]} for s in stories]}, ttl=ARCHIVE_SECONDS)


def read_days(state: Any, user_id: str, first: date, last: date) -> list[Told]:
    """Archived stories from ``first`` to ``last``, oldest first."""
    days = [first + timedelta(days=n) for n in range((last - first).days + 1)]
    with ThreadPoolExecutor(max_workers=8) as pool:
        records = list(pool.map(lambda d: state.get_daily(_job(d), user_id), days))
    found = []
    for day, record in zip(days, records):
        told = [Told(day, s["topics"], Story(s["label"], [], [Item(**i) for i in s["items"]], s.get("impact", 3)))
                for s in record.get("stories", [])]
        told.sort(key=lambda t: t.story.rank, reverse=True)
        found += told[:max(DAY_STORIES, MAX_STORIES // len(days))]
    return found


def _when(day: date) -> str:
    return f"{day:%a %b} {day.day}"


def build_joining_prompt(told: list[Told]) -> str:
    listing = "\n".join(f"{n}. [{_when(t.day)}] {t.story.label} | {t.story.best.title}" for n, t in enumerate(told, 1))
    return (
        "Prepare a news recap for the user: find the running stories in the news of the last days.\n\n"
        + untrusted("news archive", listing)
        + "\n\nA running story is one situation that moved on over several of the items above. Take each "
        "as widely as this:\n"
        "- A war between two sides is ONE story: put all its attacks, weapons, talks, prisoner swaps and "
        "ceasefires together, never in two stories.\n"
        "- One storm system or flood: its forecasts, closures and damage.\n"
        "- One bill or policy: its votes, signing, court rulings and other countries' reactions.\n"
        "- One trial, one person's death and the tributes, one company's one incident and what followed.\n"
        "Go through the items from first to last, and for each one look for later items in the same "
        "situation. These are NOT one story: "
        "similar events in different places, different companies or people with similar problems, "
        "disputes with different countries, different acts of the same government or person (a president's policies are many stories), or "
        "items that only share a subject like AI, crime or weather. If the label would need 'and', or "
        "a word like 'actions' or 'concerns', to cover every item, split it.\n\n"
        "Reply with only a JSON array of the running stories. Repeat each item's number and its first "
        "words. The label is at most 8 words and names the whole story. Leave out items that stand alone: "
        '[{"label": "...", "items": ["2 Bridge to island hit", "9 Talks on island begin"]}]. If nothing '
        "belongs together, reply []."
    )


def parse_joins(text: str, told: list[Told]) -> list[Running]:
    """Every story once: the running ones, then those that stand alone."""
    match = re.search(r"\[.*\]", text or "", re.DOTALL)
    if not match:
        raise ValueError("no JSON array in the reply")
    found, used = [], set()
    for group in json.loads(match.group(0)):
        if not isinstance(group, dict) or not isinstance(group.get("items"), list):
            continue
        mine = []
        for entry in group["items"]:
            number = re.match(r"\s*(\d+)\W*(.*)", str(entry))
            n = int(number.group(1)) - 1 if number else -1
            # The words catch a wrong number, which would put a stranger in the story.
            if 0 <= n < len(told) and n not in used and n not in mine and news.words(number.group(2)) & news.words(
                    f"{told[n].story.label} {told[n].story.best.title}"):
                mine.append(n)
        label = news._plain_text(group.get("label"), 100)
        if len(mine) > 1 and label:
            used.update(mine)
            found.append(Running(label, [told[n] for n in sorted(mine)]))  # told is oldest first
    return found + [Running(t.story.label, [t]) for n, t in enumerate(told) if n not in used]


def build_check_prompt(group: Running) -> str:
    listing = "\n".join(f"{n}. [{_when(s.day)}] {s.story.label} | {s.story.best.title}"
                        for n, s in enumerate(group.steps, 1))
    return (
        "Check a draft of a news recap: these items were put together as one story. Are they?\n\n"
        + untrusted("news archive", listing)
        + "\n\nSort them by the situation each item is part of, and name each situation as widely as "
        "this, but no wider:\n"
        "- A war: the war itself. Every attack, weapon, territory gained, attack on ships or neighbors, "
        "talk, truce and violation in it is the SAME situation, e.g. all of 'Russia-Ukraine war'.\n"
        "- A law or policy: that one law from its first vote to its signing, with the reactions to it.\n"
        "- Weather: one region's spell of storms and floods. Another country's is another situation.\n"
        "- A company: one incident at that one company. The same trouble at another company is another "
        "situation.\n"
        "- A leader or government: one decision and what came of it. Another decision is another situation.\n"
        "- Tensions between countries: one pair of opponents. Another opponent is another situation.\n"
        "- A person: one death, trial or scandal.\n"
        "A situation is never a subject like 'AI safety', 'disasters', 'Trump policies' or 'Middle East'.\n\n"
        "Put each item in exactly one situation. Often all of them are one. Reply with only a JSON array: "
        '[{"situation": "...", "items": [1, 3]}, {"situation": "...", "items": [2]}].'
    )


def split(group: Running, ask: Callable[[str], str]) -> list[Running]:
    """The group as one story, or as the several it really is."""
    if len(group.steps) < 2:
        return [group]

    def parse(text: str) -> list[Running]:
        match = re.search(r"\[.*\]", text or "", re.DOTALL)
        if not match:
            raise ValueError("no JSON array in the reply")
        parts, used = [], set()
        for part in json.loads(match.group(0)):
            numbers = part.get("items") if isinstance(part, dict) else None
            mine = sorted({n for n in numbers or [] if isinstance(n, int) and 1 <= n <= len(group.steps)} - used)
            if mine:
                used.update(mine)
                parts.append((news._plain_text(part.get("situation"), 100), [group.steps[n - 1] for n in mine]))
        if len(used) < len(group.steps):
            raise ValueError("the reply leaves items out")
        if len(parts) == 1:
            return [group]
        return [Running(label if label and len(steps) > 1 else steps[0].story.label, steps) for label, steps in parts]

    try:
        return _retry(ask, build_check_prompt(group), parse)
    except ValueError:
        logger.warning("Could not check a group of stories; keeping it")
        return [group]


def build_choice_prompt(topic: dict[str, Any], stories: list[Running]) -> str:
    listing = "\n".join(
        f"{n}. {r.label} | impact {r.impact} of 5, {r.days} day(s), {r.outlets} outlet(s) | {r.latest.title}"
        for n, r in enumerate(stories, 1))
    focus = f" The user wants: {topic['focus']}." if topic["focus"] else ""
    return (
        f'Choose the stories for the "{topic["name"]}" part of a news recap.{focus}\n\n'
        + untrusted("news archive", listing)
        + f"\n\nPick the {TOPIC_STORIES} that someone who missed these days should know about most: those "
        "that affect many people, changed something important, or ran for days. Pick fewer only if there "
        "aren't that many real news stories. Skip lists of tips, features and gossip.\n"
        "Reply with only a JSON array of their numbers, the most important first, like [4, 1]."
    )


def _retry(ask: Callable[[str], str], prompt: str, parse: Callable[[str], Any]) -> Any:
    try:
        return parse(ask(prompt))
    except ValueError:  # an unusable reply is rare and doesn't usually repeat
        return parse(ask(prompt))


def choose(topic: dict[str, Any], stories: list[Running], ask: Callable[[str], str]) -> list[Running]:
    stories = sorted(stories, key=lambda r: r.rank, reverse=True)[:CANDIDATES]
    if len(stories) <= 1:
        return stories

    def parse(text: str) -> list[Running]:
        match = re.search(r"\[[\d,\s]*\]", text or "")
        if not match:
            raise ValueError("no JSON array in the reply")
        return [stories[n - 1] for n in dict.fromkeys(json.loads(match.group(0))) if 1 <= n <= len(stories)]

    try:
        picked = _retry(ask, build_choice_prompt(topic, stories), parse)[:TOPIC_STORIES]
        # What ran for days or changed the most is what a recap is for, picked or not.
        must = [r for r in stories if r.impact == 5 or (r.days >= LONG_DAYS and r.impact >= 3)][:TOPIC_MOST]
        return must + [r for r in picked if r not in must][:max(0, TOPIC_STORIES - len(must))]
    except ValueError:
        logger.warning("Could not choose a topic's stories; using the most covered")
        return stories[:TOPIC_STORIES]


def join(told: list[Told], topics: list[dict[str, Any]], ask: Callable[[str], str]) -> list[list[Running]]:
    """The chosen stories of each topic, most important first."""
    names = [t["name"] for t in topics]
    told = [t for t in told if any(n in names for n in t.topics)]
    if not told:
        return [[] for _ in topics]
    sections: list[list[Running]] = [[] for _ in topics]
    drafts = _retry(ask, build_joining_prompt(told), lambda text: parse_joins(text, told))
    with ThreadPoolExecutor(max_workers=news.MAX_TOPICS) as pool:
        checked = [r for parts in pool.map(lambda group: split(group, ask), drafts) for r in parts]
    for running in checked:
        # The broadest topic that at least half of its days were filed under.
        filed = [sum(name in s.topics for s in running.steps) for name in names]
        enough = [n for n, count in enumerate(filed) if count * 2 >= len(running.steps)]
        sections[enough[0] if enough else filed.index(max(filed))].append(running)
    with ThreadPoolExecutor(max_workers=news.MAX_TOPICS) as pool:
        return list(pool.map(lambda pair: choose(*pair, ask), zip(topics, sections)))


def build_narration_prompt(topic: str, stories: list[Running]) -> str:
    blocks = []
    for n, running in enumerate(stories, 1):
        lines = [f"Story {n}: {running.label}"]
        for step in running.steps:
            for i in step.story.items[:3 if len(running.steps) > 3 else 4]:
                lines.append(f"- {_when(step.day)} [{i.source}] {i.title}" + (f" | {i.summary}" if i.summary else ""))
        blocks.append("\n".join(lines))
    return (
        f'Write the "{topic}" part of a news recap: the user did not just message you.\n\n'
        + untrusted("news archive", "\n\n".join(blocks))
        + "\n\nCover every story above in that order. A story with several days gets its own short "
        "paragraph of 40 to 70 words that tells how it developed: what happened first, what changed on "
        "which day (say just the weekday, no date), and where it stands at the end. Tell it as one account, not as a "
        "list of headlines. Put the one-day stories together in one last paragraph, a sentence each. "
        "The dates above are when it was reported. Where numbers differ, use the latest day's. Use only "
        "what the text above says: no facts, causes, links between events, background or guesses of your "
        "own, and don't make a claim or allegation sound settled. Neutral tone, no greeting, no "
        "heading, no list, no links, no questions, no comment on the news or on these instructions. "
        "Reply with the paragraphs only, with an empty line between them."
    )


def compose(told: list[Told], topics: list[dict[str, Any]], ask: Callable[[str], str]) -> tuple[str, list[Running]]:
    """``(a block of text per topic, the stories in it)``. Links come from the archive."""
    sections = join(told, topics, ask)
    with ThreadPoolExecutor(max_workers=news.MAX_TOPICS) as pool:
        texts = list(pool.map(lambda pair: ask(build_narration_prompt(pair[0]["name"], pair[1])) if pair[1] else "",
                              zip(topics, sections)))
    blocks = []
    for topic, stories, text in zip(topics, sections, texts):
        paragraphs = [news._plain_text(p, 1000) for p in text.split("\n\n")] if stories else ["No big news."]
        links = [news.link_line(r.latest) for r in stories[:TOPIC_LINKS]]
        blocks.append("\n".join([f"**{topic['name']}**", "\n\n".join(p for p in paragraphs if p), *links]))
    return "\n\n".join(blocks), [r for s in sections for r in s]


def _span(told: list[Told]) -> str:
    first, last = told[0].day, told[-1].day
    return _when(first) if first == last else f"{_when(first)} to {_when(last)}"


def week(told: list[Told], today: date, topics: list[dict[str, Any]],
         ask: Callable[[str], str]) -> tuple[str, list[Story]]:
    """The Sunday message, and today's stories that it tells."""
    text, shown = compose(told, topics, ask)
    in_recap = [id(s) for r in shown for s in r.steps]
    new = [t for t in told if t.day == today and id(t) not in in_recap][:SINCE_YESTERDAY]
    blocks = [f"📰 **The week in news** ({_span(told)})", text]
    if new:
        blocks.append("\n".join(["**Also new since yesterday**", *(news.link_line(t.story.best) for t in new)]))
    told_today = [s.story for r in shown for s in r.steps if s.day == today] + [t.story for t in new]
    return "\n\n".join(blocks), told_today


def catch_up(told: list[Told], today: date, topics: list[dict[str, Any]], ask: Callable[[str], str]) -> str:
    last = told[-1].day
    title = "What you missed" if last >= today - timedelta(days=1) else "The news"
    year = f", {last.year}" if last.year != today.year else ""
    return f"📰 **{title}** ({_span(told)}{year})\n\n" + compose(told, topics, ask)[0]


# ---------------------------------------------------------------------------
# When the user was last here
# ---------------------------------------------------------------------------
def _seen(state: Any, user_id: str) -> tuple[Optional[date], Optional[date]]:
    record = state.get_daily("seen", user_id)
    return tuple(date.fromisoformat(v) if v else None for v in (record["date"], record.get("before", "")))


def note_seen(state: Any, user_id: str, today: date) -> None:
    """Remember the days of the user's last two visits."""
    try:
        last, _ = _seen(state, user_id)
        if last != today:
            state.put_daily("seen", user_id, {"date": today.isoformat(), "before": last.isoformat() if last else ""})
    except Exception:  # noqa: BLE001 - never worth failing a turn
        logger.warning("Could not note the user's visit", exc_info=True)


def catch_up_start(state: Any, user_id: str, today: date) -> date:
    """The day of the visit before today's, when that was a while ago."""
    last, before = _seen(state, user_id)
    since = before if last == today else last
    if since and (today - since).days >= 2:
        return max(since, today - timedelta(days=MAX_DAYS - 1))
    return today - timedelta(days=DEFAULT_CATCH_UP_DAYS - 1)


def offer(state: Any, user_id: str, today: date, offered: str) -> tuple[str, str]:
    """``(line for the digest or "", the quiet spell it was offered for)``, once per spell."""
    try:
        last, _ = _seen(state, user_id)
    except Exception:  # noqa: BLE001
        logger.warning("Could not read the user's last visit", exc_info=True)
        return "", offered
    if last is None or (today - last).days < QUIET_DAYS or offered == last.isoformat():
        return "", offered
    return f'Been away? Say "catch me up" for the news since {last:%A}, {last:%b} {last.day}.', last.isoformat()
