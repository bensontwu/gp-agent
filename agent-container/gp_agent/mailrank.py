"""Rank emails by how well their full text matches some keywords.

Gmail's API returns matches newest first with a short snippet, so the right
email is easily missed. This ranks a batch of already-fetched emails with
SQLite FTS5 (BM25, with stemming, so "invoice" also finds "invoices") and
returns the passage that matched. The table lives in memory for one call:
no copy of the mailbox is kept.
"""

from __future__ import annotations

import re
import sqlite3
from contextlib import closing
from typing import Any

MAX_TERMS = 20
PASSAGE_TOKENS = 40  # FTS5 allows up to 64
_STOPWORDS = frozenset(
    "a about an and any are at be by did do does for from had has have how i in is it me my of on or "
    "our that the their they this to was we were what when where which who with you your".split()
)


def rank(emails: list[dict[str, Any]], keywords: str, limit: int) -> list[dict[str, Any]]:
    """Best ``limit`` emails, one per thread, each with a ``passage`` added.

    Emails matching none of the keywords follow the ranked ones in their
    original order (Gmail matched them for another reason, e.g. the sender).
    """
    terms = [t for t in re.findall(r"\w+", (keywords or "").lower()) if t not in _STOPWORDS][:MAX_TERMS]
    hits: list[tuple[int, str]] = []
    if terms and emails:
        with closing(sqlite3.connect(":memory:")) as db:
            db.execute("CREATE VIRTUAL TABLE mail USING fts5(subject, people, body, tokenize='porter unicode61')")
            db.executemany(
                "INSERT INTO mail(rowid, subject, people, body) VALUES (?, ?, ?, ?)",
                [(i, e["subject"], f"{e['from']} {e['to']}", e["body"]) for i, e in enumerate(emails)],
            )
            # Terms are \w+ only and quoted, so they can't be read as FTS syntax.
            hits = db.execute(
                f"SELECT rowid, snippet(mail, 2, '', '', '…', {PASSAGE_TOKENS}) FROM mail "
                "WHERE mail MATCH ? ORDER BY bm25(mail, 4.0, 2.0, 1.0), rowid",
                (" OR ".join(f'"{t}"' for t in terms),),
            ).fetchall()

    matched = {i for i, _ in hits}
    rest = [(i, e["body"][:300]) for i, e in enumerate(emails) if i not in matched]
    out, threads = [], set()
    for i, passage in [*hits, *rest]:
        thread = emails[i].get("thread_id") or emails[i]["id"]
        if thread in threads:
            continue
        threads.add(thread)
        out.append({**emails[i], "passage": " ".join(passage.split())})
        if len(out) == limit:
            break
    return out
