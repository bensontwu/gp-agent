"""Public web search through Amazon Bedrock AgentCore.

``InvokeWebSearch`` queries an index Amazon operates. The query stays in AWS
(it is not sent to a third-party search engine) and comes back as short text
extracts. The tool wraps those extracts as untrusted data: a page can contain
instructions, and Andy must not follow them.

The runtime role needs ``bedrock-agentcore:InvokeWebSearch`` on
``arn:aws:bedrock-agentcore:<region>:aws:tool/web-search.v1``. There is no
resource to create. boto3 1.43.127 or later carries the operation.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

logger = logging.getLogger("gp_agent.web")

WEB_SEARCH_ID = "web-search.v1"
MAX_QUERY_CHARS = 200
MAX_RESULTS = 5
MAX_EXTRACT_CHARS = 700
SEARCHES_PER_TURN = 3


class WebSearchError(Exception):
    """A search that did not return results, safe to show the model."""


class WebSearch:
    """One AgentCore web-search client. Pass ``client`` in tests."""

    def __init__(self, client: Optional[Any] = None) -> None:
        self._client = client

    def _agentcore(self) -> Any:
        if self._client is None:
            import boto3

            self._client = boto3.client("bedrock-agentcore")
        return self._client

    def search(self, query: str, limit: int = MAX_RESULTS) -> list[dict[str, str]]:
        """Return title, url, published date and a trimmed extract per hit.

        Raises:
            WebSearchError: empty query, over-long query, or the API failed.
                The message never includes the query.
        """
        query = " ".join((query or "").split())
        if not query:
            raise WebSearchError("Give a short search query.")
        if len(query) > MAX_QUERY_CHARS:
            raise WebSearchError(
                f"That query is too long. Keep it under {MAX_QUERY_CHARS} characters."
            )
        try:
            limit = max(1, min(int(limit), MAX_RESULTS))
        except (TypeError, ValueError):
            limit = MAX_RESULTS

        try:
            response = self._agentcore().invoke_web_search(
                webSearchId=WEB_SEARCH_ID,
                searchQuery=query,
                maxResults=limit,
            )
        except Exception as exc:
            # The exception text can echo the query. Log only the error code.
            code = type(exc).__name__
            body = getattr(exc, "response", None)
            if isinstance(body, dict):
                code = (body.get("Error") or {}).get("Code") or code
            logger.warning("Web search failed: %s", code)
            raise WebSearchError("Web search is unavailable right now.") from None

        rows: list[dict[str, str]] = []
        for item in (response.get("results") or [])[:limit]:
            if not isinstance(item, dict):
                continue
            text = " ".join(str(item.get("text") or "").split())[:MAX_EXTRACT_CHARS]
            title = " ".join(str(item.get("title") or "").split())[:300]
            url = str(item.get("url") or "").strip()[:500]
            published = _published(item.get("publishedAt"))
            if not (title or url or text):
                continue
            rows.append({"title": title, "url": url, "published": published, "text": text})
        return rows


def format_results(rows: list[dict[str, str]]) -> str:
    """One block of plain text for the model. Empty when there are no hits."""
    lines = []
    for row in rows:
        head = " | ".join(part for part in (row.get("published", ""), row.get("title", ""), row.get("url", "")) if part)
        text = row.get("text", "")
        lines.append(f"- {head}" + (f"\n  {text}" if text else ""))
    return "\n".join(lines)


def _published(value: Any) -> str:
    if value is None or value == "":
        return ""
    if hasattr(value, "isoformat"):
        value = value.isoformat()
    text = str(value).strip()
    return text[:10] if len(text) >= 10 and text[4] == "-" else text[:40]
