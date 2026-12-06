"""A tool that searches English Wikipedia and returns short article summaries.

Wikipedia's API is free and needs no key, which makes it a good first
"real world" tool to learn with.
"""

from __future__ import annotations

from typing import Any

import httpx

from agent_loop.tools.base import Tool, ToolError

API_URL = "https://en.wikipedia.org/w/api.php"
USER_AGENT = "agent-loop/0.1 (educational project)"
DEFAULT_TIMEOUT_SECONDS = 10.0
MAX_RESULTS = 5
SUMMARY_CHARACTERS = 800


class WikipediaSearch:
    """Searches Wikipedia. Pass your own ``httpx.Client`` to fake the network in tests."""

    def __init__(self, client: httpx.Client | None = None) -> None:
        self._client = client or httpx.Client(
            headers={"User-Agent": USER_AGENT},
            timeout=DEFAULT_TIMEOUT_SECONDS,
        )

    def search(self, query: str, limit: int = 3) -> str:
        query = query.strip()
        if not query:
            raise ToolError("The query is empty. Pass a few keywords to search for.")
        limit = max(1, min(limit, MAX_RESULTS))

        pages = self._fetch_pages(query, limit)
        if not pages:
            return f"No Wikipedia articles matched {query!r}. Try different keywords."

        pages.sort(key=lambda page: page.get("index", 0))
        return "\n\n".join(self._format_page(page) for page in pages)

    def _fetch_pages(self, query: str, limit: int) -> list[dict[str, Any]]:
        params: dict[str, str | int] = {
            "action": "query",
            "format": "json",
            "formatversion": 2,
            "generator": "search",
            "gsrsearch": query,
            "gsrlimit": limit,
            "prop": "extracts|info",
            "exintro": 1,
            "explaintext": 1,
            "exlimit": limit,
            "inprop": "url",
        }
        try:
            response = self._client.get(API_URL, params=params)
            response.raise_for_status()
        except httpx.HTTPError as error:
            raise ToolError(f"Wikipedia request failed: {error}. Try again later.") from None

        pages: list[dict[str, Any]] = response.json().get("query", {}).get("pages", [])
        return pages

    @staticmethod
    def _format_page(page: dict[str, Any]) -> str:
        summary = " ".join(page.get("extract", "").split())
        if len(summary) > SUMMARY_CHARACTERS:
            summary = summary[:SUMMARY_CHARACTERS].rsplit(" ", 1)[0] + " ..."
        return f"## {page['title']}\nURL: {page.get('fullurl', '')}\n{summary}"


def make_wikipedia_tool(client: httpx.Client | None = None) -> Tool:
    searcher = WikipediaSearch(client)
    return Tool(
        name="wikipedia_search",
        description=(
            "Search English Wikipedia and return the title, URL and intro of the top "
            "articles. Use it to look up facts about people, places, events and concepts."
        ),
        parameters={
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Keywords to search for."},
                "limit": {
                    "type": "integer",
                    "description": f"How many articles to return, 1 to {MAX_RESULTS}.",
                    "default": 3,
                },
            },
            "required": ["query"],
        },
        func=searcher.search,
    )
