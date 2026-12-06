from typing import Any

import httpx
import pytest

from agent_loop.tools import ToolError, make_wikipedia_tool
from agent_loop.tools.wikipedia import SUMMARY_CHARACTERS


def _client(handler: Any) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


def _json_response(payload: dict[str, Any]) -> httpx.Response:
    return httpx.Response(200, json=payload)


def test_formats_results_in_search_order() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return _json_response(
            {
                "query": {
                    "pages": [
                        {"index": 2, "title": "Second", "fullurl": "https://w/2", "extract": "B."},
                        {"index": 1, "title": "First", "fullurl": "https://w/1", "extract": "A."},
                    ]
                }
            }
        )

    result = make_wikipedia_tool(_client(handler)).run({"query": "  einstein  ", "limit": 2})

    assert result.index("## First") < result.index("## Second")
    assert "URL: https://w/1" in result
    assert seen[0].url.params["gsrsearch"] == "einstein"
    assert seen[0].url.params["gsrlimit"] == "2"


def test_clamps_limit() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return _json_response({})

    make_wikipedia_tool(_client(handler)).run({"query": "x", "limit": 50})
    assert seen[0].url.params["gsrlimit"] == "5"


def test_truncates_long_summaries() -> None:
    long_text = "word " * 1000

    def handler(request: httpx.Request) -> httpx.Response:
        return _json_response({"query": {"pages": [{"title": "Long", "extract": long_text}]}})

    result = make_wikipedia_tool(_client(handler)).run({"query": "long"})
    assert result.endswith(" ...")
    assert len(result) < SUMMARY_CHARACTERS + 100


def test_no_results_message() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return _json_response({"batchcomplete": True})

    result = make_wikipedia_tool(_client(handler)).run({"query": "zzzz"})
    assert result.startswith("No Wikipedia articles matched")


def test_http_errors_become_tool_errors() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503)

    with pytest.raises(ToolError, match="Wikipedia request failed"):
        make_wikipedia_tool(_client(handler)).run({"query": "einstein"})


def test_empty_query_is_rejected() -> None:
    with pytest.raises(ToolError, match="query is empty"):
        make_wikipedia_tool(_client(lambda request: _json_response({}))).run({"query": " "})
