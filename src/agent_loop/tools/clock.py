"""A tool that tells the model today's date and time.

Models do not know what day it is, so questions like "how many years ago"
need this.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime

from agent_loop.tools.base import Tool

Clock = Callable[[], datetime]


def _utc_now() -> datetime:
    return datetime.now(UTC)


def make_clock_tool(now: Clock = _utc_now) -> Tool:
    """Build the tool. Pass ``now`` to freeze time in tests."""

    def current_datetime() -> str:
        moment = now()
        return f"{moment:%A, %d %B %Y, %H:%M} UTC (ISO 8601: {moment.isoformat()})"

    return Tool(
        name="current_datetime",
        description="Return the current date and time in UTC. Takes no arguments.",
        parameters={"type": "object", "properties": {}},
        func=current_datetime,
    )
