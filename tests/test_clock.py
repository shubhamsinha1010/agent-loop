from datetime import UTC, datetime

from agent_loop.tools import make_clock_tool


def test_reports_the_given_time() -> None:
    tool = make_clock_tool(now=lambda: datetime(2026, 12, 6, 5, 30, tzinfo=UTC))
    result = tool.run({})
    assert result.startswith("Sunday, 06 December 2026, 05:30 UTC")
    assert "2026-12-06T05:30:00+00:00" in result
