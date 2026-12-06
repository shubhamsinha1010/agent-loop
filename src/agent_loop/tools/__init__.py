"""Tools the agent can call, and a helper that bundles the default set."""

from agent_loop.tools.base import Tool, ToolError, ToolRegistry, UnknownToolError
from agent_loop.tools.calculator import calculator_tool
from agent_loop.tools.clock import make_clock_tool
from agent_loop.tools.wikipedia import make_wikipedia_tool


def default_registry() -> ToolRegistry:
    """Return a registry with every built-in tool."""
    return ToolRegistry([calculator_tool, make_clock_tool(), make_wikipedia_tool()])


__all__ = [
    "Tool",
    "ToolError",
    "ToolRegistry",
    "UnknownToolError",
    "calculator_tool",
    "default_registry",
    "make_clock_tool",
    "make_wikipedia_tool",
]
