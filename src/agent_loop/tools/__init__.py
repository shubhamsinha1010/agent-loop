"""Tools the agent can call."""

from agent_loop.tools.base import Tool, ToolError, ToolRegistry, UnknownToolError
from agent_loop.tools.calculator import calculator_tool
from agent_loop.tools.wikipedia import make_wikipedia_tool

__all__ = [
    "Tool",
    "ToolError",
    "ToolRegistry",
    "UnknownToolError",
    "calculator_tool",
    "make_wikipedia_tool",
]
