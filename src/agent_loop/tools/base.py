"""The building blocks every tool shares: the ``Tool`` type and a registry.

A tool is a plain Python function plus a JSON Schema that tells the model
what arguments it takes. The registry is how the agent finds a tool by the
name the model asks for.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any

JsonSchema = dict[str, Any]


class ToolError(Exception):
    """Raised by a tool when it cannot do what was asked.

    The agent sends the message back to the model, so write it for the model:
    say what went wrong and how to fix the call.
    """


class UnknownToolError(KeyError):
    """Raised when the registry has no tool with the requested name."""


@dataclass(frozen=True, slots=True)
class Tool:
    """A function the model is allowed to call."""

    name: str
    description: str
    parameters: JsonSchema
    func: Callable[..., str]

    def schema(self) -> dict[str, Any]:
        """Return the tool definition in the OpenAI-compatible format Groq expects."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }

    def run(self, arguments: dict[str, Any]) -> str:
        """Call the underlying function with the model's arguments."""
        return self.func(**arguments)


class ToolRegistry:
    """Holds the tools an agent may use, keyed by name."""

    def __init__(self, tools: list[Tool] | None = None) -> None:
        self._tools: dict[str, Tool] = {}
        for tool in tools or []:
            self.register(tool)

    def register(self, tool: Tool) -> None:
        if tool.name in self._tools:
            raise ValueError(f"A tool named {tool.name!r} is already registered.")
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool:
        try:
            return self._tools[name]
        except KeyError:
            raise UnknownToolError(name) from None

    def schemas(self) -> list[dict[str, Any]]:
        return [tool.schema() for tool in self._tools.values()]

    @property
    def names(self) -> list[str]:
        return list(self._tools)

    def __contains__(self, name: object) -> bool:
        return name in self._tools

    def __iter__(self) -> Iterator[Tool]:
        return iter(self._tools.values())

    def __len__(self) -> int:
        return len(self._tools)
