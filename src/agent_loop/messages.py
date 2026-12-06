"""Plain data types for the conversation between the agent and the model.

Keeping these separate from any SDK means the agent loop does not depend on
Groq. Another provider only needs a new ``LLMClient`` that returns them.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

Message = dict[str, Any]


def system_message(content: str) -> Message:
    return {"role": "system", "content": content}


def user_message(content: str) -> Message:
    return {"role": "user", "content": content}


def tool_result_message(call_id: str, name: str, content: str) -> Message:
    return {"role": "tool", "tool_call_id": call_id, "name": name, "content": content}


@dataclass(frozen=True, slots=True)
class ToolCall:
    """One request from the model to run a tool.

    ``arguments`` is the raw JSON string the model wrote. It may be invalid,
    which is why the agent parses it, not the client.
    """

    id: str
    name: str
    arguments: str


@dataclass(frozen=True, slots=True)
class AssistantTurn:
    """What the model said on one step: text, tool calls, or both."""

    content: str | None
    tool_calls: list[ToolCall] = field(default_factory=list)

    @property
    def is_final(self) -> bool:
        """A turn with no tool calls is the model's final answer."""
        return not self.tool_calls

    def to_message(self) -> Message:
        """Convert back to a chat message so it can go into the history."""
        message: Message = {"role": "assistant", "content": self.content or ""}
        if self.tool_calls:
            message["tool_calls"] = [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {"name": call.name, "arguments": call.arguments},
                }
                for call in self.tool_calls
            ]
        return message
