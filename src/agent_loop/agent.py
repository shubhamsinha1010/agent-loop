"""The agent loop itself.

Every question goes through the same cycle until the model stops asking
for tools:

    1. THINK    send the conversation and tool list to the model
    2. ACT      if the model asked for tools, run them
    3. OBSERVE  add each tool result to the conversation, then go back to 1

When the model replies without asking for a tool, that reply is the answer.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from agent_loop.llm import LLMClient
from agent_loop.messages import (
    Message,
    ToolCall,
    system_message,
    tool_result_message,
    user_message,
)
from agent_loop.tools import ToolError, ToolRegistry, UnknownToolError

DEFAULT_MAX_STEPS = 8

SYSTEM_PROMPT = """\
You are a careful research assistant. Answer the user's question using the tools \
you have.

- Use the calculator for every calculation, even simple ones.
- Use wikipedia_search to look up facts instead of relying on memory.
- Use current_datetime when the answer depends on today's date.
- If a tool returns an error, read it, fix your call and try again.

When you have enough information, reply with a short, direct answer. If you used \
Wikipedia, end with a "Sources:" line listing the article titles."""


class AgentError(Exception):
    """Base class for errors the agent raises."""


class MaxStepsExceededError(AgentError):
    """Raised when the model is still calling tools after the step limit."""


# Events let callers watch the loop without the agent printing anything itself.


@dataclass(frozen=True, slots=True)
class StepStarted:
    step: int


@dataclass(frozen=True, slots=True)
class ModelThought:
    step: int
    text: str


@dataclass(frozen=True, slots=True)
class ToolStarted:
    step: int
    name: str
    arguments: str


@dataclass(frozen=True, slots=True)
class ToolFinished:
    step: int
    name: str
    result: str
    is_error: bool


@dataclass(frozen=True, slots=True)
class FinalAnswer:
    step: int
    text: str


AgentEvent = StepStarted | ModelThought | ToolStarted | ToolFinished | FinalAnswer
EventHandler = Callable[[AgentEvent], None]


class Agent:
    """Runs the think, act, observe loop and remembers the conversation."""

    def __init__(
        self,
        llm: LLMClient,
        tools: ToolRegistry,
        *,
        max_steps: int = DEFAULT_MAX_STEPS,
        system_prompt: str = SYSTEM_PROMPT,
        on_event: EventHandler | None = None,
    ) -> None:
        if max_steps < 1:
            raise ValueError("max_steps must be at least 1.")
        self._llm = llm
        self._tools = tools
        self._max_steps = max_steps
        self._system_prompt = system_prompt
        self._on_event = on_event
        self._messages: list[Message] = [system_message(system_prompt)]

    @property
    def messages(self) -> list[Message]:
        """A copy of the conversation so far, including tool calls and results."""
        return list(self._messages)

    def reset(self) -> None:
        """Forget the conversation and start fresh."""
        self._messages = [system_message(self._system_prompt)]

    def run(self, question: str) -> str:
        """Answer one question, calling tools as many times as the model needs."""
        self._messages.append(user_message(question))
        tool_schemas = self._tools.schemas()

        for step in range(1, self._max_steps + 1):
            self._emit(StepStarted(step))

            # 1. THINK
            turn = self._llm.complete(self._messages, tool_schemas)
            self._messages.append(turn.to_message())

            if turn.is_final:
                answer = (turn.content or "").strip()
                self._emit(FinalAnswer(step, answer))
                return answer

            if turn.content:
                self._emit(ModelThought(step, turn.content.strip()))

            # 2. ACT and 3. OBSERVE
            for call in turn.tool_calls:
                self._handle_tool_call(step, call)

        raise MaxStepsExceededError(
            f"No final answer after {self._max_steps} steps. "
            "Try a simpler question or raise the step limit."
        )

    def _handle_tool_call(self, step: int, call: ToolCall) -> None:
        self._emit(ToolStarted(step, call.name, call.arguments))
        result, is_error = self._execute(call)
        self._emit(ToolFinished(step, call.name, result, is_error))
        self._messages.append(tool_result_message(call.id, call.name, result))

    def _execute(self, call: ToolCall) -> tuple[str, bool]:
        """Run one tool call and return ``(result, is_error)``.

        Errors are returned to the model as text instead of being raised. This
        is what lets the model notice a mistake and correct itself on the next
        step.
        """
        try:
            tool = self._tools.get(call.name)
        except UnknownToolError:
            available = ", ".join(self._tools.names)
            return f"Error: there is no tool named {call.name!r}. Available: {available}.", True

        try:
            arguments = _parse_arguments(call.arguments)
        except ValueError as error:
            return f"Error: {error}", True

        try:
            return tool.run(arguments), False
        except ToolError as error:
            return f"Error: {error}", True
        except TypeError:
            return (
                f"Error: wrong arguments for {call.name}. "
                f"Expected parameters: {json.dumps(tool.parameters)}."
            ), True

    def _emit(self, event: AgentEvent) -> None:
        if self._on_event is not None:
            self._on_event(event)


def _parse_arguments(raw: str) -> dict[str, Any]:
    if not raw.strip():
        return {}
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        raise ValueError(f"arguments must be valid JSON, got {raw!r}.") from None
    if not isinstance(parsed, dict):
        raise ValueError(f"arguments must be a JSON object, got {raw!r}.")
    return parsed


__all__ = [
    "SYSTEM_PROMPT",
    "Agent",
    "AgentError",
    "AgentEvent",
    "EventHandler",
    "FinalAnswer",
    "MaxStepsExceededError",
    "ModelThought",
    "StepStarted",
    "ToolFinished",
    "ToolStarted",
]
