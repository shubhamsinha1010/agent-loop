"""Shared test helpers: a scripted fake model so tests never call a real API."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import pytest

from agent_loop.messages import AssistantTurn, Message, ToolCall


class ScriptedLLM:
    """Returns pre-written turns in order and records what it was sent."""

    def __init__(self, turns: Iterable[AssistantTurn]) -> None:
        self._turns = list(turns)
        self.calls: list[list[Message]] = []
        self.tools_seen: list[list[dict[str, Any]]] = []

    def complete(self, messages: list[Message], tools: list[dict[str, Any]]) -> AssistantTurn:
        self.calls.append(list(messages))
        self.tools_seen.append(tools)
        if not self._turns:
            raise AssertionError("ScriptedLLM ran out of turns.")
        return self._turns.pop(0)


def answer(text: str) -> AssistantTurn:
    return AssistantTurn(content=text)


def call_tool(name: str, arguments: str, call_id: str = "call_1") -> AssistantTurn:
    return AssistantTurn(
        content=None, tool_calls=[ToolCall(id=call_id, name=name, arguments=arguments)]
    )


@pytest.fixture(autouse=True)
def _no_real_groq_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make sure no test picks up a real key from the developer's environment."""
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_MODEL", raising=False)
    monkeypatch.delenv("AGENT_MAX_STEPS", raising=False)
