"""The model side of the loop: an ``LLMClient`` interface and a Groq implementation."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Protocol, cast

from groq import Groq

from agent_loop.messages import AssistantTurn, Message, ToolCall

if TYPE_CHECKING:
    from groq.types.chat import ChatCompletionMessageParam, ChatCompletionToolParam

DEFAULT_TEMPERATURE = 0.2


class LLMClient(Protocol):
    """Anything that can take the conversation so far and return the model's next turn."""

    def complete(self, messages: list[Message], tools: list[dict[str, Any]]) -> AssistantTurn: ...


class GroqClient:
    """Calls Groq's chat completions API with tool definitions attached.

    The Groq SDK already retries rate limits, timeouts and 5xx errors with
    exponential backoff, so this class only sets how many times.
    """

    def __init__(
        self,
        api_key: str,
        model: str,
        *,
        temperature: float = DEFAULT_TEMPERATURE,
        max_retries: int = 3,
        timeout_seconds: float = 60.0,
        client: Groq | None = None,
    ) -> None:
        self.model = model
        self._temperature = temperature
        self._client = client or Groq(
            api_key=api_key, max_retries=max_retries, timeout=timeout_seconds
        )

    def complete(self, messages: list[Message], tools: list[dict[str, Any]]) -> AssistantTurn:
        options: dict[str, Any] = {}
        if tools:
            options["tools"] = cast("list[ChatCompletionToolParam]", tools)
            options["tool_choice"] = "auto"

        response = self._client.chat.completions.create(
            model=self.model,
            messages=cast("list[ChatCompletionMessageParam]", messages),
            temperature=self._temperature,
            **options,
        )
        message = response.choices[0].message
        tool_calls = [
            ToolCall(id=call.id, name=call.function.name, arguments=call.function.arguments)
            for call in message.tool_calls or []
        ]
        return AssistantTurn(content=message.content, tool_calls=tool_calls)
