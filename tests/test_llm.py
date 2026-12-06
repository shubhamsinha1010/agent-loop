import json
from types import SimpleNamespace
from typing import Any, cast

import httpx
from groq import Groq

from agent_loop.llm import GroqClient


class FakeCompletions:
    def __init__(self, message: SimpleNamespace) -> None:
        self._message = message
        self.kwargs: dict[str, Any] = {}

    def create(self, **kwargs: Any) -> SimpleNamespace:
        self.kwargs = kwargs
        return SimpleNamespace(choices=[SimpleNamespace(message=self._message)])


def _client(message: SimpleNamespace) -> tuple[GroqClient, FakeCompletions]:
    completions = FakeCompletions(message)
    fake_groq = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    client = GroqClient(api_key="unused", model="test-model", client=cast(Groq, fake_groq))
    return client, completions


def test_parses_tool_calls() -> None:
    tool_call = SimpleNamespace(
        id="call_9", function=SimpleNamespace(name="calculator", arguments='{"expression":"1"}')
    )
    client, completions = _client(SimpleNamespace(content=None, tool_calls=[tool_call]))
    tools = [{"type": "function", "function": {"name": "calculator"}}]

    turn = client.complete([{"role": "user", "content": "hi"}], tools)

    assert turn.content is None
    assert turn.tool_calls[0].id == "call_9"
    assert turn.tool_calls[0].name == "calculator"
    assert completions.kwargs["model"] == "test-model"
    assert completions.kwargs["tools"] == tools
    assert completions.kwargs["tool_choice"] == "auto"


def test_plain_answer_without_tools() -> None:
    client, completions = _client(SimpleNamespace(content="Hello", tool_calls=None))

    turn = client.complete([{"role": "user", "content": "hi"}], [])

    assert turn.is_final
    assert turn.content == "Hello"
    assert "tools" not in completions.kwargs


def test_works_with_the_real_sdk_over_fake_http() -> None:
    """Run the real Groq SDK against a fake HTTP server to check the wire format."""
    requests: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-1",
                "object": "chat.completion",
                "created": 0,
                "model": "test-model",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {
                                        "name": "calculator",
                                        "arguments": '{"expression": "2+2"}',
                                    },
                                }
                            ],
                        },
                    }
                ],
            },
        )

    sdk = Groq(api_key="test", http_client=httpx.Client(transport=httpx.MockTransport(handler)))
    client = GroqClient(api_key="test", model="test-model", client=sdk)
    tools = [{"type": "function", "function": {"name": "calculator", "parameters": {}}}]

    turn = client.complete([{"role": "user", "content": "2+2?"}], tools)

    assert turn.tool_calls[0].arguments == '{"expression": "2+2"}'
    assert requests[0]["model"] == "test-model"
    assert requests[0]["tools"] == tools
