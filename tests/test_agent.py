import pytest

from agent_loop.agent import (
    Agent,
    AgentEvent,
    FinalAnswer,
    MaxStepsExceededError,
    ModelThought,
    StepStarted,
    ToolFinished,
    ToolStarted,
)
from agent_loop.messages import AssistantTurn, ToolCall
from agent_loop.tools import ToolRegistry, calculator_tool
from tests.conftest import ScriptedLLM, answer, call_tool


def _agent(llm: ScriptedLLM, **kwargs: object) -> Agent:
    return Agent(llm, ToolRegistry([calculator_tool]), **kwargs)  # type: ignore[arg-type]


def test_returns_answer_without_tools() -> None:
    llm = ScriptedLLM([answer("  Hello!  ")])
    assert _agent(llm).run("Hi") == "Hello!"
    assert len(llm.calls) == 1
    assert llm.tools_seen[0][0]["function"]["name"] == "calculator"


def test_runs_tool_and_sends_result_back() -> None:
    llm = ScriptedLLM([call_tool("calculator", '{"expression": "6 * 7"}'), answer("42")])
    agent = _agent(llm)

    assert agent.run("What is 6 times 7?") == "42"

    second_request = llm.calls[1]
    assert second_request[-2]["tool_calls"][0]["function"]["name"] == "calculator"
    assert second_request[-1] == {
        "role": "tool",
        "tool_call_id": "call_1",
        "name": "calculator",
        "content": "42",
    }


def test_handles_several_tool_calls_in_one_turn() -> None:
    turn = AssistantTurn(
        content=None,
        tool_calls=[
            ToolCall(id="a", name="calculator", arguments='{"expression": "1 + 1"}'),
            ToolCall(id="b", name="calculator", arguments='{"expression": "2 + 2"}'),
        ],
    )
    llm = ScriptedLLM([turn, answer("2 and 4")])
    _agent(llm).run("Two sums")

    results = [m for m in llm.calls[1] if m["role"] == "tool"]
    assert [(m["tool_call_id"], m["content"]) for m in results] == [("a", "2"), ("b", "4")]


@pytest.mark.parametrize(
    ("name", "arguments", "expected_error"),
    [
        ("search_the_web", "{}", "there is no tool named 'search_the_web'"),
        ("calculator", "{not json", "must be valid JSON"),
        ("calculator", "[1, 2]", "must be a JSON object"),
        ("calculator", '{"expr": "1"}', "wrong arguments for calculator"),
        ("calculator", '{"expression": "1 / 0"}', "Division by zero"),
    ],
)
def test_tool_errors_are_fed_back_to_the_model(
    name: str, arguments: str, expected_error: str
) -> None:
    llm = ScriptedLLM([call_tool(name, arguments), answer("recovered")])

    assert _agent(llm).run("q") == "recovered"

    tool_message = llm.calls[1][-1]
    assert tool_message["role"] == "tool"
    assert tool_message["content"].startswith("Error:")
    assert expected_error in tool_message["content"]


def test_empty_arguments_mean_no_arguments() -> None:
    llm = ScriptedLLM([call_tool("calculator", ""), answer("done")])
    _agent(llm).run("q")
    assert "wrong arguments" in llm.calls[1][-1]["content"]


def test_stops_after_max_steps() -> None:
    looping = [call_tool("calculator", '{"expression": "1"}') for _ in range(3)]
    llm = ScriptedLLM(looping)

    with pytest.raises(MaxStepsExceededError, match="after 3 steps"):
        _agent(llm, max_steps=3).run("q")
    assert len(llm.calls) == 3


def test_rejects_invalid_max_steps() -> None:
    with pytest.raises(ValueError, match="at least 1"):
        _agent(ScriptedLLM([]), max_steps=0)


def test_remembers_conversation_until_reset() -> None:
    llm = ScriptedLLM([answer("Nice to meet you, Asha."), answer("Asha"), answer("I don't know")])
    agent = _agent(llm)

    agent.run("My name is Asha.")
    agent.run("What is my name?")
    assert [m["content"] for m in llm.calls[1] if m["role"] == "user"] == [
        "My name is Asha.",
        "What is my name?",
    ]

    agent.reset()
    agent.run("What is my name?")
    assert [m["role"] for m in llm.calls[2]] == ["system", "user"]


def test_emits_events_in_order() -> None:
    events: list[AgentEvent] = []
    thinking_turn = AssistantTurn(
        content="I should calculate this.",
        tool_calls=[ToolCall(id="c", name="calculator", arguments='{"expression": "2 + 2"}')],
    )
    llm = ScriptedLLM([thinking_turn, answer("4")])

    _agent(llm, on_event=events.append).run("2 + 2?")

    assert events == [
        StepStarted(1),
        ModelThought(1, "I should calculate this."),
        ToolStarted(1, "calculator", '{"expression": "2 + 2"}'),
        ToolFinished(1, "calculator", "4", is_error=False),
        StepStarted(2),
        FinalAnswer(2, "4"),
    ]


def test_messages_property_returns_a_copy() -> None:
    agent = _agent(ScriptedLLM([]))
    agent.messages.append({"role": "user", "content": "sneaky"})
    assert len(agent.messages) == 1
