import io

import pytest

from agent_loop import cli
from agent_loop.agent import Agent, FinalAnswer, StepStarted, ToolFinished, ToolStarted
from agent_loop.config import ConfigError
from agent_loop.tools import ToolRegistry, calculator_tool
from tests.conftest import ScriptedLLM, answer, call_tool


@pytest.fixture(autouse=True)
def _skip_dotenv(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("agent_loop.config.load_dotenv", lambda: None)


def _fake_agent(monkeypatch: pytest.MonkeyPatch, llm: ScriptedLLM) -> None:
    agent = Agent(llm, ToolRegistry([calculator_tool]))
    monkeypatch.setattr(cli, "build_agent", lambda args, tools: agent)


def test_tools_command_lists_tools(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["tools"]) == cli.EXIT_OK
    assert "wikipedia_search" in capsys.readouterr().out


def test_missing_key_is_a_config_error(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["ask", "hi"]) == cli.EXIT_CONFIG_ERROR
    assert "GROQ_API_KEY is not set" in capsys.readouterr().err


def test_ask_prints_answer(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _fake_agent(monkeypatch, ScriptedLLM([answer("Paris")]))
    assert cli.main(["ask", "Capital of France?"]) == cli.EXIT_OK
    assert capsys.readouterr().out.strip() == "Paris"


def test_ask_reports_agent_errors(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    agent = Agent(
        ScriptedLLM([call_tool("calculator", '{"expression": "1"}')]),
        ToolRegistry([calculator_tool]),
        max_steps=1,
    )
    monkeypatch.setattr(cli, "build_agent", lambda args, tools: agent)
    assert cli.main(["ask", "q"]) == cli.EXIT_RUNTIME_ERROR
    assert "Agent error" in capsys.readouterr().err


def test_build_agent_applies_cli_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GROQ_API_KEY", "key")
    args = cli.build_parser().parse_args(["ask", "q", "--model", "m", "--max-steps", "2"])
    agent = cli.build_agent(args, ToolRegistry())
    assert agent._max_steps == 2
    assert agent._llm.model == "m"  # type: ignore[attr-defined]


def test_build_agent_rejects_bad_max_steps(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GROQ_API_KEY", "key")
    args = cli.build_parser().parse_args(["ask", "q", "--max-steps", "0"])
    with pytest.raises(ConfigError):
        cli.build_agent(args, ToolRegistry())


def test_chat_remembers_and_resets(capsys: pytest.CaptureFixture[str]) -> None:
    llm = ScriptedLLM([answer("Hi Asha"), answer("Fresh start")])
    agent = Agent(llm, ToolRegistry())
    stdin = io.StringIO("My name is Asha\n\nreset\nhello\nexit\n")

    assert cli.run_chat(agent, stdin) == cli.EXIT_OK

    output = capsys.readouterr().out
    assert "agent> Hi Asha" in output
    assert "Conversation cleared." in output
    assert [m["role"] for m in llm.calls[1]] == ["system", "user"]


def test_chat_ends_on_eof() -> None:
    assert cli.run_chat(Agent(ScriptedLLM([]), ToolRegistry()), io.StringIO("")) == cli.EXIT_OK


def test_event_printer_shows_each_stage() -> None:
    stream = io.StringIO()
    printer = cli.make_event_printer(stream)
    printer(StepStarted(1))
    printer(ToolStarted(1, "calculator", '{"expression": "1"}'))
    printer(ToolFinished(1, "calculator", "x" * 1000, is_error=True))
    printer(FinalAnswer(1, "done"))

    text = stream.getvalue()
    assert "--- step 1 ---" in text
    assert '[act]     calculator({"expression": "1"})' in text
    assert "[error]" in text
    assert "x" * (cli.PREVIEW_CHARACTERS + 1) not in text
