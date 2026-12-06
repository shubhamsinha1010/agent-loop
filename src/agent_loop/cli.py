"""Command-line interface: ``agent-loop ask``, ``agent-loop chat`` and ``agent-loop tools``."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from typing import TextIO

import groq

from agent_loop import __version__
from agent_loop.agent import (
    Agent,
    AgentError,
    AgentEvent,
    EventHandler,
    FinalAnswer,
    ModelThought,
    StepStarted,
    ToolFinished,
    ToolStarted,
)
from agent_loop.config import ConfigError, Settings
from agent_loop.llm import GroqClient
from agent_loop.tools import ToolRegistry, default_registry

EXIT_OK = 0
EXIT_RUNTIME_ERROR = 1
EXIT_CONFIG_ERROR = 2
PREVIEW_CHARACTERS = 300
EXIT_COMMANDS = frozenset({"exit", "quit", ":q"})


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agent-loop",
        description="Ask questions to an LLM agent that can use tools.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    subcommands = parser.add_subparsers(dest="command", required=True)

    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("-v", "--verbose", action="store_true", help="print every step of the loop")
    shared.add_argument("--model", help="Groq model to use (overrides GROQ_MODEL)")
    shared.add_argument(
        "--max-steps", type=int, help="most loop steps per question (overrides AGENT_MAX_STEPS)"
    )

    ask = subcommands.add_parser("ask", parents=[shared], help="answer one question and exit")
    ask.add_argument("question", help="the question to answer")

    subcommands.add_parser(
        "chat", parents=[shared], help="start an interactive chat that remembers context"
    )
    subcommands.add_parser("tools", help="list the tools the agent can use")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    tools = default_registry()

    if args.command == "tools":
        print_tools(tools)
        return EXIT_OK

    try:
        agent = build_agent(args, tools)
    except ConfigError as error:
        print(f"Configuration error: {error}", file=sys.stderr)
        return EXIT_CONFIG_ERROR

    if args.command == "ask":
        return run_ask(agent, args.question)
    return run_chat(agent)


def build_agent(args: argparse.Namespace, tools: ToolRegistry) -> Agent:
    settings = Settings.from_env()
    model = args.model or settings.model
    max_steps = args.max_steps if args.max_steps is not None else settings.max_steps
    if max_steps < 1:
        raise ConfigError("--max-steps must be at least 1.")

    llm = GroqClient(api_key=settings.groq_api_key, model=model)
    on_event = make_event_printer() if args.verbose else None
    return Agent(llm, tools, max_steps=max_steps, on_event=on_event)


def run_ask(agent: Agent, question: str) -> int:
    answer = _answer(agent, question)
    if answer is None:
        return EXIT_RUNTIME_ERROR
    print(answer)
    return EXIT_OK


def run_chat(agent: Agent, stdin: TextIO = sys.stdin) -> int:
    print("Chat started. Type 'reset' to forget the conversation or 'exit' to quit.")
    while True:
        print("\nyou> ", end="", flush=True)
        line = stdin.readline()
        if not line:
            print()
            return EXIT_OK
        question = line.strip()
        if not question:
            continue
        if question.lower() in EXIT_COMMANDS:
            return EXIT_OK
        if question.lower() == "reset":
            agent.reset()
            print("Conversation cleared.")
            continue

        answer = _answer(agent, question)
        if answer is not None:
            print(f"agent> {answer}")


def _answer(agent: Agent, question: str) -> str | None:
    """Run the agent and turn expected failures into readable messages."""
    try:
        return agent.run(question)
    except AgentError as error:
        print(f"Agent error: {error}", file=sys.stderr)
    except groq.AuthenticationError:
        print("Groq rejected the API key. Check GROQ_API_KEY in your .env.", file=sys.stderr)
    except groq.APIError as error:
        print(f"Groq API error: {error}", file=sys.stderr)
    return None


def print_tools(tools: ToolRegistry) -> None:
    for tool in tools:
        print(f"{tool.name}\n    {tool.description}\n")


def make_event_printer(stream: TextIO = sys.stderr) -> EventHandler:
    """Return a handler that prints each loop event, so you can watch the agent work."""

    def print_event(event: AgentEvent) -> None:
        match event:
            case StepStarted(step=step):
                print(f"\n--- step {step} ---", file=stream)
            case ModelThought(text=text):
                print(f"[think]   {text}", file=stream)
            case ToolStarted(name=name, arguments=arguments):
                print(f"[act]     {name}({arguments})", file=stream)
            case ToolFinished(result=result, is_error=is_error):
                label = "[error]  " if is_error else "[observe]"
                print(f"{label} {_preview(result)}", file=stream)
            case FinalAnswer():
                print("[answer]  ready\n", file=stream)

    return print_event


def _preview(text: str) -> str:
    flat = " ".join(text.split())
    if len(flat) <= PREVIEW_CHARACTERS:
        return flat
    return flat[:PREVIEW_CHARACTERS] + " ..."
