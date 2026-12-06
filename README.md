# agent-loop

[![CI](https://github.com/shubhamsinha1010/agent-loop/actions/workflows/ci.yml/badge.svg)](https://github.com/shubhamsinha1010/agent-loop/actions/workflows/ci.yml)

A small, readable **LLM agent loop** built from scratch in Python on the
[Groq API](https://console.groq.com/docs/tool-use/overview). No agent framework:
the whole loop is about 100 lines in [`agent.py`](src/agent_loop/agent.py), so you
can read exactly how an agent decides, acts and observes.

The agent is a research assistant with three tools: a safe **calculator**, a
**Wikipedia search**, and the **current date and time**. Here is the kind of trace `--verbose` prints
(the exact steps vary from run to run):

```text
$ agent-loop ask -v "How many years ago did Einstein publish special relativity?"

--- step 1 ---
[act]     wikipedia_search({"query": "special relativity Einstein 1905"})
[observe] ## Special relativity URL: https://en.wikipedia.org/wiki/Special_relativity ...
[act]     current_datetime({})
[observe] Sunday, 06 December 2026, 05:30 UTC ...

--- step 2 ---
[act]     calculator({"expression": "2026 - 1905"})
[observe] 121

--- step 3 ---
[answer]  ready

Einstein published special relativity in 1905, which is 121 years ago.
Sources: Special relativity
```

## How the loop works

An LLM on its own can only produce text. An **agent** wraps the model in a loop
and gives it tools. On every step the model either asks for a tool or gives a
final answer:

```mermaid
flowchart TD
    Q([User question]) --> T
    T["1. THINK<br/>send history + tool list to the model"] --> D{Did the model<br/>ask for a tool?}
    D -- yes --> A["2. ACT<br/>run the tool in Python"]
    A --> O["3. OBSERVE<br/>add the result to the history"]
    O --> T
    D -- no --> F([Final answer])
```

Four ideas make it work:

1. **Tools are described with JSON Schema.** The model never runs code. It
   returns a tool name and JSON arguments, and our code runs the function
   ([`tools/base.py`](src/agent_loop/tools/base.py)).
2. **The history is the memory.** Every model turn and every tool result is
   appended to a list of messages that is sent in full on the next step
   ([`messages.py`](src/agent_loop/messages.py)).
3. **Errors go back to the model.** Bad JSON, an unknown tool or a failing tool
   becomes an `Error: ...` tool result, so the model can fix its call on the
   next step instead of crashing the program.
4. **There is always a step limit.** A confused model could call tools forever,
   so the loop stops after `max_steps` and raises `MaxStepsExceededError`.

## Quickstart

Requires Python 3.11 or newer and a free [Groq API key](https://console.groq.com/keys).

```bash
git clone https://github.com/shubhamsinha1010/agent-loop.git
cd agent-loop
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

cp .env.example .env               # then put your key in GROQ_API_KEY
```

## Usage

```bash
agent-loop ask "What is the square root of the year the Eiffel Tower opened?"
agent-loop ask -v "Who wrote Godan, and how old were they when it was published?"
agent-loop chat -v                 # multi-turn chat that remembers context
agent-loop tools                   # list available tools
python -m agent_loop ask "..."     # same thing without the console script
```

| Option            | Environment variable | Default               |
| ----------------- | -------------------- | --------------------- |
|                   | `GROQ_API_KEY`       | required              |
| `--model`         | `GROQ_MODEL`         | `openai/gpt-oss-120b` |
| `--max-steps`     | `AGENT_MAX_STEPS`    | `8`                   |
| `-v, --verbose`   |                      | off                   |

Any [Groq model that supports tool use](https://console.groq.com/docs/tool-use/overview)
works, for example `llama-3.3-70b-versatile` or `qwen/qwen3.8-27b`.

## Use it from Python

```python
from agent_loop import Agent, default_registry
from agent_loop.llm import GroqClient

agent = Agent(GroqClient(api_key="gsk_...", model="openai/gpt-oss-120b"), default_registry())
print(agent.run("What is 17% of 2,340?"))
```

## Add your own tool

A tool is a function that returns a string, plus a schema for its arguments.

```python
from agent_loop import Tool, default_registry


def word_count(text: str) -> str:
    return str(len(text.split()))


tools = default_registry()
tools.register(
    Tool(
        name="word_count",
        description="Count the words in a piece of text.",
        parameters={
            "type": "object",
            "properties": {"text": {"type": "string"}},
            "required": ["text"],
        },
        func=word_count,
    )
)
```

Raise `ToolError("...")` inside a tool when the call cannot succeed. The message
is sent to the model, so write it as advice on how to fix the call.

## Project structure

```text
agent-loop/
├── src/agent_loop/
│   ├── agent.py          # the think, act, observe loop and its events
│   ├── llm.py            # LLMClient interface and the Groq implementation
│   ├── messages.py       # provider-neutral message and tool-call types
│   ├── config.py         # settings from environment variables and .env
│   ├── cli.py            # `agent-loop ask | chat | tools`
│   └── tools/
│       ├── base.py       # Tool, ToolRegistry, ToolError
│       ├── calculator.py # safe maths without eval()
│       ├── clock.py      # current date and time
│       └── wikipedia.py  # Wikipedia search, no key needed
├── tests/                # pytest suite; a scripted fake LLM, no network
├── .github/workflows/    # CI: ruff, mypy and pytest on Python 3.11 to 3.13
└── pyproject.toml
```

The agent depends only on the `LLMClient` protocol, not on Groq. To try another
provider, write a class with a `complete(messages, tools)` method that returns an
`AssistantTurn`.

## Development

```bash
make check       # lint, type check and test
make format      # auto-format and fix lint issues
```

The tests never call Groq or Wikipedia. The agent is tested with a scripted
fake model ([`tests/conftest.py`](tests/conftest.py)), Wikipedia with
`httpx.MockTransport`, and the Groq client with the real SDK over a fake HTTP
transport.

## Ideas to try next

- Stream the final answer token by token.
- Add a tool that reads local files, then a guard that limits which folders it can open.
- Ask the model to write a plan before its first tool call and compare the results.
- Rebuild the same agent with LangChain or LlamaIndex and compare it with this loop.
- Expose the tools as an MCP server so other clients can use them.

## License

[MIT](LICENSE)
