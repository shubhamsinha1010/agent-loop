import pytest

from agent_loop.tools import Tool, ToolRegistry, UnknownToolError, default_registry


def _echo_tool(name: str = "echo") -> Tool:
    return Tool(
        name=name,
        description="Echo the text back.",
        parameters={"type": "object", "properties": {"text": {"type": "string"}}},
        func=lambda text: text,
    )


def test_register_and_get() -> None:
    registry = ToolRegistry([_echo_tool()])
    assert "echo" in registry
    assert len(registry) == 1
    assert registry.get("echo").run({"text": "hi"}) == "hi"


def test_duplicate_names_are_rejected() -> None:
    registry = ToolRegistry([_echo_tool()])
    with pytest.raises(ValueError, match="already registered"):
        registry.register(_echo_tool())


def test_unknown_tool_raises() -> None:
    with pytest.raises(UnknownToolError):
        ToolRegistry().get("missing")


def test_schema_uses_function_format() -> None:
    schema = _echo_tool().schema()
    assert schema["type"] == "function"
    assert schema["function"]["name"] == "echo"
    assert schema["function"]["parameters"]["properties"]["text"] == {"type": "string"}


def test_default_registry_has_builtin_tools() -> None:
    assert default_registry().names == ["calculator", "current_datetime", "wikipedia_search"]
