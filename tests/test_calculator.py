import re

import pytest

from agent_loop.tools import ToolError, calculator_tool
from agent_loop.tools.calculator import calculate


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("2 + 3 * 4", "14"),
        ("(2 + 3) * 4", "20"),
        ("2 ** 10", "1024"),
        ("7 / 2", "3.5"),
        ("7 // 2", "3"),
        ("-5 + 2", "-3"),
        ("sqrt(16) + abs(-1)", "5"),
        ("round(pi, 2)", "3.14"),
    ],
)
def test_evaluates_expressions(expression: str, expected: str) -> None:
    assert calculate(expression) == expected


@pytest.mark.parametrize(
    ("expression", "message"),
    [
        ("1 / 0", "Division by zero"),
        ("2 ** 100000", "too large"),
        ("__import__('os')", "Unknown function"),
        ("x + 1", "Unsupported expression"),
        ("2 +", "Could not parse"),
        ("'a' * 3", "Unsupported expression"),
        ("sqrt(-1)", "sqrt() failed"),
        ("round(1.5, ndigits=1)", "Keyword arguments"),
        ("1" * 600, "too long"),
    ],
)
def test_rejects_bad_expressions(expression: str, message: str) -> None:
    with pytest.raises(ToolError, match=re.escape(message)):
        calculate(expression)


def test_tool_runs_with_model_arguments() -> None:
    assert calculator_tool.run({"expression": "6 * 7"}) == "42"
