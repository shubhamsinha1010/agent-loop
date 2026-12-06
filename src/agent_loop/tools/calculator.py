"""A safe calculator tool.

LLMs are bad at exact arithmetic, so the agent hands maths to this tool.
It parses the expression into a syntax tree and evaluates only numbers,
operators and a short list of math functions. It never calls ``eval``.
"""

from __future__ import annotations

import ast
import math
import operator
from collections.abc import Callable

from agent_loop.tools.base import Tool, ToolError

_MAX_EXPONENT = 1000
_MAX_EXPRESSION_LENGTH = 500
_MAX_EXACT_INTEGER = 1e16

_BINARY_OPERATORS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPERATORS: dict[type[ast.unaryop], Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_FUNCTIONS: dict[str, Callable[..., float]] = {
    "abs": abs,
    "round": round,
    "sqrt": math.sqrt,
    "log": math.log,
    "log10": math.log10,
    "exp": math.exp,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "floor": math.floor,
    "ceil": math.ceil,
}

_CONSTANTS: dict[str, float] = {"pi": math.pi, "e": math.e}


def evaluate(expression: str) -> float:
    """Evaluate a maths expression such as ``"2 * (3 + 4) ** 2"``."""
    if len(expression) > _MAX_EXPRESSION_LENGTH:
        raise ToolError("Expression is too long. Break it into smaller calculations.")
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError:
        raise ToolError(f"Could not parse {expression!r}. Use Python maths syntax.") from None
    return _evaluate_node(tree.body)


def _evaluate_node(node: ast.expr) -> float:
    if isinstance(node, ast.Constant) and isinstance(node.value, int | float):
        return node.value
    if isinstance(node, ast.Name) and node.id in _CONSTANTS:
        return _CONSTANTS[node.id]
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPERATORS:
        return _UNARY_OPERATORS[type(node.op)](_evaluate_node(node.operand))
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPERATORS:
        return _evaluate_binary(node)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        return _evaluate_call(node.func.id, node)
    raise ToolError(f"Unsupported expression: {ast.unparse(node)!r}.")


def _evaluate_binary(node: ast.BinOp) -> float:
    left = _evaluate_node(node.left)
    right = _evaluate_node(node.right)
    if isinstance(node.op, ast.Pow) and abs(right) > _MAX_EXPONENT:
        raise ToolError(f"Exponent {right} is too large (limit {_MAX_EXPONENT}).")
    try:
        return _BINARY_OPERATORS[type(node.op)](left, right)
    except ZeroDivisionError:
        raise ToolError("Division by zero.") from None
    except OverflowError:
        raise ToolError("The result is too large to represent.") from None


def _evaluate_call(name: str, node: ast.Call) -> float:
    if name not in _FUNCTIONS:
        allowed = ", ".join(sorted(_FUNCTIONS))
        raise ToolError(f"Unknown function {name!r}. Allowed functions: {allowed}.")
    if node.keywords:
        raise ToolError("Keyword arguments are not supported.")
    args = [_evaluate_node(arg) for arg in node.args]
    try:
        return _FUNCTIONS[name](*args)
    except (TypeError, ValueError) as error:
        raise ToolError(f"{name}() failed: {error}.") from None


def _format_number(value: float) -> str:
    if isinstance(value, float) and value.is_integer() and abs(value) < _MAX_EXACT_INTEGER:
        return str(int(value))
    return str(value)


def calculate(expression: str) -> str:
    """Tool entry point: evaluate the expression and return the result as text."""
    return _format_number(evaluate(expression))


calculator_tool = Tool(
    name="calculator",
    description=(
        "Evaluate a maths expression and return the exact result. Use this for any "
        "arithmetic instead of working it out yourself. Supports + - * / // % **, "
        "parentheses, pi, e and these functions: " + ", ".join(sorted(_FUNCTIONS)) + "."
    ),
    parameters={
        "type": "object",
        "properties": {
            "expression": {
                "type": "string",
                "description": "The expression to evaluate, for example '(1905 - 1879) * 12'.",
            }
        },
        "required": ["expression"],
    },
    func=calculate,
)
