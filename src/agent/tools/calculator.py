"""Safe calculator: evaluates arithmetic with Python's AST, never eval()."""
from __future__ import annotations

import ast
import math
import operator

from ..errors import ToolError

_BIN = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_FUNCS = {"round": round, "abs": abs, "min": min, "max": max, "sqrt": math.sqrt}


def _eval(node):
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN:
        left, right = _eval(node.left), _eval(node.right)
        if isinstance(node.op, ast.Pow) and (abs(right) > 100 or abs(left) > 1e6):
            raise ToolError("Exponent too large.")
        try:
            return _BIN[type(node.op)](left, right)
        except ZeroDivisionError as e:
            raise ToolError("Division by zero.") from e
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
        return _UNARY[type(node.op)](_eval(node.operand))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCS and not node.keywords:
        return _FUNCS[node.func.id](*[_eval(a) for a in node.args])
    raise ToolError("Only numbers, + - * / // % **, parentheses and round/abs/min/max/sqrt are allowed.")


def calculate(expression: str) -> dict:
    if not expression or len(expression) > 300:
        raise ToolError("Expression is empty or too long.")
    expr = expression.replace("^", "**").replace("×", "*").replace("÷", "/").replace(",", "")
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as e:
        raise ToolError(f"Could not parse expression: {expression!r}") from e
    value = _eval(tree)
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            raise ToolError("Result is not a finite number.")
        value = round(value, 6)
    return {"expression": expression, "result": value}
