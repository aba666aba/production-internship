"""计算工具 —— 方案 5.3.2 工具清单之外、但 5.3.3 路由实验必需的第 8 个工具。

为什么需要它
------------
`docs/开发交接指南.md` 第 4.3 节的路由实验（RQ2）明确写着：

| 问题类型 | 示例 | 期望路由 |
| --- | --- | --- |
| 算术问题 | "3.14 乘以 2.56 等于多少？" | → **计算器**（不走检索，省 80% Token） |

而方案 5.3.2 的表格只列了 7 个工具、模块三产出清单却写"8 个已注册可调用的工具"
（`src/tools/README.md` 的"待确认"项）。**差的那一个就是计算器** ——
本文件按此实现，并把该结论回写到文档。

安全边界
--------
用 ``ast`` 白名单求值，**不做 eval**：只允许数字、四则运算、乘方、取模、
括号、常量（pi/e）与一组数学函数；任何属性访问、下标、导入、变量名一律拒绝。
"""

from __future__ import annotations

import ast
import math
import operator
import re
from typing import Any, Callable, Dict, List

from src.tools.base import BaseTool, ToolError, ToolResult

_BINARY_OPS: Dict[type, Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPS: Dict[type, Callable[[Any], Any]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_CONSTANTS: Dict[str, float] = {
    "pi": math.pi,
    "e": math.e,
    "tau": math.tau,
}

_FUNCTIONS: Dict[str, Callable[..., Any]] = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "sum": lambda *args: sum(args),
    "sqrt": math.sqrt,
    "log": math.log,
    "log10": math.log10,
    "log2": math.log2,
    "exp": math.exp,
    "pow": pow,
    "floor": math.floor,
    "ceil": math.ceil,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "factorial": math.factorial,
}

# 中文/全角口语写法 → 表达式（小模型与用户常这么写）
_ZH_OPERATORS = [
    ("乘以", "*"), ("乘", "*"), ("×", "*"), ("x 乘", "*"),
    ("除以", "/"), ("除", "/"), ("÷", "/"),
    ("加上", "+"), ("加", "+"), ("＋", "+"),
    ("减去", "-"), ("减", "-"), ("－", "-"),
    ("的平方", "**2"), ("平方", "**2"), ("的立方", "**3"), ("立方", "**3"),
    ("的", "*"),          # 「3 的 5 倍」→ 3*5（配合下面的「倍」处理）
]
_ZH_NOISE = re.compile(
    r"(等于多少|是多少|等于几|等于|多少|请|帮我|计算一下|计算|算一下|算算|结果|谢谢|？|\?|，|,|。)"
)
_FULLWIDTH = str.maketrans("０１２３４５６７８９．（）", "0123456789.()")


def normalize_expression(text: str) -> str:
    """把口语化/中文算式归一成可解析的表达式。"""
    expr = (text or "").strip().translate(_FULLWIDTH)
    expr = expr.replace("％", "%").replace(" ", "")
    for source, target in _ZH_OPERATORS:
        expr = expr.replace(source, target)
    expr = expr.replace("倍", "")
    expr = _ZH_NOISE.sub("", expr)
    return expr


class _SafeEvaluator(ast.NodeVisitor):
    """白名单 AST 求值器：不执行任何非数学节点。"""

    def visit_Expression(self, node: ast.Expression) -> Any:      # noqa: N802
        return self.visit(node.body)

    def visit_Constant(self, node: ast.Constant) -> Any:          # noqa: N802
        if isinstance(node.value, (int, float)):
            return node.value
        raise ToolError(
            f"不支持的常量：{node.value!r}",
            suggestion="只支持数字常量，以及 pi / e / tau。",
        )

    def visit_BinOp(self, node: ast.BinOp) -> Any:                # noqa: N802
        op = _BINARY_OPS.get(type(node.op))
        if op is None:
            raise ToolError(f"不支持的运算符：{type(node.op).__name__}")
        left, right = self.visit(node.left), self.visit(node.right)
        try:
            return op(left, right)
        except ZeroDivisionError as exc:
            raise ToolError("除数为 0", suggestion="请检查表达式中的除数。") from exc
        except OverflowError as exc:
            raise ToolError("数值溢出（结果过大）", suggestion="请缩小指数或数量级。") from exc

    def visit_UnaryOp(self, node: ast.UnaryOp) -> Any:            # noqa: N802
        op = _UNARY_OPS.get(type(node.op))
        if op is None:
            raise ToolError(f"不支持的一元运算符：{type(node.op).__name__}")
        return op(self.visit(node.operand))

    def visit_Name(self, node: ast.Name) -> Any:                  # noqa: N802
        key = node.id.lower()
        if key in _CONSTANTS:
            return _CONSTANTS[key]
        raise ToolError(
            f"不支持的符号：{node.id}",
            suggestion=f"可用常量：{sorted(_CONSTANTS)}；可用函数：{sorted(_FUNCTIONS)}。",
        )

    def visit_Call(self, node: ast.Call) -> Any:                  # noqa: N802
        if not isinstance(node.func, ast.Name):
            raise ToolError("只支持直接调用数学函数，例如 sqrt(2)")
        fname = node.func.id.lower()
        func = _FUNCTIONS.get(fname)
        if func is None:
            raise ToolError(
                f"不支持的函数：{node.func.id}",
                suggestion=f"可用函数：{sorted(_FUNCTIONS)}。",
            )
        args = [self.visit(arg) for arg in node.args]
        if node.keywords:
            raise ToolError("不支持关键字参数", suggestion="请改用位置参数。")
        try:
            return func(*args)
        except (TypeError, ValueError) as exc:
            raise ToolError(f"函数 {fname} 调用失败：{exc}") from exc

    def visit_List(self, node: ast.List) -> Any:                  # noqa: N802
        return [self.visit(item) for item in node.elts]

    def visit_Tuple(self, node: ast.Tuple) -> Any:                # noqa: N802
        return tuple(self.visit(item) for item in node.elts)

    def generic_visit(self, node: ast.AST) -> Any:
        raise ToolError(
            f"表达式中含有不允许的语法：{type(node).__name__}",
            suggestion="只支持数字、+ - * / // % **、括号、pi/e 与常用数学函数。",
        )


def evaluate_expression(expression: str) -> float:
    """安全求值；非法表达式抛 :class:`ToolError`。"""
    text = (expression or "").strip()
    if not text:
        raise ToolError("表达式为空", suggestion="例如 3.14 * 2.56。")
    if len(text) > 200:
        raise ToolError("表达式过长（>200 字符）", suggestion="请拆分计算步骤。")
    try:
        tree = ast.parse(text, mode="eval")
    except SyntaxError as exc:
        raise ToolError(
            f"表达式无法解析：{text}",
            suggestion="请使用标准数学写法，例如 (0.85+0.82)/2。",
        ) from exc
    return _SafeEvaluator().visit(tree)


class CalculatorTool(BaseTool):
    """四则运算与常用数学函数（对应 5.3.3 路由实验中的"计算器"）。"""

    name = "calculator"
    description = (
        "计算数学表达式，支持 + - * / // % **、括号、pi/e 常量与 sqrt/log/exp/round 等函数。"
        "涉及数值计算时使用本工具，不要交给检索或凭印象估算。"
    )
    parameters = {
        "type": "object",
        "properties": {
            "expression": {
                "type": "string",
                "description": "数学表达式，例如 (0.852+0.831)/2 或 sqrt(2)*3。中文写法（3.14 乘以 2.56）也会被自动转换。",
            }
        },
        "required": ["expression"],
    }
    aliases = {"expr": "expression", "query": "expression", "text": "expression", "input": "expression"}
    primary_parameter = "expression"

    def run(self, expression: str, **kwargs: Any) -> ToolResult:
        raw = (expression or "").strip()
        normalized = normalize_expression(raw)
        if not normalized:
            raise ToolError(
                f"无法从「{raw}」中识别出算式",
                suggestion="请给出明确的表达式，例如 3.14 * 2.56。",
            )

        value = evaluate_expression(normalized)
        formatted = self._format(value)
        return ToolResult(
            ok=True,
            content=f"{normalized} = {formatted}",
            metadata={
                "expression": normalized,
                "raw_expression": raw,
                "value": value,
                "formatted": formatted,
            },
        )

    @staticmethod
    def _format(value: Any) -> str:
        if isinstance(value, bool):
            return str(value)
        if isinstance(value, int):
            return str(value)
        if isinstance(value, float):
            if value != value or value in (float("inf"), float("-inf")):
                return str(value)
            if abs(value - round(value)) < 1e-12 and abs(value) < 1e15:
                return str(int(round(value)))
            return f"{value:.10g}"
        return str(value)

    def supported_functions(self) -> List[str]:
        return sorted(_FUNCTIONS)
