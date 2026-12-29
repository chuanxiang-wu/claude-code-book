"""示例内置工具：read_file / list_dir / write_file / echo / calc。

这些工具用于离线 demo 与测试，展示 Tool 的定义方式；生产代码可替换为自己的工具集。
"""
from __future__ import annotations

import ast
import operator
from pathlib import Path
from typing import Any

from .tools import Tool, ToolContext

CWD_DEFAULT = "."


def _resolve(ctx: ToolContext, path: str) -> Path:
    base = Path(ctx.cwd or CWD_DEFAULT)
    return (base / path).resolve()


def read_file_handler(tool_input: dict[str, Any], ctx: ToolContext) -> str:
    path = _resolve(ctx, str(tool_input["path"]))
    return path.read_text(encoding="utf-8")


def write_file_handler(tool_input: dict[str, Any], ctx: ToolContext) -> str:
    path = _resolve(ctx, str(tool_input["path"]))
    path.parent.mkdir(parents=True, exist_ok=True)
    content = str(tool_input.get("content", ""))
    path.write_text(content, encoding="utf-8")
    return f"wrote {len(content)} chars to {path.name}"


def list_dir_handler(tool_input: dict[str, Any], ctx: ToolContext) -> str:
    directory = _resolve(ctx, str(tool_input.get("path", ".")))
    if not directory.is_dir():
        raise NotADirectoryError(str(directory))
    entries = sorted(
        f"{'[dir] ' if p.is_dir() else ''}{p.name}" for p in directory.iterdir()
    )
    return "\n".join(entries)


def echo_handler(tool_input: dict[str, Any], ctx: ToolContext) -> str:
    return str(tool_input.get("text", ""))


_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def _eval(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        return _BIN_OPS[type(node.op)](_eval(node.left), _eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_eval(node.operand))
    raise ValueError("unsupported expression")


def calc_handler(tool_input: dict[str, Any], ctx: ToolContext) -> str:
    expression = str(tool_input.get("expression", ""))
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"invalid expression: {expression}") from exc
    value = _eval(tree)
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def default_tools() -> list[Tool]:
    return [
        Tool(
            name="read_file",
            description="读取工作目录内的文本文件",
            input_schema={
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
            handler=read_file_handler,
            read_only=True,
        ),
        Tool(
            name="list_dir",
            description="列出工作目录内某个目录的内容",
            input_schema={
                "type": "object",
                "properties": {"path": {"type": "string"}},
            },
            handler=list_dir_handler,
            read_only=True,
        ),
        Tool(
            name="write_file",
            description="向工作目录内写入文本文件",
            input_schema={
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["path", "content"],
            },
            handler=write_file_handler,
            read_only=False,
        ),
        Tool(
            name="echo",
            description="原样返回输入文本",
            input_schema={
                "type": "object",
                "properties": {"text": {"type": "string"}},
                "required": ["text"],
            },
            handler=echo_handler,
            read_only=True,
        ),
        Tool(
            name="calc",
            description="计算四则运算表达式",
            input_schema={
                "type": "object",
                "properties": {"expression": {"type": "string"}},
                "required": ["expression"],
            },
            handler=calc_handler,
            read_only=True,
        ),
    ]
