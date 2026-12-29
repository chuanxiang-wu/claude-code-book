"""Stop hook 与工具后置 hook（第 2 章终止路径与 stop_hook_blocking 恢复）。"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Literal

from .types import AbortSignal, Message, ToolResultBlock, ToolUseBlock

Decision = Literal["allow", "block", "prevent"]


@dataclass
class HookResult:
    decision: Decision = "allow"
    reason: str = ""


@dataclass
class HookContext:
    signal: AbortSignal
    turn_count: int = 0
    cwd: str | None = None
    metadata: dict[str, Any] | None = None


StopHook = Callable[[list[Message], HookContext], HookResult | Awaitable[HookResult]]
PostToolHook = Callable[
    [ToolUseBlock, ToolResultBlock | None, HookContext],
    HookResult | Awaitable[HookResult],
]
