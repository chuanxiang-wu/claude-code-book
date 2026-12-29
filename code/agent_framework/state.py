"""State / Continue / Terminal：第 2 章的对话状态转换模型。

- State：每轮迭代开始时读取的快照；每次 continue 构造全新实例（原子更新语义）。
- Continue：继续循环的信号，携带原因与新的消息/状态增量。
- Terminal：对话终结信号，携带细粒度终止原因、清理信息与累计用量。
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Any

from .types import Message, Usage


class ContinueReason(str, Enum):
    """七种 Continue 路径。"""

    NEXT_TURN = "next_turn"
    MAX_OUTPUT_TOKENS_ESCALATE = "max_output_tokens_escalate"
    MAX_OUTPUT_TOKENS_RECOVERY = "max_output_tokens_recovery"
    REACTIVE_COMPACT_RETRY = "reactive_compact_retry"
    COLLAPSE_DRAIN_RETRY = "collapse_drain_retry"
    STOP_HOOK_BLOCKING = "stop_hook_blocking"
    TOKEN_BUDGET_CONTINUATION = "token_budget_continuation"


class TerminalReason(str, Enum):
    """十种终止原因。"""

    COMPLETED = "completed"
    ABORTED_STREAMING = "aborted_streaming"
    ABORTED_TOOLS = "aborted_tools"
    MAX_TURNS = "max_turns"
    BLOCKING_LIMIT = "blocking_limit"
    PROMPT_TOO_LONG = "prompt_too_long"
    MODEL_ERROR = "model_error"
    STOP_HOOK_PREVENTED = "stop_hook_prevented"
    HOOK_STOPPED = "hook_stopped"
    IMAGE_ERROR = "image_error"


# 便于分类统计
NORMAL_TERMINALS = {TerminalReason.COMPLETED}
USER_TERMINALS = {TerminalReason.ABORTED_STREAMING, TerminalReason.ABORTED_TOOLS}


@dataclass
class State:
    """循环的可变状态容器。每轮迭代读取一次，结束时整体替换。"""

    messages: list[Message]
    turn_count: int = 0
    transition: ContinueReason | None = None
    max_output_tokens: int = 4096
    output_token_escalated: bool = False
    output_token_recovery_count: int = 0
    has_attempted_reactive_compact: bool = False
    has_attempted_collapse_drain: bool = False
    stop_hook_active: bool = False
    token_budget_reminded: bool = False
    total_input_tokens: int = 0
    total_output_tokens: int = 0

    def evolve(self, **changes: Any) -> "State":
        """返回新状态；消息列表始终复制，避免共享可变列表。"""
        if "messages" in changes:
            changes["messages"] = list(changes["messages"])
        else:
            changes["messages"] = list(self.messages)
        return replace(self, **changes)

    def apply_continue(self, cont: "Continue") -> "State":
        """应用一次继续信号，生成新的不可变快照。"""
        changes = dict(cont.updates)
        if cont.messages is not None:
            changes["messages"] = list(cont.messages)
        else:
            changes["messages"] = list(self.messages)
        changes["transition"] = cont.reason
        return replace(self, **changes)


@dataclass
class Continue:
    """继续循环的决策：原因 + 可选的新消息列表 + 状态增量。"""

    reason: ContinueReason
    messages: list[Message] | None = None
    updates: dict[str, Any] = field(default_factory=dict)


@dataclass
class Terminal:
    """对话终结状态。`for async for` 拿不到它，需要驱动迭代器或使用 run_query。"""

    reason: TerminalReason
    message: str = ""
    details: dict[str, Any] = field(default_factory=dict)
    turns: int = 0
    usage: Usage = field(default_factory=Usage)

    @property
    def is_error(self) -> bool:
        return self.reason not in NORMAL_TERMINALS and self.reason not in USER_TERMINALS
