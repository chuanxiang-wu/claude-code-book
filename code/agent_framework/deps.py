"""QueryDeps：Agent 循环的依赖注入容器（第 2 章"依赖注入与可测试性"）。"""
from __future__ import annotations

import uuid as uuid_module
from dataclasses import dataclass
from typing import Any, AsyncIterator, Awaitable, Callable

from .compression import (
    AutocompactResult,
    CollapseResult,
    MicrocompactResult,
    SnipResult,
    collapse_consecutive_messages,
    microcompact as default_microcompact,
    snip_compress,
)
from .hooks import PostToolHook, StopHook
from .types import Message, ModelRequest, StreamEvent, ToolUseBlock, UserMessage

CallModel = Callable[[ModelRequest], AsyncIterator[StreamEvent] | Awaitable[AsyncIterator[StreamEvent]]]
Microcompact = Callable[[list[Message]], MicrocompactResult | Awaitable[MicrocompactResult]]
Snip = Callable[[list[Message]], SnipResult | Awaitable[SnipResult]]
CollapseContext = Callable[[list[Message]], CollapseResult | Awaitable[CollapseResult]]
Autocompact = Callable[..., AutocompactResult | Awaitable[AutocompactResult]]
RunTools = Callable[
    [list[ToolUseBlock], "Any"],
    AsyncIterator[Message],
]


def default_uuid() -> str:
    return str(uuid_module.uuid4())


@dataclass
class QueryDeps:
    """循环所需的全部依赖。测试时可以注入假实现，无需真实模型。

    四个核心依赖：call_model / microcompact / autocompact / uuid；
    其余（snip、collapse_context、run_tools、stop_hook、post_tool_hook）为可选增强。
    """

    call_model: CallModel
    microcompact: Microcompact = default_microcompact
    autocompact: Autocompact | None = None
    uuid: Callable[[], str] = default_uuid
    snip: Snip | None = None
    collapse_context: CollapseContext = collapse_consecutive_messages
    run_tools: RunTools | None = None
    stop_hook: StopHook | None = None
    post_tool_hook: PostToolHook | None = None

    def __post_init__(self) -> None:
        if self.autocompact is None:
            # 没有显式提供摘要器时，autocompact 退化为不压缩（由调用方决定是否配置）。
            from .compression import AutocompactResult, estimate_tokens

            async def noop_autocompact(
                messages: list[Message],
                *,
                force: bool = False,
                target_tokens: int | None = None,
            ) -> AutocompactResult:
                tokens = estimate_tokens(messages)
                return AutocompactResult(
                    messages=list(messages),
                    compacted=False,
                    tokens_before=tokens,
                    tokens_after=tokens,
                )

            self.autocompact = noop_autocompact
