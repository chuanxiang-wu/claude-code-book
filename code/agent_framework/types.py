"""Core data types: content blocks, messages, stream events, abort signal, errors.

这一层只依赖标准库，定义第 2 章中出现的全部"数据形状"：
- 消息体系：User / Assistant / System / Attachment / Progress / Tombstone / ToolUseSummary
- 流式事件：TextDelta / ThinkingDelta / ToolUseStart / ToolUseDelta / MessageDelta
- 请求事件：StreamRequestStart
- 取消信号：AbortSignal（对应 AbortController/AbortSignal）
"""
from __future__ import annotations

import asyncio
import inspect
from dataclasses import dataclass, field
from typing import Any, ClassVar, Union

# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class AgentError(Exception):
    """所有框架异常的基类。"""


class AbortedError(AgentError):
    """用户中断（对应 chapter 中的 aborted_streaming / aborted_tools）。"""

    def __init__(self, reason: str = "operation aborted") -> None:
        super().__init__(reason)
        self.reason = reason


class ModelAPIError(AgentError):
    """模型 API 调用失败。"""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        error_type: str | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.error_type = error_type


class PromptTooLongError(ModelAPIError):
    """上下文超过模型窗口（触发 collapse_drain / reactive_compact 恢复）。"""

    def __init__(self, message: str = "prompt is too long", *, status_code: int | None = None) -> None:
        super().__init__(message, status_code=status_code, error_type="prompt_too_long")


# ---------------------------------------------------------------------------
# Abort signal
# ---------------------------------------------------------------------------


class AbortSignal:
    """协作式取消信号。

    与 JS 的 AbortController/AbortSignal 对应：`.return()` 只能关闭生成器，
    不能打断正在等待的协程或 I/O，因此还需要这个信号配合 `raise_if_aborted()`
    与 `wait()` 实现及时取消。
    """

    def __init__(self, reason: str = "user interrupt") -> None:
        self._event = asyncio.Event()
        self.reason = reason

    def abort(self, reason: str | None = None) -> None:
        if reason is not None:
            self.reason = reason
        self._event.set()

    @property
    def aborted(self) -> bool:
        return self._event.is_set()

    def raise_if_aborted(self) -> None:
        if self._event.is_set():
            raise AbortedError(self.reason)

    async def wait(self) -> None:
        await self._event.wait()


async def maybe_await(value: Any) -> Any:
    """允许依赖函数是同步或异步的，便于测试注入 fake。"""
    if inspect.isawaitable(value):
        return await value
    return value


# ---------------------------------------------------------------------------
# Usage / Tool schema
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_input_tokens: int = 0
    cache_creation_input_tokens: int = 0

    def __add__(self, other: "Usage") -> "Usage":
        return Usage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            cache_read_input_tokens=self.cache_read_input_tokens + other.cache_read_input_tokens,
            cache_creation_input_tokens=self.cache_creation_input_tokens + other.cache_creation_input_tokens,
        )


@dataclass(slots=True)
class ToolSchema:
    name: str
    description: str
    input_schema: dict[str, Any]


# ---------------------------------------------------------------------------
# Content blocks
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class TextBlock:
    text: str
    type: ClassVar[str] = "text"


@dataclass(slots=True)
class ThinkingBlock:
    thinking: str
    signature: str | None = None
    type: ClassVar[str] = "thinking"


@dataclass(slots=True)
class ToolUseBlock:
    id: str
    name: str
    input: dict[str, Any] = field(default_factory=dict)
    input_error: str | None = None
    type: ClassVar[str] = "tool_use"


@dataclass(slots=True)
class ToolResultBlock:
    tool_use_id: str
    content: str
    is_error: bool = False
    type: ClassVar[str] = "tool_result"


@dataclass(slots=True)
class ImageBlock:
    media_type: str
    data_base64: str
    type: ClassVar[str] = "image"


ContentBlock = Union[TextBlock, ThinkingBlock, ToolUseBlock, ToolResultBlock, ImageBlock]


# ---------------------------------------------------------------------------
# Stream events（对应 chapter 的 StreamEvent）
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class TextDelta:
    text: str
    type: ClassVar[str] = "text_delta"


@dataclass(slots=True)
class ThinkingDelta:
    thinking: str
    type: ClassVar[str] = "thinking_delta"


@dataclass(slots=True)
class ToolUseStart:
    id: str
    name: str
    type: ClassVar[str] = "tool_use_start"


@dataclass(slots=True)
class ToolUseDelta:
    id: str
    partial_json: str
    type: ClassVar[str] = "tool_use_delta"


@dataclass(slots=True)
class MessageDelta:
    stop_reason: str | None = None
    usage: Usage | None = None
    type: ClassVar[str] = "message_delta"


StreamEvent = Union[TextDelta, ThinkingDelta, ToolUseStart, ToolUseDelta, MessageDelta]


# ---------------------------------------------------------------------------
# Messages
# ---------------------------------------------------------------------------


@dataclass
class UserMessage:
    uuid: str
    content: list[ContentBlock]
    role: ClassVar[str] = "user"
    type: ClassVar[str] = "user"

    @classmethod
    def text(cls, text: str, uuid: str) -> "UserMessage":
        return cls(uuid=uuid, content=[TextBlock(text)])


@dataclass
class AssistantMessage:
    uuid: str
    content: list[ContentBlock]
    stop_reason: str | None = None
    usage: Usage | None = None
    role: ClassVar[str] = "assistant"
    type: ClassVar[str] = "assistant"


@dataclass
class SystemMessage:
    """系统级通知，仅用于 UI，不参与 API 通信。"""

    uuid: str
    content: str
    subtype: str = "info"
    role: ClassVar[str] = "system"
    type: ClassVar[str] = "system"


@dataclass
class AttachmentMessage:
    """附件消息（文件变更通知、内存文件等），会被注入下一轮上下文。"""

    uuid: str
    name: str
    content: str
    attachment_type: str = "file"
    role: ClassVar[str] = "attachment"
    type: ClassVar[str] = "attachment"


@dataclass
class ProgressMessage:
    """工具执行进度，仅用于 UI。"""

    uuid: str
    tool_use_id: str
    data: Any = None
    progress_type: str = "status"
    role: ClassVar[str] = "progress"
    type: ClassVar[str] = "progress"


@dataclass
class TombstoneMessage:
    """标记某个已产出消息失效（流式回退 / max_output_tokens 升级重试）。"""

    target_uuid: str
    reason: str = "streaming_fallback"
    role: ClassVar[str] = "tombstone"
    type: ClassVar[str] = "tombstone"


@dataclass
class ToolUseSummaryMessage:
    """一批工具执行完成后的折叠摘要。"""

    uuid: str
    summary: str
    tool_use_ids: list[str] = field(default_factory=list)
    status: str = "completed"
    role: ClassVar[str] = "tool_use_summary"
    type: ClassVar[str] = "tool_use_summary"


Message = Union[
    UserMessage,
    AssistantMessage,
    SystemMessage,
    AttachmentMessage,
    ProgressMessage,
    TombstoneMessage,
    ToolUseSummaryMessage,
]

APIMessage = Union[UserMessage, AssistantMessage]


# ---------------------------------------------------------------------------
# Request start event
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class StreamRequestStart:
    """每次 API 请求开始前发出，UI 可据此展示"正在思考..."。"""

    model: str
    message_count: int
    turn: int = 0
    type: ClassVar[str] = "stream_request_start"


QueryEvent = Union[
    StreamRequestStart,
    TextDelta,
    ThinkingDelta,
    ToolUseStart,
    ToolUseDelta,
    MessageDelta,
    UserMessage,
    AssistantMessage,
    SystemMessage,
    AttachmentMessage,
    ProgressMessage,
    TombstoneMessage,
    ToolUseSummaryMessage,
]


# ---------------------------------------------------------------------------
# Model request
# ---------------------------------------------------------------------------


@dataclass
class ModelRequest:
    model: str
    system_prompt: str
    messages: list[Message]
    tools: list[ToolSchema] = field(default_factory=list)
    max_tokens: int = 4096
    signal: AbortSignal = field(default_factory=AbortSignal)


def to_api_messages(messages: list[Message]) -> list[APIMessage]:
    """过滤掉仅 UI 可见的消息；AttachmentMessage 以 user 角色注入模型上下文。"""
    out: list[APIMessage] = []
    for message in messages:
        if isinstance(message, (UserMessage, AssistantMessage)):
            out.append(message)
        elif isinstance(message, AttachmentMessage):
            out.append(
                UserMessage(
                    uuid=message.uuid,
                    content=[TextBlock(f"[附件: {message.name}]\n{message.content}")],
                )
            )
    return out
