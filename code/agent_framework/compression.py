"""上下文预处理管线（第 2 章阶段二）。

七步管线，从轻量到重量：
1. 工具结果预算：超大工具结果截断/落盘
2. Snip：消息序列级历史裁剪（保留成组的 tool_use + tool_result）
3. Microcompact：清除较旧工具结果正文（缓存友好的轻量压缩）
4. Context Collapse：合并连续同类纯文本消息，无损压缩
5. 系统提示组装：稳定排序的动态上下文，保护缓存命中率
6. Autocompact：超过阈值时摘要历史（最后一道防线）
7. Token 阻断检查：超过硬限制则直接拒绝调用

同时实现默认的 microcompact / snip / collapse / autocompact 函数，供 QueryDeps 使用。
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Awaitable, Callable

from .types import (
    AssistantMessage,
    AttachmentMessage,
    ImageBlock,
    Message,
    ProgressMessage,
    SystemMessage,
    TextBlock,
    ThinkingBlock,
    TombstoneMessage,
    ToolResultBlock,
    ToolUseBlock,
    ToolUseSummaryMessage,
    UserMessage,
    maybe_await,
    to_api_messages,
)

# ---------------------------------------------------------------------------
# Token 估算
# ---------------------------------------------------------------------------


def estimate_text_tokens(text: str) -> int:
    """保守估算：ASCII 约 4 字符/token，CJK 约 1 字符/token。"""
    if not text:
        return 0
    weight = 0.0
    for ch in text:
        weight += 1.0 if ord(ch) >= 0x2E80 else 0.25
    return max(1, math.ceil(weight))


def message_text(message: Message) -> str:
    """提取消息中会进入模型上下文的文本。"""
    if isinstance(message, (UserMessage, AssistantMessage)):
        parts: list[str] = []
        for block in message.content:
            if isinstance(block, TextBlock):
                parts.append(block.text)
            elif isinstance(block, ThinkingBlock):
                parts.append(block.thinking)
            elif isinstance(block, ToolUseBlock):
                parts.append(block.name)
                parts.append(json.dumps(block.input, ensure_ascii=False, default=str))
            elif isinstance(block, ToolResultBlock):
                parts.append(block.content)
            elif isinstance(block, ImageBlock):
                parts.append("[image]")
        return "\n".join(parts)
    if isinstance(message, (SystemMessage, AttachmentMessage)):
        return message.content
    return ""


def _api_visible(messages: list[Message]) -> list[Message]:
    return [
        m
        for m in messages
        if not isinstance(m, (SystemMessage, ProgressMessage, TombstoneMessage, ToolUseSummaryMessage))
    ]


def estimate_tokens(messages: list[Message], system_prompt: str = "") -> int:
    total = estimate_text_tokens(system_prompt)
    for message in _api_visible(messages):
        total += estimate_text_tokens(message_text(message)) + 4
    return total


# ---------------------------------------------------------------------------
# 结果类型
# ---------------------------------------------------------------------------


@dataclass
class ToolResultBudgetResult:
    messages: list[Message]
    truncated_count: int = 0
    freed_tokens: int = 0
    persisted_paths: list[str] = field(default_factory=list)


@dataclass
class SnipResult:
    messages: list[Message]
    removed_count: int = 0
    freed_tokens: int = 0


@dataclass
class MicrocompactResult:
    messages: list[Message]
    cleared_count: int = 0
    freed_tokens: int = 0


@dataclass
class CollapseResult:
    messages: list[Message]
    collapsed_groups: int = 0
    freed_tokens: int = 0


@dataclass
class AutocompactResult:
    messages: list[Message]
    compacted: bool = False
    tokens_before: int = 0
    tokens_after: int = 0
    summary: str = ""


# ---------------------------------------------------------------------------
# 1. 工具结果预算
# ---------------------------------------------------------------------------


def _tool_result_preview(content: str, max_chars: int, persist_dir: str | None) -> tuple[str, str | None]:
    path_str: str | None = None
    if persist_dir:
        directory = Path(persist_dir) / "tool-results"
        directory.mkdir(parents=True, exist_ok=True)
        digest = hashlib.sha1(content.encode("utf-8", errors="replace")).hexdigest()[:16]
        path = directory / f"{digest}.txt"
        if not path.exists():
            path.write_text(content, encoding="utf-8")
        path_str = str(path)
        marker = f"\n...[输出过长已截断，完整内容保存于 {path_str}]...\n"
    else:
        marker = "\n...[输出过长已截断]...\n"
    keep = max(0, max_chars - len(marker))
    head = keep * 2 // 3
    tail = keep - head
    preview = content[:head] + marker + (content[-tail:] if tail > 0 else "")
    return preview, path_str


def apply_tool_result_budget(
    messages: list[Message],
    max_chars: int = 8000,
    persist_dir: str | None = None,
) -> ToolResultBudgetResult:
    """把超长的 tool_result 截断为 head+tail，可选把完整内容落盘。"""
    if max_chars <= 0:
        return ToolResultBudgetResult(messages=list(messages))
    out: list[Message] = []
    truncated = 0
    freed = 0
    paths: list[str] = []
    for message in messages:
        if isinstance(message, UserMessage) and any(
            isinstance(b, ToolResultBlock) and len(b.content) > max_chars for b in message.content
        ):
            new_blocks: list[ContentBlock] = []
            for block in message.content:
                if isinstance(block, ToolResultBlock) and len(block.content) > max_chars:
                    preview, path = _tool_result_preview(block.content, max_chars, persist_dir)
                    truncated += 1
                    freed += max(
                        0,
                        estimate_text_tokens(block.content) - estimate_text_tokens(preview),
                    )
                    if path:
                        paths.append(path)
                    new_blocks.append(replace(block, content=preview))
                else:
                    new_blocks.append(block)
            out.append(replace(message, content=new_blocks))
        else:
            out.append(message)
    return ToolResultBudgetResult(
        messages=out,
        truncated_count=truncated,
        freed_tokens=freed,
        persisted_paths=paths,
    )


# ---------------------------------------------------------------------------
# 2. Snip
# ---------------------------------------------------------------------------


def _has_tool_result(message: Message) -> bool:
    return isinstance(message, UserMessage) and any(
        isinstance(b, ToolResultBlock) for b in message.content
    )


def _snip_units(messages: list[Message]) -> list[list[Message]]:
    """按"回合单元"分组，保证 assistant(tool_use) 与其后的 tool_result 同生共死。"""
    units: list[list[Message]] = []
    i = 0
    while i < len(messages):
        message = messages[i]
        if isinstance(message, AssistantMessage) and any(
            isinstance(b, ToolUseBlock) for b in message.content
        ):
            unit = [message]
            j = i + 1
            while j < len(messages) and _has_tool_result(messages[j]):
                unit.append(messages[j])
                j += 1
            units.append(unit)
            i = j
        else:
            units.append([message])
            i += 1
    return units


def snip_compress(messages: list[Message], max_messages: int = 40, keep_recent: int = 8) -> SnipResult:
    """从最旧的完整单元开始删除，直到消息数不超过 max_messages，且至少保留 keep_recent 条。"""
    if len(messages) <= max_messages:
        return SnipResult(messages=list(messages))
    units = _snip_units(messages)
    total = len(messages)
    removed: list[Message] = []
    idx = 0
    while idx < len(units) and total > max_messages:
        unit = units[idx]
        if total - len(unit) < keep_recent:
            break
        removed.extend(unit)
        total -= len(unit)
        idx += 1
    remaining = [m for unit in units[idx:] for m in unit]
    freed = sum(estimate_text_tokens(message_text(m)) + 4 for m in removed)
    return SnipResult(messages=remaining, removed_count=len(removed), freed_tokens=freed)


# ---------------------------------------------------------------------------
# 3. Microcompact
# ---------------------------------------------------------------------------

TOOL_RESULT_CLEARED = "[tool result cleared to save context]"


def microcompact(messages: list[Message], keep_recent_results: int = 3) -> MicrocompactResult:
    """保留最近 N 个 tool_result 的正文，其余替换为占位符（不改结构，缓存友好）。"""
    positions: list[tuple[int, int]] = []
    for mi, message in enumerate(messages):
        if isinstance(message, UserMessage):
            for bi, block in enumerate(message.content):
                if isinstance(block, ToolResultBlock):
                    positions.append((mi, bi))
    if keep_recent_results > 0:
        to_clear = positions[:-keep_recent_results]
    else:
        to_clear = positions
    if not to_clear:
        return MicrocompactResult(messages=list(messages))
    clear_set = set(to_clear)
    freed = 0
    cleared = 0
    out: list[Message] = []
    for mi, message in enumerate(messages):
        if isinstance(message, UserMessage) and any((mi, bi) in clear_set for bi in range(len(message.content))):
            new_blocks: list[ContentBlock] = []
            for bi, block in enumerate(message.content):
                if (mi, bi) in clear_set and isinstance(block, ToolResultBlock):
                    if block.content != TOOL_RESULT_CLEARED:
                        freed += max(
                            0,
                            estimate_text_tokens(block.content) - estimate_text_tokens(TOOL_RESULT_CLEARED),
                        )
                        cleared += 1
                        new_blocks.append(replace(block, content=TOOL_RESULT_CLEARED))
                    else:
                        new_blocks.append(block)
                else:
                    new_blocks.append(block)
            out.append(replace(message, content=new_blocks))
        else:
            out.append(message)
    return MicrocompactResult(messages=out, cleared_count=cleared, freed_tokens=freed)


# ---------------------------------------------------------------------------
# 4. Context Collapse
# ---------------------------------------------------------------------------


def _only_text_blocks(message: Message) -> bool:
    if not isinstance(message, (UserMessage, AssistantMessage)):
        return False
    return bool(message.content) and all(isinstance(b, TextBlock) for b in message.content)


def _can_merge(a: Message, b: Message) -> bool:
    if isinstance(a, SystemMessage) and isinstance(b, SystemMessage):
        return True
    if isinstance(a, UserMessage) and isinstance(b, UserMessage):
        return _only_text_blocks(a) and _only_text_blocks(b)
    if isinstance(a, AssistantMessage) and isinstance(b, AssistantMessage):
        return _only_text_blocks(a) and _only_text_blocks(b)
    return False


def _merge_pair(a: Message, b: Message) -> Message:
    if isinstance(a, SystemMessage) and isinstance(b, SystemMessage):
        return replace(a, content=f"{a.content}\n{b.content}")
    if isinstance(a, UserMessage) and isinstance(b, UserMessage):
        text_a = "\n".join(block.text for block in a.content if isinstance(block, TextBlock))
        text_b = "\n".join(block.text for block in b.content if isinstance(block, TextBlock))
        return replace(a, content=[TextBlock(f"{text_a}\n{text_b}")])
    if isinstance(a, AssistantMessage) and isinstance(b, AssistantMessage):
        text_a = "\n".join(block.text for block in a.content if isinstance(block, TextBlock))
        text_b = "\n".join(block.text for block in b.content if isinstance(block, TextBlock))
        return replace(a, content=[TextBlock(f"{text_a}\n{text_b}")])
    return a


def collapse_consecutive_messages(messages: list[Message]) -> CollapseResult:
    """把连续的同类纯文本消息折叠为一条，不丢信息。"""
    out: list[Message] = []
    collapsed = 0
    freed = 0
    group: list[Message] = []

    def flush() -> None:
        nonlocal collapsed, freed
        if not group:
            return
        merged = group[0]
        for item in group[1:]:
            merged = _merge_pair(merged, item)
        if len(group) > 1:
            collapsed += len(group) - 1
            freed += max(
                0,
                sum(estimate_text_tokens(message_text(m)) + 4 for m in group)
                - (estimate_text_tokens(message_text(merged)) + 4),
            )
        out.append(merged)
        group.clear()

    for message in messages:
        if group and _can_merge(group[-1], message):
            group.append(message)
        else:
            flush()
            group.append(message)
    flush()
    return CollapseResult(messages=out, collapsed_groups=collapsed, freed_tokens=max(freed, 0))


# ---------------------------------------------------------------------------
# 6. Autocompact
# ---------------------------------------------------------------------------

Summarizer = Callable[[list[Message]], Awaitable[str]]


def fallback_summary(messages: list[Message], max_chars: int = 2000) -> str:
    """摘要器不可用时的确定性降级摘要。"""
    lines: list[str] = []
    for message in messages:
        text = " ".join(message_text(message).split())
        if not text:
            continue
        role = "用户" if isinstance(message, UserMessage) else "助手"
        lines.append(f"- {role}: {text[:200]}")
    joined = "\n".join(lines)
    return joined[:max_chars] or "（无可用内容）"


def make_autocompact(
    summarizer: Summarizer,
    uuid_factory: Callable[[], str],
    keep_recent: int = 4,
) -> Callable[..., Awaitable[AutocompactResult]]:
    """构造 autocompact 依赖：摘要旧历史 + 保留最近若干条消息。"""

    async def autocompact(
        messages: list[Message],
        *,
        force: bool = False,
        target_tokens: int | None = None,
    ) -> AutocompactResult:
        before = estimate_tokens(messages)
        if not force and target_tokens is not None and before <= target_tokens:
            return AutocompactResult(messages=list(messages), compacted=False, tokens_before=before, tokens_after=before)
        api = list(to_api_messages(messages))
        if len(api) <= keep_recent:
            return AutocompactResult(messages=list(messages), compacted=False, tokens_before=before, tokens_after=before)
        head = api[:-keep_recent]
        tail = list(api[-keep_recent:])
        # 避免保留的尾部以孤立的 tool_result 开头
        while tail and _has_tool_result(tail[0]):
            tail.pop(0)
        if not head:
            return AutocompactResult(messages=list(messages), compacted=False, tokens_before=before, tokens_after=before)
        summary = await maybe_await(summarizer(head))
        summary_message = UserMessage(
            uuid=uuid_factory(),
            content=[TextBlock("[对话摘要]\n" + summary)],
        )
        new_messages: list[Message] = [summary_message, *tail]
        after = estimate_tokens(new_messages)
        return AutocompactResult(
            messages=new_messages,
            compacted=True,
            tokens_before=before,
            tokens_after=after,
            summary=summary,
        )

    return autocompact


# ---------------------------------------------------------------------------
# 5. 系统提示组装 & 7 步管线
# ---------------------------------------------------------------------------


def build_system_prompt(base: str, dynamic_context: dict[str, str] | None = None) -> str:
    """稳定排序的动态上下文拼接，保证相同输入生成完全相同的字节（保护缓存）。"""
    parts: list[str] = []
    if base and base.strip():
        parts.append(base.strip())
    for key in sorted(dynamic_context or {}):
        value = (dynamic_context or {})[key]
        if value:
            parts.append(f"# {key}\n{value}")
    return "\n\n".join(parts)


@dataclass
class PipelineConfig:
    tool_result_max_chars: int = 8000
    tool_result_dir: str | None = None
    snip_max_messages: int = 40
    snip_keep_recent: int = 8
    microcompact_keep_recent_results: int = 3
    enable_context_collapse: bool = True
    autocompact_threshold_tokens: int = 100_000
    blocking_limit_tokens: int = 160_000


@dataclass
class PreprocessResult:
    system_prompt: str
    messages: list[Message]
    estimated_tokens: int
    blocked: bool
    autocompacted: bool = False
    tokens_before_autocompact: int = 0
    tokens_after_autocompact: int = 0
    tokens_freed: int = 0
    steps: list[str] = field(default_factory=list)


async def preprocess(
    messages: list[Message],
    *,
    system_prompt: str,
    dynamic_context: dict[str, str],
    config: PipelineConfig,
    deps: Any,
    force_context_collapse: bool = False,
) -> PreprocessResult:
    """执行七步预处理管线。`deps` 需提供 snip / microcompact / collapse_context / autocompact。"""
    current = list(messages)
    steps: list[str] = []
    tokens_freed = 0

    # ① 工具结果预算
    budget = apply_tool_result_budget(current, config.tool_result_max_chars, config.tool_result_dir)
    current = budget.messages
    tokens_freed += budget.freed_tokens
    if budget.truncated_count:
        steps.append(f"tool_result_budget:truncated={budget.truncated_count}")

    # ② Snip
    snip_fn = deps.snip or (
        lambda msgs: snip_compress(msgs, config.snip_max_messages, config.snip_keep_recent)
    )
    snip_result = await maybe_await(snip_fn(current))
    current = snip_result.messages
    tokens_freed += getattr(snip_result, "freed_tokens", 0)
    if getattr(snip_result, "removed_count", 0):
        steps.append(f"snip:removed={snip_result.removed_count}")

    # ③ Microcompact
    micro_result = await maybe_await(deps.microcompact(current))
    current = micro_result.messages
    tokens_freed += getattr(micro_result, "freed_tokens", 0)
    if getattr(micro_result, "cleared_count", 0):
        steps.append(f"microcompact:cleared={micro_result.cleared_count}")

    # ④ Context Collapse
    if config.enable_context_collapse or force_context_collapse:
        collapse_fn = deps.collapse_context or collapse_consecutive_messages
        collapse_result = await maybe_await(collapse_fn(current))
        current = collapse_result.messages
        tokens_freed += getattr(collapse_result, "freed_tokens", 0)
        if getattr(collapse_result, "collapsed_groups", 0):
            steps.append(f"context_collapse:merged={collapse_result.collapsed_groups}")

    # ⑤ 系统提示组装
    prompt = build_system_prompt(system_prompt, dynamic_context)

    # ⑥ Autocompact
    tokens = estimate_tokens(current, prompt)
    tokens_before = tokens
    autocompacted = False
    tokens_after = tokens
    if tokens > config.autocompact_threshold_tokens:
        result = await maybe_await(
            deps.autocompact(current, force=True, target_tokens=config.autocompact_threshold_tokens)
        )
        if getattr(result, "compacted", False):
            current = result.messages
            autocompacted = True
            tokens_after = estimate_tokens(current, prompt)
            tokens = tokens_after
            steps.append(f"autocompact:{result.tokens_before}->{result.tokens_after}")

    # ⑦ Token 阻断检查
    blocked = tokens > config.blocking_limit_tokens
    if blocked:
        steps.append(f"blocking_limit:{tokens}>{config.blocking_limit_tokens}")

    return PreprocessResult(
        system_prompt=prompt,
        messages=current,
        estimated_tokens=tokens,
        blocked=blocked,
        autocompacted=autocompacted,
        tokens_before_autocompact=tokens_before,
        tokens_after_autocompact=tokens_after,
        tokens_freed=tokens_freed,
        steps=steps,
    )
