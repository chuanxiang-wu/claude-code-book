"""工具系统（第 2 章阶段四的最小实现）。

包含：
- Tool / ToolRegistry：工具定义与注册
- PermissionChecker：权限检查依赖注入
- ToolExecutor：并发分区调度（只读工具并发、写工具串行）+ AbortSignal 取消 + 进度/结果/摘要事件产出
"""
from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Iterable

from .types import (
    AbortedError,
    AbortSignal,
    Message,
    ProgressMessage,
    ToolResultBlock,
    ToolSchema,
    ToolUseBlock,
    ToolUseSummaryMessage,
    UserMessage,
    maybe_await,
)


@dataclass
class PermissionResult:
    allowed: bool
    reason: str = ""


PermissionChecker = Callable[[Any, dict[str, Any]], PermissionResult | Awaitable[PermissionResult]]


def allow_all(tool: Any, tool_input: dict[str, Any]) -> PermissionResult:
    return PermissionResult(allowed=True)


ToolHandler = Callable[[dict[str, Any], "ToolContext"], Any]


@dataclass
class Tool:
    name: str
    description: str
    input_schema: dict[str, Any]
    handler: ToolHandler
    read_only: bool = False

    def schema(self) -> ToolSchema:
        return ToolSchema(name=self.name, description=self.description, input_schema=self.input_schema)


class ToolRegistry:
    def __init__(self, tools: Iterable[Tool] = ()) -> None:
        self._tools: dict[str, Tool] = {}
        for tool in tools:
            self.register(tool)

    def register(self, tool: Tool) -> None:
        if tool.name in self._tools:
            raise ValueError(f"duplicate tool name: {tool.name}")
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def schemas(self) -> list[ToolSchema]:
        return [tool.schema() for tool in self._tools.values()]

    def names(self) -> list[str]:
        return list(self._tools.keys())


@dataclass
class ToolContext:
    signal: AbortSignal
    uuid: Callable[[], str]
    cwd: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


class ToolExecutor:
    """工具执行器：异步生成器，边执行边产出结果事件与摘要。"""

    def __init__(
        self,
        registry: ToolRegistry,
        permission: PermissionChecker | None = None,
    ) -> None:
        self.registry = registry
        self.permission = permission or allow_all

    def _partition(self, tool_calls: list[ToolUseBlock]) -> list[list[ToolUseBlock]]:
        """相邻的只读工具合并为一个并发批次，其余调用单独成批串行执行。"""
        batches: list[list[ToolUseBlock]] = []
        for call in tool_calls:
            tool = self.registry.get(call.name)
            concurrent = tool is not None and tool.read_only
            if concurrent and batches and self._is_concurrent_batch(batches[-1]):
                batches[-1].append(call)
            else:
                batches.append([call])
        return batches

    def _is_concurrent_batch(self, batch: list[ToolUseBlock]) -> bool:
        for call in batch:
            tool = self.registry.get(call.name)
            if tool is None or not tool.read_only:
                return False
        return True

    async def _invoke(self, tool: Tool, call: ToolUseBlock, ctx: ToolContext) -> ToolResultBlock:
        try:
            raw = await maybe_await(tool.handler(dict(call.input), ctx))
            if isinstance(raw, str):
                content = raw
            elif raw is None:
                content = ""
            else:
                content = json.dumps(raw, ensure_ascii=False, default=str)
            return ToolResultBlock(tool_use_id=call.id, content=content, is_error=False)
        except (AbortedError, asyncio.CancelledError):
            raise
        except Exception as exc:  # 工具异常转换为 is_error 的 tool_result，交给模型自行处理
            return ToolResultBlock(
                tool_use_id=call.id,
                content=f"Error: {type(exc).__name__}: {exc}",
                is_error=True,
            )

    async def _execute_call(self, call: ToolUseBlock, ctx: ToolContext) -> ToolResultBlock:
        ctx.signal.raise_if_aborted()
        tool = self.registry.get(call.name)
        if tool is None:
            return ToolResultBlock(tool_use_id=call.id, content=f"Unknown tool: {call.name}", is_error=True)
        if call.input_error:
            return ToolResultBlock(
                tool_use_id=call.id,
                content=f"Invalid tool input JSON: {call.input_error}",
                is_error=True,
            )
        try:
            decision = await maybe_await(self.permission(tool, call.input))
        except AbortedError:
            raise
        except Exception as exc:
            return ToolResultBlock(
                tool_use_id=call.id,
                content=f"Permission check failed: {type(exc).__name__}: {exc}",
                is_error=True,
            )
        if isinstance(decision, bool):
            allowed = decision
            reason = ""
        else:
            allowed = decision.allowed
            reason = decision.reason
        if not allowed:
            return ToolResultBlock(
                tool_use_id=call.id,
                content=f"Permission denied: {reason or tool.name}",
                is_error=True,
            )

        task = asyncio.create_task(self._invoke(tool, call, ctx))
        abort_task = asyncio.create_task(ctx.signal.wait())
        try:
            done, _ = await asyncio.wait({task, abort_task}, return_when=asyncio.FIRST_COMPLETED)
            if abort_task in done:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
                raise AbortedError(ctx.signal.reason)
            return task.result()
        finally:
            if not abort_task.done():
                abort_task.cancel()
            await asyncio.gather(abort_task, return_exceptions=True)
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

    async def _run_batch(self, calls: list[ToolUseBlock], ctx: ToolContext) -> list[ToolResultBlock]:
        if len(calls) == 1 or not self._is_concurrent_batch(calls):
            results: list[ToolResultBlock] = []
            for call in calls:
                results.append(await self._execute_call(call, ctx))
            return results
        tasks = [asyncio.create_task(self._execute_call(call, ctx)) for call in calls]
        try:
            return list(await asyncio.gather(*tasks))
        except BaseException:
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            raise

    async def run(
        self,
        tool_calls: list[ToolUseBlock],
        ctx: ToolContext,
    ) -> "asyncio.AbstractAsyncGenerator[Message, None]":
        """边执行边产出事件：ProgressMessage、单个结果的 UserMessage、ToolUseSummaryMessage。"""
        if not tool_calls:
            return
        all_blocks: list[ToolResultBlock] = []
        for batch in self._partition(tool_calls):
            for call in batch:
                yield ProgressMessage(
                    uuid=ctx.uuid(),
                    tool_use_id=call.id,
                    data={"status": "started", "tool": call.name},
                )
            blocks = await self._run_batch(batch, ctx)
            for block in blocks:
                all_blocks.append(block)
                yield UserMessage(uuid=ctx.uuid(), content=[block])

        ok = sum(1 for b in all_blocks if not b.is_error)
        errors = len(all_blocks) - ok
        names = ", ".join(call.name for call in tool_calls)
        summary = f"{len(all_blocks)} 个工具调用：{ok} 成功，{errors} 失败（{names}）"
        yield ToolUseSummaryMessage(
            uuid=ctx.uuid(),
            summary=summary,
            tool_use_ids=[call.id for call in tool_calls],
            status="completed" if errors == 0 else "completed_with_errors",
        )
