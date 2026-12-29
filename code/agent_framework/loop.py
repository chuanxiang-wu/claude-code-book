"""Agent 循环（第 2 章核心：对话循环是 Agent 的心跳）。

这是一个 **异步生成器**：每轮"调模型 → 执行工具 → 继续"的迭代，都会产出事件；
每轮迭代会 **结束 generator**。调用方通过 `run_until_terminal` 驱动它，才能拿到 `Terminal`。

事件层次：
    StreamRequestStart
    StreamEvent         文本/思考/工具增量
    Message             User / Assistant / System / Attachment / Progress
    TombstoneMessage
    ToolUseSummaryMessage
    Terminal            终止原因与统计

依赖注入见 `QueryDeps`，不需要真实模型即可测试；需要外部控制中断时传入 `AbortSignal`。
"""
from __future__ import annotations

import asyncio
import inspect
import json
from dataclasses import replace
from typing import Any, AsyncIterator, Awaitable, Callable, Iterable

from .compression import PipelineConfig, preprocess
from .deps import QueryDeps
from .hooks import HookContext, HookResult
from .state import ContinueReason, State, Terminal, TerminalReason
from .tools import ToolContext, ToolExecutor
from .types import (
    AbortedError,
    AbortSignal,
    AssistantMessage,
    AttachmentMessage,
    ContentBlock,
    Message,
    MessageDelta,
    ModelAPIError,
    ModelRequest,
    ProgressMessage,
    PromptTooLongError,
    QueryEvent,
    StreamEvent,
    StreamRequestStart,
    SystemMessage,
    TextBlock,
    TextDelta,
    ThinkingBlock,
    ThinkingDelta,
    ToolResultBlock,
    ToolSchema,
    ToolUseBlock,
    ToolUseDelta,
    ToolUseStart,
    ToolUseSummaryMessage,
    UserMessage,
    Usage,
    to_api_messages,
)

# 升级后允许的最大输出 token 上限
MAX_OUTPUT_TOKENS_CAP = 16384
# max_tokens 恢复重试次数上限
MAX_OUTPUT_TOKEN_RECOVERIES = 3


def _terminal(state: State, reason: TerminalReason, message: str = "", **details: Any) -> Terminal:
    return Terminal(
        reason=reason,
        message=message,
        details=details,
        turns=state.turn_count,
        usage=Usage(
            input_tokens=state.total_input_tokens,
            output_tokens=state.total_output_tokens,
        ),
    )


def _is_prompt_too_long(exc: ModelAPIError) -> bool:
    if isinstance(exc, PromptTooLongError):
        return True
    if getattr(exc, "status_code", None) == 413:
        return True
    if getattr(exc, "error_type", None) in ("prompt_too_long", "context_length_exceeded"):
        return True
    text = str(exc).lower()
    return "prompt is too long" in text or "prompt too long" in text or "context length" in text


async def _iter_with_abort(
    iterator: AsyncIterator[StreamEvent],
    signal: AbortSignal,
) -> AsyncIterator[StreamEvent]:
    """逐事件读取流，同时监听 AbortSignal，做到真正"可取消"。"""
    while True:
        signal.raise_if_aborted()
        next_task = asyncio.ensure_future(iterator.__anext__())
        abort_task = asyncio.ensure_future(signal.wait())
        try:
            done, _ = await asyncio.wait(
                {next_task, abort_task}, return_when=asyncio.FIRST_COMPLETED
            )
        finally:
            pass
        if abort_task in done or signal.aborted:
            next_task.cancel()
            abort_task.cancel()
            await asyncio.gather(next_task, abort_task, return_exceptions=True)
            raise AbortedError(signal.reason)
        abort_task.cancel()
        await asyncio.gather(abort_task, return_exceptions=True)
        try:
            event = next_task.result()
        except StopAsyncIteration:
            return
        yield event


def _build_assistant_message(
    uuid: str,
    order: list[str],
    names: dict[str, str],
    partial: dict[str, str],
    text: str,
    thinking: str,
    stop_reason: str | None,
) -> tuple[AssistantMessage, list[ToolUseBlock]]:
    content: list[ContentBlock] = []
    if thinking:
        content.append(ThinkingBlock(thinking=thinking))
    if text:
        content.append(TextBlock(text=text))
    tool_blocks: list[ToolUseBlock] = []
    for tool_id in order:
        raw = partial.get(tool_id, "")
        error: str | None = None
        try:
            parsed = json.loads(raw) if raw.strip() else {}
            if not isinstance(parsed, dict):
                error = "input is not a JSON object"
                parsed = {}
        except json.JSONDecodeError as exc:
            error = f"invalid JSON: {exc}"
            parsed = {}
        block = ToolUseBlock(
            id=tool_id,
            name=names.get(tool_id, ""),
            input=parsed,
            input_error=error,
        )
        tool_blocks.append(block)
        content.append(block)
    final_stop = stop_reason or ("tool_use" if tool_blocks else "end_turn")
    return (
        AssistantMessage(
            uuid=uuid,
            content=content,
            stop_reason=final_stop,
            usage=None,
        ),
        tool_blocks,
    )


async def query_loop(
    initial_messages: list[Message],
    deps: QueryDeps,
    *,
    system_prompt: str = "",
    dynamic_context: dict[str, str] | None = None,
    tool_executor: ToolExecutor | None = None,
    tool_schemas: Iterable[ToolSchema] | None = None,
    max_turns: int = 20,
    signal: AbortSignal | None = None,
    config: PipelineConfig | None = None,
    model: str = "",
    cwd: str | None = None,
    inject_attachments: Callable[[State], Awaitable[list[AttachmentMessage]] | list[AttachmentMessage]] | None = None,
) -> AsyncIterator[QueryEvent]:
    """核心循环：一个 turn = 预处理 → 流式调模型 → 执行工具 → 注入附件 → 决定 continue/terminal。

    调用方 `async for` 只能拿到事件；终止原因需要通过 `run_until_terminal` 驱动。
    """
    signal = signal or AbortSignal()
    config = config or PipelineConfig()
    schemas = list(tool_schemas) if tool_schemas is not None else (
        tool_executor.registry.schemas() if tool_executor is not None else []
    )
    state = State(messages=list(initial_messages))
    continue_reason = ContinueReason.NEXT_TURN
    terminal: Terminal | None = None

    while terminal is None:
        # ---- 循环顶部守卫 ----
        if signal.aborted:
            terminal = _terminal(state, TerminalReason.ABORTED_STREAMING, message=signal.reason)
            break
        if state.turn_count >= max_turns:
            terminal = _terminal(
                state,
                TerminalReason.MAX_TURNS,
                message=f"达到最大轮数 max_turns={max_turns}",
                max_turns=max_turns,
            )
            break

        # ---- 阶段一：上下文预处理（七步管线） ----
        pre = await preprocess(
            state.messages,
            system_prompt=system_prompt,
            dynamic_context=dynamic_context or {},
            config=config,
            deps=deps,
            force_context_collapse=continue_reason == ContinueReason.COLLAPSE_DRAIN_RETRY,
        )
        # 预处理结果（snip / microcompact / collapse / autocompact）统一写回状态，
        # 这样下一轮模型调用看到的就是压缩后的上下文。
        state = state.evolve(messages=pre.messages)
        if pre.autocompacted:
            yield SystemMessage(
                uuid=deps.uuid(),
                content=f"[autocompact] 上下文已摘要：{pre.tokens_before_autocompact} -> {pre.tokens_after_autocompact} tokens",
                subtype="autocompact",
            )
        if pre.blocked:
            terminal = _terminal(
                state,
                TerminalReason.BLOCKING_LIMIT,
                message=f"上下文超过阻断阈值：{pre.estimated_tokens} > {config.blocking_limit_tokens}",
                estimated_tokens=pre.estimated_tokens,
                limit_tokens=config.blocking_limit_tokens,
                steps=pre.steps,
            )
            break

        # ---- 阶段二：流式调用模型 ----
        state = state.evolve(
            turn_count=state.turn_count + 1,
            max_output_tokens=state.max_output_tokens,
        )
        api_messages = to_api_messages(state.messages)
        yield StreamRequestStart(model=model, message_count=len(api_messages), turn=state.turn_count)
        request = ModelRequest(
            model=model,
            system_prompt=pre.system_prompt,
            messages=api_messages,
            tools=schemas or None,
            max_tokens=state.max_output_tokens,
            signal=signal,
        )

        text_parts: list[str] = []
        thinking_parts: list[str] = []
        order: list[str] = []
        tool_names: dict[str, str] = {}
        partial_json: dict[str, str] = {}
        stop_reason: str | None = None
        usage: Usage | None = None
        stream_error: ModelAPIError | None = None
        aborted_during_stream = False

        try:
            stream = deps.call_model(request)
            if inspect.isawaitable(stream):
                stream = await stream
            iterator = stream.__aiter__()
            async for event in _iter_with_abort(iterator, signal):
                yield event
                if isinstance(event, TextDelta):
                    text_parts.append(event.text)
                elif isinstance(event, ThinkingDelta):
                    thinking_parts.append(event.thinking)
                elif isinstance(event, ToolUseStart):
                    order.append(event.id)
                    tool_names[event.id] = event.name
                    partial_json.setdefault(event.id, "")
                elif isinstance(event, ToolUseDelta):
                    if event.id not in partial_json:
                        order.append(event.id)
                        partial_json[event.id] = ""
                    partial_json[event.id] += event.partial_json
                elif isinstance(event, MessageDelta):
                    # 兼容 usage 单独成块（stop_reason=None）的流式实现：
                    # 不要用空值覆盖已经收到的 finish_reason。
                    if event.stop_reason is not None:
                        stop_reason = event.stop_reason
                    if event.usage is not None:
                        usage = event.usage
        except AbortedError:
            aborted_during_stream = True
        except ModelAPIError as exc:
            stream_error = exc
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # 未知异常：转成 MODEL_ERROR，避免静默崩溃
            stream_error = ModelAPIError(f"{type(exc).__name__}: {exc}")

        if aborted_during_stream:
            terminal = _terminal(
                state,
                TerminalReason.ABORTED_STREAMING,
                message=signal.reason or "流式请求被中止",
                partial_text="".join(text_parts),
            )
            break

        if stream_error is not None:
            if _is_prompt_too_long(stream_error):
                # 上下文过长：先尝试 collapse drain，再尝试 reactive compact
                if not state.has_attempted_collapse_drain:
                    state = state.evolve(
                        has_attempted_collapse_drain=True,
                        transition=ContinueReason.COLLAPSE_DRAIN_RETRY,
                    )
                    continue_reason = ContinueReason.COLLAPSE_DRAIN_RETRY
                    yield SystemMessage(
                        uuid=deps.uuid(),
                        content="[prompt_too_long] 上下文过长，先尝试压缩折叠（collapse drain）后重试",
                        subtype="prompt_too_long",
                    )
                    continue
                if not state.has_attempted_reactive_compact:
                    compacted = await deps.autocompact(
                        state.messages,
                        force=True,
                        target_tokens=config.autocompact_threshold_tokens,
                    )
                    if getattr(compacted, "compacted", False):
                        state = state.evolve(
                            messages=compacted.messages,
                            has_attempted_reactive_compact=True,
                            transition=ContinueReason.REACTIVE_COMPACT_RETRY,
                        )
                        continue_reason = ContinueReason.REACTIVE_COMPACT_RETRY
                        yield SystemMessage(
                            uuid=deps.uuid(),
                            content="[prompt_too_long] 尝试压缩上下文后重试（reactive compact）",
                            subtype="prompt_too_long",
                        )
                        continue
                terminal = _terminal(
                    state,
                    TerminalReason.PROMPT_TOO_LONG,
                    message="上下文过长且无法继续压缩",
                    error=str(stream_error),
                )
                break
            terminal = _terminal(
                state,
                TerminalReason.MODEL_ERROR,
                message=str(stream_error),
                error_type=getattr(stream_error, "error_type", None),
                status_code=getattr(stream_error, "status_code", None),
            )
            break

        # ---- 阶段三：组装 assistant 消息并处理 stop_reason ----
        assistant, tool_blocks = _build_assistant_message(
            deps.uuid(),
            order,
            tool_names,
            partial_json,
            "".join(text_parts),
            "".join(thinking_parts),
            stop_reason,
        )
        assistant = replace(assistant, usage=usage)
        if usage is not None:
            state = state.evolve(
                total_input_tokens=state.total_input_tokens + usage.input_tokens,
                total_output_tokens=state.total_output_tokens + usage.output_tokens,
            )

        if stop_reason == "max_tokens":
            if not state.output_token_escalated and state.max_output_tokens < MAX_OUTPUT_TOKENS_CAP:
                new_limit = min(state.max_output_tokens * 2, MAX_OUTPUT_TOKENS_CAP)
                state = state.evolve(
                    output_token_escalated=True,
                    max_output_tokens=new_limit,
                    transition=ContinueReason.MAX_OUTPUT_TOKENS_ESCALATE,
                )
                continue_reason = ContinueReason.MAX_OUTPUT_TOKENS_ESCALATE
                yield SystemMessage(
                    uuid=deps.uuid(),
                    content=f"[max_tokens] 输出达上限，提升 max_tokens 至 {new_limit} 后重试（扣留半截输出）",
                    subtype="max_output_tokens_escalate",
                )
                continue
            if state.output_token_recovery_count < MAX_OUTPUT_TOKEN_RECOVERIES:
                state = state.evolve(
                    output_token_recovery_count=state.output_token_recovery_count + 1,
                    transition=ContinueReason.MAX_OUTPUT_TOKENS_RECOVERY,
                )
                continue_reason = ContinueReason.MAX_OUTPUT_TOKENS_RECOVERY
                yield SystemMessage(
                    uuid=deps.uuid(),
                    content=(
                        "[max_tokens] 输出仍达上限，"
                        f"恢复重试 {state.output_token_recovery_count}/{MAX_OUTPUT_TOKEN_RECOVERIES}（扣留半截输出）"
                    ),
                    subtype="max_output_tokens_recovery",
                )
                continue
            # 恢复次数用尽：接受部分输出，丢弃可能被截断的 tool_use
            assistant = replace(
                assistant,
                content=[b for b in assistant.content if not isinstance(b, ToolUseBlock)],
                stop_reason="end_turn",
            )
            tool_blocks = []

        # 追加 assistant 消息（若完全为空则不追加）
        if assistant.content:
            state = state.evolve(messages=[*state.messages, assistant])
        yield assistant
        continue_reason = ContinueReason.NEXT_TURN

        # ---- 阶段四：工具执行（如有） ----
        if tool_blocks:
            ctx = ToolContext(
                signal=signal,
                uuid=deps.uuid,
                cwd=cwd,
                metadata={"state": state},
            )
            result_messages: list[Message] = []
            tool_aborted = False
            try:
                if deps.run_tools is not None:
                    source = deps.run_tools(tool_blocks, ctx)
                elif tool_executor is not None:
                    source = tool_executor.run(tool_blocks, ctx)
                else:
                    # 没有执行器：每个调用都返回错误结果
                    async def _missing() -> AsyncIterator[Message]:
                        for call in tool_blocks:
                            yield UserMessage(
                                uuid=deps.uuid(),
                                content=[
                                    ToolResultBlock(
                                        tool_use_id=call.id,
                                        content=f"No tool executor for: {call.name}",
                                        is_error=True,
                                    )
                                ],
                            )

                    source = _missing()

                async for message in source:
                    yield message
                    result_messages.append(message)
                if signal.aborted:
                    tool_aborted = True
            except AbortedError:
                tool_aborted = True
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                # 执行器自身异常：补齐缺失结果，避免断链的 tool_use
                yielded_result_ids = {
                    block.tool_use_id
                    for msg in result_messages
                    if isinstance(msg, UserMessage)
                    for block in msg.content
                    if isinstance(block, ToolResultBlock)
                }
                for call in tool_blocks:
                    if call.id not in yielded_result_ids:
                        result_messages.append(
                            UserMessage(
                                uuid=deps.uuid(),
                                content=[
                                    ToolResultBlock(
                                        tool_use_id=call.id,
                                        content=f"Tool execution error: {type(exc).__name__}: {exc}",
                                        is_error=True,
                                    )
                                ],
                            )
                        )

            if tool_aborted:
                if result_messages:
                    state = state.evolve(messages=[*state.messages, *result_messages])
                terminal = _terminal(
                    state,
                    TerminalReason.ABORTED_TOOLS,
                    message=signal.reason or "工具执行被中止",
                    completed_results=len(result_messages),
                )
                break

            state = state.evolve(messages=[*state.messages, *result_messages])

            # 工具后置 hook
            if deps.post_tool_hook is not None:
                hook_ctx = HookContext(signal=signal, turn_count=state.turn_count, cwd=cwd)
                hook_terminated = False
                for message in result_messages:
                    if not isinstance(message, UserMessage):
                        continue
                    for block in message.content:
                        if not isinstance(block, ToolResultBlock):
                            continue
                        call = next((c for c in tool_blocks if c.id == block.tool_use_id), None)
                        if call is None:
                            continue
                        result = await _maybe_await(deps.post_tool_hook(call, block, hook_ctx))
                        if isinstance(result, bool):
                            decision = "allow" if result else "block"
                            reason = ""
                        else:
                            decision = result.decision
                            reason = result.reason
                        if decision == "prevent":
                            terminal = _terminal(
                                state,
                                TerminalReason.HOOK_STOPPED,
                                message=reason or "工具后置 hook 阻止了继续",
                            )
                            hook_terminated = True
                            break
                        if decision == "block":
                            feedback = UserMessage(
                                uuid=deps.uuid(),
                                content=[TextBlock(f"[工具 hook] {reason}")],
                            )
                            state = state.evolve(messages=[*state.messages, feedback])
                            yield feedback
                    if hook_terminated:
                        break
                if hook_terminated:
                    break

            # 附件注入（例如文件变更、上下文提醒）
            if inject_attachments is not None:
                attachments = await _maybe_await(inject_attachments(state))
                for attachment in attachments:
                    state = state.evolve(messages=[*state.messages, attachment])
                    yield attachment

            # 继续下一轮：带着工具结果回到循环顶部
            state = state.evolve(transition=ContinueReason.NEXT_TURN)
            continue_reason = ContinueReason.NEXT_TURN
            continue

        # ---- 阶段五：无工具调用 → Stop hook → 终止/继续 ----
        if deps.stop_hook is not None and not state.stop_hook_active:
            hook_result = await _maybe_await(
                deps.stop_hook(
                    state.messages,
                    HookContext(signal=signal, turn_count=state.turn_count, cwd=cwd),
                )
            )
            if isinstance(hook_result, bool):
                decision = "allow" if hook_result else "block"
                reason = ""
            else:
                decision = hook_result.decision
                reason = hook_result.reason
            if decision == "prevent":
                terminal = _terminal(
                    state,
                    TerminalReason.STOP_HOOK_PREVENTED,
                    message=reason or "Stop hook 阻止了结束",
                )
                break
            if decision == "block":
                # stop_hook_blocking：把理由作为用户消息注入，让模型继续修正
                state = state.evolve(
                    stop_hook_active=True,
                    transition=ContinueReason.STOP_HOOK_BLOCKING,
                )
                feedback = UserMessage(
                    uuid=deps.uuid(),
                    content=[TextBlock(reason or "请继续完成任务，不要在此结束。")],
                )
                state = state.evolve(messages=[*state.messages, feedback])
                yield feedback
                continue_reason = ContinueReason.STOP_HOOK_BLOCKING
                yield SystemMessage(
                    uuid=deps.uuid(),
                    content=f"[stop_hook] 阻止结束并继续：{reason}",
                    subtype="stop_hook_blocking",
                )
                continue

        terminal = _terminal(state, TerminalReason.COMPLETED, message="正常结束")

    yield terminal


async def _maybe_await(value: Any) -> Any:
    if inspect.isawaitable(value):
        return await value
    return value


async def run_until_terminal(
    initial_messages: list[Message],
    deps: QueryDeps,
    *,
    on_event: Callable[[QueryEvent], None] | None = None,
    **kwargs: Any,
) -> Terminal:
    """驱动循环直到终止。因为 async generator 的 return 值不会被 `async for` 暴露，
    需要手动 `__anext__` 到 StopAsyncIteration 来拿最后的 Terminal。"""
    generator = query_loop(initial_messages, deps, **kwargs)
    terminal: Terminal | None = None
    try:
        while True:
            try:
                event = await generator.__anext__()
            except StopAsyncIteration:
                break
            if isinstance(event, Terminal):
                terminal = event
            elif on_event is not None:
                on_event(event)
    finally:
        await generator.aclose()
    if terminal is None:
        raise RuntimeError("query_loop 未产出 Terminal 就结束了")
    return terminal
