"""模型提供方（Provider）适配层。

- ScriptedModel：离线可测试的脚本化模型，回放预设的 StreamEvent 序列。
- llm_summarizer：用同一个 call_model 生成对话摘要，供 autocompact 使用。
- OpenAICompatibleProvider：可选的真实模型适配（OpenAI/DeepSeek 等兼容 /chat/completions
  的流式接口，仅依赖标准库；需要网络与 API Key，不在离线测试范围内）。
"""
from __future__ import annotations

import asyncio
import json
import urllib.error
import urllib.request
from typing import Any, AsyncIterator, Callable, Iterable, Iterator

from .compression import fallback_summary
from .deps import QueryDeps
from .types import (
    AbortedError,
    AssistantMessage,
    ImageBlock,
    Message,
    MessageDelta,
    ModelAPIError,
    ModelRequest,
    StreamEvent,
    TextBlock,
    TextDelta,
    ThinkingBlock,
    ToolResultBlock,
    ToolUseDelta,
    ToolUseStart,
    ToolUseBlock,
    UserMessage,
    Usage,
    to_api_messages,
)


class ScriptedModel:
    """按顺序回放预设响应。字符串响应会被包装成一次纯文本回复。"""

    def __init__(self, responses: Iterable[Iterable[StreamEvent] | str]) -> None:
        self._responses = [self._normalize(r) for r in responses]
        self.requests: list[ModelRequest] = []

    @staticmethod
    def _normalize(response: Iterable[StreamEvent] | str) -> list[StreamEvent]:
        if isinstance(response, str):
            return [TextDelta(response), MessageDelta(stop_reason="end_turn")]
        return list(response)

    async def call_model(self, request: ModelRequest) -> AsyncIterator[StreamEvent]:
        self.requests.append(request)
        if not self._responses:
            raise RuntimeError("ScriptedModel: 没有剩余的预设响应")
        events = self._responses.pop(0)

        async def gen() -> AsyncIterator[StreamEvent]:
            for event in events:
                if request.signal.aborted:
                    raise AbortedError(request.signal.reason)
                yield event

        return gen()


def make_summarizer(
    call_model: Callable[[ModelRequest], Any],
    *,
    model: str = "",
    max_tokens: int = 512,
):
    """返回一个 async summarizer(messages) -> str，用 LLM 对历史消息做摘要。"""

    async def summarizer(messages: list[Message]) -> str:
        api = to_api_messages(messages)
        request = ModelRequest(
            model=model,
            system_prompt="你是对话摘要器。请用简洁的中文总结以下对话的关键事实、已完成的步骤和未完事项，不要编造。",
            messages=api,
            tools=None,
            max_tokens=max_tokens,
        )
        stream = call_model(request)
        if asyncio.iscoroutine(stream):
            stream = await stream
        parts: list[str] = []
        async for event in stream:
            if isinstance(event, TextDelta):
                parts.append(event.text)
        text = "".join(parts).strip()
        return text or fallback_summary(messages)

    return summarizer


def make_query_deps(
    call_model: Callable[[ModelRequest], Any],
    *,
    uuid: Callable[[], str],
    model: str = "",
    autocompact_summarizer: Callable[[list[Message]], Any] | None = None,
    keep_recent: int = 4,
    with_snip: bool = True,
    stop_hook: Any = None,
    post_tool_hook: Any = None,
) -> QueryDeps:
    """组装 QueryDeps：自动配置 snip 与基于摘要器的 autocompact。"""
    from .compression import make_autocompact, snip_compress

    summarizer = autocompact_summarizer or (lambda msgs: fallback_summary(msgs))

    async def _auto(messages: list[Message], *, force: bool = False, target_tokens: int | None = None):
        sm = make_autocompact(summarizer, uuid, keep_recent=keep_recent)
        return await sm(messages, force=force, target_tokens=target_tokens)

    return QueryDeps(
        call_model=call_model,
        uuid=uuid,
        autocompact=_auto,
        snip=snip_compress if with_snip else None,
        stop_hook=stop_hook,
        post_tool_hook=post_tool_hook,
    )


# ---------------------------------------------------------------------------
# OpenAI 兼容的流式 Provider（可选）
# ---------------------------------------------------------------------------


def _openai_messages(messages: list[Message]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for message in messages:
        if isinstance(message, UserMessage):
            texts: list[str] = []
            tool_messages: list[dict[str, Any]] = []
            for block in message.content:
                if isinstance(block, TextBlock):
                    texts.append(block.text)
                elif isinstance(block, ToolResultBlock):
                    tool_messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": block.tool_use_id,
                            "content": block.content,
                        }
                    )
                elif isinstance(block, ImageBlock):
                    texts.append("[image]")
            if texts or not tool_messages:
                out.append({"role": "user", "content": "\n".join(texts)})
            out.extend(tool_messages)
        elif isinstance(message, AssistantMessage):
            texts = [b.text for b in message.content if isinstance(b, TextBlock)]
            tool_calls = []
            for block in message.content:
                if isinstance(block, ToolUseBlock):
                    tool_calls.append(
                        {
                            "id": block.id,
                            "type": "function",
                            "function": {
                                "name": block.name,
                                "arguments": json.dumps(block.input, ensure_ascii=False),
                            },
                        }
                    )
            entry: dict[str, Any] = {
                "role": "assistant",
                "content": "\n".join(texts) if texts else None,
            }
            if tool_calls:
                entry["tool_calls"] = tool_calls
            out.append(entry)
    return out


def _openai_tools(tools: list[Any] | None) -> list[dict[str, Any]] | None:
    if not tools:
        return None
    return [
        {
            "type": "function",
            "function": {
                "name": tool.name,
                "description": tool.description,
                "parameters": tool.input_schema,
            },
        }
        for tool in tools
    ]


def iter_sse_chunks(lines: Iterable[bytes]) -> Iterator[dict[str, Any]]:
    """解析 OpenAI 兼容接口的 SSE 行，产出 JSON chunk（供测试与 Provider 复用）。"""
    for raw in lines:
        line = raw.decode("utf-8", errors="replace").strip()
        if not line or line.startswith(":"):
            continue
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            break
        try:
            yield json.loads(data)
        except json.JSONDecodeError:
            continue


_FINISH_MAP = {
    "stop": "end_turn",
    "tool_calls": "tool_use",
    "length": "max_tokens",
    "content_filter": "end_turn",
}


class OpenAICompatibleProvider:
    """OpenAI /chat/completions 兼容的流式 Provider（DeepSeek 等均可）。"""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        *,
        model: str = "",
        timeout: float = 120.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout = timeout

    async def call_model(self, request: ModelRequest) -> AsyncIterator[StreamEvent]:
        payload: dict[str, Any] = {
            "model": request.model or self.model,
            "messages": [
                *([{"role": "system", "content": request.system_prompt}] if request.system_prompt else []),
                *_openai_messages(request.messages),
            ],
            "max_tokens": request.max_tokens,
            "stream": True,
        }
        tools = _openai_tools(request.tools)
        if tools:
            payload["tools"] = tools

        url = f"{self.base_url}/chat/completions"
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")

        def _open():
            req = urllib.request.Request(
                url,
                data=body,
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {self.api_key}",
                },
                method="POST",
            )
            return urllib.request.urlopen(req, timeout=self.timeout)  # noqa: S310

        try:
            response = await asyncio.to_thread(_open)
        except urllib.error.HTTPError as exc:
            detail = ""
            try:
                detail = exc.read().decode("utf-8", errors="replace")
            except Exception:
                pass
            error_type = None
            try:
                parsed = json.loads(detail)
                error_type = parsed.get("error", {}).get("code") or parsed.get("error", {}).get("type")
            except Exception:
                pass
            if exc.code == 413 or (error_type and "context" in str(error_type)) or "prompt is too long" in detail.lower():
                from .types import PromptTooLongError

                raise PromptTooLongError(detail or str(exc), status_code=exc.code) from exc
            raise ModelAPIError(detail or str(exc), status_code=exc.code, error_type=error_type) from exc
        except urllib.error.URLError as exc:
            raise ModelAPIError(f"network error: {exc.reason}") from exc

        iterator = iter_sse_chunks(response)
        sentinel = object()
        tool_index_to_id: dict[int, str] = {}
        try:
            while True:
                if request.signal.aborted:
                    raise AbortedError(request.signal.reason)
                try:
                    chunk = await asyncio.to_thread(next, iterator, sentinel)
                except Exception as exc:
                    if isinstance(exc, AbortedError):
                        raise
                    raise ModelAPIError(f"stream error: {type(exc).__name__}: {exc}") from exc
                if chunk is sentinel:
                    break

                usage = chunk.get("usage")
                if chunk.get("choices"):
                    choice = chunk["choices"][0]
                    delta = choice.get("delta") or {}
                    if delta.get("reasoning_content"):
                        from .types import ThinkingDelta

                        yield ThinkingDelta(thinking=delta["reasoning_content"])
                    if delta.get("content"):
                        yield TextDelta(text=delta["content"])
                    for tool_delta in delta.get("tool_calls") or []:
                        index = tool_delta.get("index", 0)
                        tool_id = tool_delta.get("id")
                        if tool_id:
                            tool_index_to_id[index] = tool_id
                        tool_id = tool_id or tool_index_to_id.get(index, f"tool_{index}")
                        function = tool_delta.get("function") or {}
                        if function.get("name"):
                            yield ToolUseStart(id=tool_id, name=function["name"])
                        if function.get("arguments"):
                            yield ToolUseDelta(id=tool_id, partial_json=function["arguments"])
                    finish = choice.get("finish_reason")
                    if finish:
                        yield MessageDelta(
                            stop_reason=_FINISH_MAP.get(finish, "end_turn"),
                            usage=_usage_from_chunk(usage),
                        )
                elif usage:
                    yield MessageDelta(stop_reason=None, usage=_usage_from_chunk(usage))
        finally:
            try:
                response.close()
            except Exception:
                pass


def _usage_from_chunk(usage: dict[str, Any] | None) -> Usage | None:
    if not usage:
        return None
    return Usage(
        input_tokens=int(usage.get("prompt_tokens") or 0),
        output_tokens=int(usage.get("completion_tokens") or 0),
        cache_read_input_tokens=int(
            (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
        ),
    )
