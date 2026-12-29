# Agent 框架（第 2 章《对话循环：Agent 的心跳》配套实现）

纯标准库 Python 3.11 实现的最小 Agent 框架，把第 2 章的设计落到了可运行代码：

- **心跳引擎**：`query_loop` 是异步生成器（async generator）。每一轮 `调模型 → 执行工具 → 继续` 结束后迭代器会结束，由调用方重新驱动；直到某次产出 `Terminal` 才真正停止。
- **三段式状态模型**：`State` / `Continue` / `Terminal`，每轮都是"读旧状态 → 产出信号 → 构造新状态"，避免共享可变状态。
- **十种终止原因、七种继续原因**：完整枚举见 `state.py`。
- **依赖注入**：`QueryDeps` 注入 `call_model / microcompact / autocompact / uuid` 以及可选的 `snip / collapse_context / run_tools / stop_hook / post_tool_hook`，因此不联网、没有 API Key 也能完整测试循环逻辑。
- **协作式取消**：`AbortSignal`（对应 JS 的 AbortController）配合 `raise_if_aborted()` 与 `wait()`，能中断流式请求和工具执行。
- **上下文管理**：七步预处理管线（工具结果预算 → Snip → Microcompact → Context Collapse → 稳定系统提示 → Autocompact → Token 阻断）全部实现。

## 文件结构

```
code/
├── agent_framework/
│   ├── types.py        # 数据形状：消息/内容块/流式事件/错误/AbortSignal/ModelRequest
│   ├── state.py        # State / Continue / Terminal / 7 种 ContinueReason / 10 种 TerminalReason
│   ├── compression.py  # token 估算 + 七步预处理管线及各项压缩函数
│   ├── tools.py        # Tool / ToolRegistry / PermissionChecker / ToolExecutor（并发分区）
│   ├── hooks.py        # StopHook / PostToolHook / HookResult
│   ├── deps.py         # QueryDeps 依赖注入容器
│   ├── loop.py         # query_loop 心跳引擎 + run_until_terminal 驱动器
│   ├── providers.py    # ScriptedModel 离线模型、摘要器、OpenAI 兼容 Provider
│   └── builtin_tools.py# 示例工具：read_file/list_dir/write_file/echo/calc
├── demo_chapter02.py   # 在线演示（真实 OpenAI 兼容接口 + 工具回合 + stop_hook）
├── .env.example        # 在线演示环境变量模板（复制为 .env 后填入 OPENAI_API_KEY）
└── tests/
    └── test_agent_framework.py  # 29 个离线单元测试
```

## 快速开始

```bash
cd code
python -m unittest discover -s tests -v  # 29 个离线测试（无需 API Key）

# 在线演示：编辑 code/.env（可先复制 code/.env.example）并填入 OPENAI_API_KEY
python demo_chapter02.py
```

### 在线演示说明

`demo_chapter02.py` 启动时会自动加载 `code/.env`（其次当前目录的 `.env`，也可用 `--env-file` 指定）；
文件名和格式见 `.env.example`：

```dotenv
OPENAI_API_KEY=sk-...
OPENAI_BASE_URL=https://api.deepseek.com/v1
OPENAI_MODEL=deepseek-chat
```

系统环境变量优先于 `.env`；默认连接 DeepSeek 的 OpenAI 兼容接口，可用参数覆盖：

```bash
python demo_chapter02.py --base-url https://api.openai.com/v1 --model gpt-4o-mini
python demo_chapter02.py --prompt "列出当前目录文件" --cwd .
python demo_chapter02.py --no-stop-hook
```

演示会流式打印模型输出、工具调用与工具结果，并启用一个 Stop hook 示例：若最终回答未包含“完成”二字，会阻止结束一次并要求模型修正（由 `stop_hook_active` 防止无限循环）。

> 单元测试完全离线（用 `ScriptedModel` 注入假响应），不需要 API Key。

## 最小用法

```python
import asyncio, itertools
from agent_framework import (
    ScriptedModel, UserMessage, ToolRegistry, ToolExecutor,
    default_tools, make_query_deps, run_until_terminal,
)

async def main():
    counter = itertools.count(1)
    model = ScriptedModel(["你好，我是 Agent。"])
    deps = make_query_deps(model.call_model, uuid=lambda: f"msg-{next(counter)}")
    terminal = await run_until_terminal(
        [UserMessage.text("你好", "user-1")],
        deps,
        model="scripted-model",
    )
    print(terminal.reason, terminal.turns)

asyncio.run(main())
```

接入真实模型（OpenAI / DeepSeek 等兼容 `/chat/completions` 的流式接口）：

```python
from agent_framework import OpenAICompatibleProvider, make_query_deps

provider = OpenAICompatibleProvider(
    base_url="https://api.deepseek.com/v1",
    api_key="sk-...",
    model="deepseek-chat",
)
deps = make_query_deps(provider.call_model, uuid=lambda: __import__("uuid").uuid4().hex)
terminal = await run_until_terminal(
    [UserMessage.text("帮我读一下 README.md", "user-1")],
    deps,
    tool_executor=ToolExecutor(ToolRegistry(default_tools())),
    model="deepseek-chat",
    cwd="/path/to/workdir",
)
```

> `OpenAICompatibleProvider` 只依赖标准库（`urllib`），不在离线测试覆盖范围内；生产使用建议换成 `httpx`/SDK 实现并补充重试、日志。

## 七步预处理管线

`compression.py` 的 `preprocess()` 按顺序执行，越靠前越轻量：

| 步骤 | 实现 | 缓存影响 |
|---|---|---|
| ① 工具结果预算 | `apply_tool_result_budget`：超长 tool_result 截为 head+tail，可选落盘 | 截断内容会变，但比整段移除温和 |
| ② Snip | `snip_compress`：按"回合单元"从最旧开始删除，tool_use 与 tool_result 成组保留/删除 | 修改消息序列 |
| ③ Microcompact | `microcompact`：只清空较旧 tool_result 的正文，结构不变 | 对前缀缓存友好 |
| ④ Context Collapse | `collapse_consecutive_messages`：合并连续同类纯文本消息，无损 | 减少消息数 |
| ⑤ 系统提示组装 | `build_system_prompt`：动态上下文按 key 排序拼接 | 保证相同输入字节完全一致，保护缓存命中 |
| ⑥ Autocompact | `make_autocompact`：超阈值时摘要旧历史，保留最近 N 条 | 最后一道防线 |
| ⑦ Token 阻断检查 | 超过 `blocking_limit_tokens` 返回 `BLOCKING_LIMIT` | — |

所有阈值在 `PipelineConfig` 中可调（默认 autocompact 100k、blocking 160k）。

## 循环事件与终止

`query_loop` 产出的事件类型：

- `StreamRequestStart`：发起一次 API 请求前的 UI 提示
- `TextDelta / ThinkingDelta / ToolUseStart / ToolUseDelta / MessageDelta`：流式增量
- `AssistantMessage / UserMessage / SystemMessage / AttachmentMessage / ProgressMessage / ToolUseSummaryMessage`：消息事件
- `Terminal`：终止信号（**注意**：`async for` 拿不到生成器的 return 值，终止状态是通过单独的 `yield` 给出的；推荐直接用 `run_until_terminal`）

终止原因（`TerminalReason`）：

`completed`、`aborted_streaming`、`aborted_tools`、`max_turns`、`blocking_limit`、`prompt_too_long`、`model_error`、`stop_hook_prevented`、`hook_stopped`、`image_error`

继续原因（`ContinueReason`）与对应恢复逻辑：

- `next_turn`：模型发出 tool_use，执行完工具后继续
- `max_output_tokens_escalate`：首次 `stop_reason=max_tokens`，提高 `max_tokens`（上限 16384）并重试，扣留半截输出
- `max_output_tokens_recovery`：升级后仍截断，最多恢复重试 3 次
- `collapse_drain_retry`：收到 prompt too long，先尝试强制上下文折叠
- `reactive_compact_retry`：折叠后仍 too long，调用一次 `autocompact(force=True)` 摘要历史
- `stop_hook_blocking`：Stop hook 返回 `block`，把理由作为用户消息注入并继续
- `token_budget_continuation`：枚举保留（可为后续 token 预算控制扩展）

## 工具执行

- `ToolExecutor` 把相邻的只读工具合并为一个并发批次，其余按调用顺序串行执行。
- 权限检查（`PermissionChecker`）在调用工具前执行，拒绝时返回 `is_error=True` 的 `tool_result`。
- 工具 handler 抛异常不会打断循环，而是转成 `Error: ...` 的 `tool_result` 交给模型处理。
- 每个工具调用产出一条 `UserMessage(ToolResultBlock)`，整批结束后产出一条 `ToolUseSummaryMessage`。
- 执行器自身抛异常时会为缺失结果补齐错误结果，确保 assistant 的每个 `tool_use.id` 都有对应 `tool_result.id`。

## 设计取舍

1. **为什么终止用 `yield Terminal` 而不是 return**：调用方常用 `async for`，而 Python 异步生成器的 return 值不会通过 `async for` 暴露；单独一条 `Terminal` 事件让用手动驱动和用 `run_until_terminal` 两种方式都能拿到终止原因。
2. **为什么预处理结果写回 `state.messages`**：snip/microcompact/collapse/autocompact 改变了上下文，若只用于当次请求、不写回状态，下一轮会重新变长并重复消耗。写回后循环状态与模型看到的上下文保持一致。
3. **为什么 `AbortSignal` 不能被 `.return()` 替代**：关闭生成器不会取消正在等待的网络 I/O 或工具协程；循环在流式读取和工具执行处都用 `wait()` 与业务任务竞争，取消能立即生效。
4. **为什么系统提示与动态上下文要排序**：提示词前缀稳定才能命中 provider 的前缀缓存；动态上下文顺序不稳定会导致每次请求的缓存前缀都不同。
5. **未实现的部分**：`token_budget_continuation` 仅保留枚举；`image_error` 仅保留枚举；真实 Provider 的错误重试/限流策略留给业务层。

## 扩展点

- 自定义工具：实现 `Tool(name, description, input_schema, handler, read_only=...)` 并注册到 `ToolRegistry`。
- 自定义摘要器：给 `make_query_deps(..., autocompact_summarizer=async_fn)`，或直接构造 `make_autocompact(summarizer, uuid)`。
- 自定义模型：向 `QueryDeps.call_model` 传入 `async def(request) -> AsyncIterator[StreamEvent]` 或返回该迭代器的可等待对象。
- 自定义工具执行：向 `QueryDeps.run_tools` 注入 `async def(tool_calls, ctx) -> AsyncIterator[Message]` 以覆盖默认执行器（比如接入沙箱/远程执行）。
