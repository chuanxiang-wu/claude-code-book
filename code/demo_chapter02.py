"""第 2 章 Agent 框架在线演示：连接 OpenAI 兼容接口（OpenAI / DeepSeek 等）。

准备工作：编辑 code/.env（没有的话从 code/.env.example 复制一份）：
    OPENAI_API_KEY=sk-...
    OPENAI_BASE_URL=https://api.deepseek.com/v1
    OPENAI_MODEL=deepseek-chat

运行：
    python code/demo_chapter02.py
    python code/demo_chapter02.py --prompt "列出当前目录文件"
    python code/demo_chapter02.py --base-url https://api.openai.com/v1 --model gpt-4o-mini

演示内容：
1. 连接真实的 OpenAI 兼容流式接口
2. 一轮或多轮工具调用（list_dir / write_file / read_file）
3. Stop hook：模型结束后检查输出，若要求补充则让它继续修正
"""
from __future__ import annotations

import argparse
import asyncio
import itertools
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent_framework import (  # noqa: E402
    AssistantMessage,
    HookResult,
    Message,
    OpenAICompatibleProvider,
    SystemMessage,
    Terminal,
    TextBlock,
    TextDelta,
    ToolExecutor,
    ToolRegistry,
    ToolResultBlock,
    ToolUseStart,
    ToolUseSummaryMessage,
    UserMessage,
    build_system_prompt,
    default_tools,
    make_query_deps,
    run_until_terminal,
)
from agent_framework.env import load_dotenv  # noqa: E402

DEFAULT_BASE_URL = "https://api.deepseek.com/v1"
DEFAULT_MODEL = "deepseek-chat"
DEFAULT_PROMPT = (
    "请先用 list_dir 查看当前目录，然后用 write_file 创建 demo_output.txt，"
    "写入一句中文问候，最后用 read_file 读回并告诉我内容。"
)


def make_uuid():
    counter = itertools.count(1)
    return lambda: f"msg-{next(counter)}"


class Printer:
    """把流式事件打印成人类可读的终端输出。"""

    def __init__(self) -> None:
        self._streamed_text = False

    def __call__(self, event) -> None:
        if isinstance(event, TextDelta):
            print(event.text, end="", flush=True)
            self._streamed_text = True
        elif isinstance(event, AssistantMessage):
            if self._streamed_text:
                print()
                self._streamed_text = False
            tool_names = [type(b).__name__ for b in event.content if not isinstance(b, TextBlock)]
            print(f"  [assistant] stop_reason={event.stop_reason} blocks={tool_names or ['text']}")
        elif isinstance(event, ToolUseStart):
            print(f"  [tool_use] {event.name} ({event.id})")
        elif isinstance(event, UserMessage):
            for block in event.content:
                if isinstance(block, ToolResultBlock):
                    status = "ERROR" if block.is_error else "ok"
                    preview = block.content.replace("\n", " | ")[:160]
                    print(f"  [tool_result:{status}] {preview}")
                elif isinstance(block, TextBlock):
                    print(f"  [user] {block.text}")
        elif isinstance(event, ToolUseSummaryMessage):
            print(f"  [tool_summary] {event.summary}")
        elif isinstance(event, SystemMessage):
            print(f"  [system:{event.subtype}] {event.content}")
        elif isinstance(event, Terminal):
            print(f"  [terminal] {event.reason.value} turns={event.turns} message={event.message}")


def stop_hook(messages: list[Message], ctx):
    """Stop hook 示例：要求 final 输出必须包含"完成"二字，否则阻止结束。"""
    if ctx.turn_count >= 6:
        return HookResult(decision="allow")
    last_assistant = next(
        (m for m in reversed(messages) if isinstance(m, AssistantMessage)), None
    )
    if last_assistant is None:
        return HookResult(decision="allow")
    text = "".join(b.text for b in last_assistant.content if isinstance(b, TextBlock))
    if "完成" not in text:
        return HookResult(decision="block", reason="请在最终回答中包含“完成”二字。")
    return HookResult(decision="allow")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="第 2 章 Agent 框架在线演示")
    parser.add_argument("--env-file", default=None, help="指定 .env 路径（默认 code/.env，其次当前目录 .env）")
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--cwd", default=os.getcwd(), help="工具可操作的工作目录")
    parser.add_argument("--max-turns", type=int, default=10)
    parser.add_argument("--no-stop-hook", action="store_true", help="关闭 Stop hook 示例")
    return parser.parse_args()


def load_env_file(specified: str | None) -> Path | None:
    """加载 .env：显式指定 > code/.env > 当前工作目录 .env。已存在的系统环境变量优先。"""
    candidates = [Path(specified)] if specified else [ROOT / ".env", Path.cwd() / ".env"]
    for candidate in candidates:
        if candidate.is_file():
            load_dotenv(candidate)
            return candidate.resolve()
    return None


async def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    args = parse_args()
    env_file = load_env_file(args.env_file)
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        print(f"已加载 .env：{env_file}" if env_file else "未找到 .env 文件")
        print("缺少 OPENAI_API_KEY。")
        print("请编辑 code/.env（可先复制 code/.env.example），填入：OPENAI_API_KEY=sk-...")
        print("也可以临时设置环境变量，或用 --env-file 指定其他 .env 文件。")
        return 1
    base_url = args.base_url or os.environ.get("OPENAI_BASE_URL") or DEFAULT_BASE_URL
    model = args.model or os.environ.get("OPENAI_MODEL") or DEFAULT_MODEL

    cwd = str(Path(args.cwd).resolve())
    provider = OpenAICompatibleProvider(
        base_url=base_url,
        api_key=api_key,
        model=model,
    )
    deps = make_query_deps(
        provider.call_model,
        uuid=make_uuid(),
        model=model,
        stop_hook=None if args.no_stop_hook else stop_hook,
    )
    executor = ToolExecutor(ToolRegistry(default_tools()))
    printer = Printer()

    print(f"env file = {env_file or '(none)'}")
    print(f"base_url = {base_url}")
    print(f"model    = {model}")
    print(f"cwd      = {cwd}")
    print(f"prompt   = {args.prompt}")
    print("=" * 72)

    terminal = await run_until_terminal(
        [UserMessage.text(args.prompt, "user-1")],
        deps,
        on_event=printer,
        system_prompt=build_system_prompt(
            "你是一个会使用工具的编程助手。需要操作文件时请调用工具，最后用中文简要说明结果。",
            {"工作目录": cwd, "平台": sys.platform},
        ),
        tool_executor=executor,
        max_turns=args.max_turns,
        cwd=cwd,
        model=model,
    )
    printer(terminal)

    if terminal.is_error:
        print(f"对话异常结束：{terminal.reason.value} - {terminal.message}")
        if terminal.details:
            print(f"details: {terminal.details}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
