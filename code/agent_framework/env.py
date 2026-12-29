"""轻量 .env 加载器：不需要 python-dotenv 等第三方依赖。

支持：
- 注释行（# 开头）与空行
- KEY=VALUE 与 export KEY=VALUE
- 用单引号或双引号包裹的值
- 已存在的环境变量优先，不会被 .env 覆盖（除非 override=True）
"""
from __future__ import annotations

import os
from pathlib import Path


def parse_dotenv(text: str) -> dict[str, str]:
    values: dict[str, str] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export "):].strip()
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        if key:
            values[key] = value
    return values


def load_dotenv(path: str | os.PathLike[str], *, override: bool = False) -> dict[str, str]:
    """读取 .env 并写入 os.environ；返回解析出的键值。文件不存在时返回空字典。"""
    p = Path(path)
    if not p.is_file():
        return {}
    values = parse_dotenv(p.read_text(encoding="utf-8"))
    for key, value in values.items():
        if override or not os.environ.get(key):
            os.environ[key] = value
    return values
