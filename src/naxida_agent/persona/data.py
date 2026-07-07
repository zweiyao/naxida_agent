"""读取 data/persona/nahida/ 下的静态语料。"""

from __future__ import annotations

import json
from pathlib import Path

# 战斗 / 受击类 category 前缀：短促、无角色语调，不适合日常对话 RAG。
# 想更宽松只需在这里删几行；想更严格加几行即可。
EXCLUDED_CATEGORY_PREFIXES: tuple[str, ...] = (
    "元素战技",
    "倒下",
    "重受击",
    "生命值低",
    "同伴生命值低",
)


def load_persona(persona_dir: str | Path) -> dict:
    """返回 persona.json 内容。"""
    p = Path(persona_dir) / "persona.json"
    return json.loads(p.read_text(encoding="utf-8"))


def _is_excluded(category: str, prefixes: tuple[str, ...]) -> bool:
    return any(category.startswith(p) for p in prefixes)


def load_voice_lines(
    persona_dir: str | Path,
    exclude_prefixes: tuple[str, ...] | None = EXCLUDED_CATEGORY_PREFIXES,
) -> list[dict]:
    """返回 voice_lines.jsonl 里的所有台词，格式 [{category, text}, ...]。

    默认剔除 EXCLUDED_CATEGORY_PREFIXES 里的战斗类。传 None 或空 tuple 拿全量。
    """
    p = Path(persona_dir) / "voice_lines.jsonl"
    prefixes = exclude_prefixes or ()
    lines = []
    with p.open(encoding="utf-8") as f:
        for raw in f:
            raw = raw.strip()
            if not raw:
                continue
            item = json.loads(raw)
            if prefixes and _is_excluded(item.get("category", ""), prefixes):
                continue
            lines.append(item)
    return lines
