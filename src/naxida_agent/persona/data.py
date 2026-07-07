"""读取 data/persona/nahida/ 下的静态语料。"""

from __future__ import annotations

import json
from pathlib import Path


def load_persona(persona_dir: str | Path) -> dict:
    """返回 persona.json 内容。"""
    p = Path(persona_dir) / "persona.json"
    return json.loads(p.read_text(encoding="utf-8"))


def load_voice_lines(persona_dir: str | Path) -> list[dict]:
    """返回 voice_lines.jsonl 里的所有台词，格式 [{category, text}, ...]。"""
    p = Path(persona_dir) / "voice_lines.jsonl"
    lines = []
    with p.open(encoding="utf-8") as f:
        for raw in f:
            raw = raw.strip()
            if not raw:
                continue
            lines.append(json.loads(raw))
    return lines
