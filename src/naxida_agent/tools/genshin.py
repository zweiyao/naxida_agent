"""原神角色信息工具：存档 & 查询。"""

from __future__ import annotations

from langchain_core.tools import tool

from ..db import list_characters, save_character


@tool
def save_genshin_character(name: str, level: int, equipment: str = "") -> str:
    """把一个原神角色的信息写入数据库（已存在的同名角色会被覆盖更新）。

    Args:
        name: 角色名，例如 "胡桃"、"夜兰"。
        level: 角色等级，整数 1-90。
        equipment: 装备描述（武器、圣遗物等），自由文本，可为空。
    """
    try:
        lvl = int(level)
    except (TypeError, ValueError):
        return f"等级必须是整数，收到：{level!r}"
    if lvl < 1 or lvl > 90:
        return f"等级 {lvl} 超出 1-90 范围。"
    save_character(name=name.strip(), level=lvl, equipment=equipment or "")
    return f"已保存：{name} (Lv.{lvl})，装备：{equipment or '未设置'}"


@tool
def list_genshin_characters() -> str:
    """查看数据库中所有已保存的原神角色及其等级与装备。"""
    rows = list_characters()
    if not rows:
        return "数据库中暂无任何角色。"
    lines = [f"已保存的原神角色 (共 {len(rows)} 位):"]
    for r in rows:
        lines.append(
            f"- {r['name']} Lv.{r['level']} | 装备: {r['equipment'] or '未设置'}"
        )
    return "\n".join(lines)
