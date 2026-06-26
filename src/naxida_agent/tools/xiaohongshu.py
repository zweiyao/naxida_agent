"""小红书推文查询工具（mock 实现）。

小红书没有公开 API 且反爬较严，本工具仅返回示例占位数据。
真实接入需要授权 API 或自行实现登录+签名+反爬流程。
"""

from __future__ import annotations

from langchain_core.tools import tool


@tool
def get_xiaohongshu_posts(query: str, limit: int = 3) -> str:
    """查看与某个关键词相关的小红书推文（返回的是 mock 示例数据，非真实抓取）。

    Args:
        query: 搜索关键词或推文标题，例如 "原神 胡桃 配队"。
        limit: 返回条数，默认 3。
    """
    samples = [
        ("琉璃灯下的旅行者", "胡桃 0 命攻略 & 配队思路", 12345),
        ("提瓦特小记者", f"关于「{query}」的版本前瞻整理", 8421),
        ("圣遗物玄学",   "刚出的乐园四件套词条解读", 5102),
        ("旅行者の日常", "本周深渊配队 & 打法分享",   3870),
        ("七天神像",     "新角色培养优先级排雷",       2410),
    ]
    n = max(1, min(int(limit or 3), len(samples)))
    lines = [f"[mock] 与「{query}」相关的小红书推文 (示例 {n} 条):"]
    for i, (author, title, likes) in enumerate(samples[:n], 1):
        lines.append(f"{i}. {author} · {title} · 点赞 {likes}")
    lines.append("（说明：小红书未提供公开 API，本工具仅返回占位示例数据。）")
    return "\n".join(lines)
