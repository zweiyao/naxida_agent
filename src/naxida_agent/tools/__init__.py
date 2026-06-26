"""Naxida agent 可调用的工具集合。"""

from .genshin import list_genshin_characters, save_genshin_character
from .weather import get_china_weather
from .xiaohongshu import get_xiaohongshu_posts

ALL_TOOLS = [
    get_china_weather,
    get_xiaohongshu_posts,
    save_genshin_character,
    list_genshin_characters,
]

__all__ = [
    "ALL_TOOLS",
    "get_china_weather",
    "get_xiaohongshu_posts",
    "save_genshin_character",
    "list_genshin_characters",
]
