"""中国城市天气查询工具（基于 wttr.in，免 key）。"""

from __future__ import annotations

import json
import urllib.parse
import urllib.request

from langchain_core.tools import tool


@tool
def get_china_weather(city: str) -> str:
    """查询中国某个城市的实时天气。

    Args:
        city: 中文城市名，例如 "北京"、"上海"、"杭州"、"成都"。
    """
    try:
        url = f"https://wttr.in/{urllib.parse.quote(city)}?format=j1&lang=zh"
        req = urllib.request.Request(url, headers={"User-Agent": "curl/7.0"})
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except Exception as exc:
        return f"查询天气失败：{exc}"

    try:
        cur = data["current_condition"][0]
        area_entry = (data.get("nearest_area") or [{}])[0]
        area_name = (area_entry.get("areaName") or [{}])[0].get("value", city)
        desc_zh = (cur.get("lang_zh") or [{}])[0].get("value") or (
            (cur.get("weatherDesc") or [{}])[0].get("value", "")
        )
        return (
            f"{area_name} 当前天气：{desc_zh}，"
            f"气温 {cur['temp_C']}°C（体感 {cur['FeelsLikeC']}°C），"
            f"湿度 {cur['humidity']}%，风速 {cur['windspeedKmph']} km/h。"
        )
    except (KeyError, IndexError, TypeError) as exc:
        return f"解析天气数据失败：{exc}"
