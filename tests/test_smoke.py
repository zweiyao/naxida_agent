"""Smoke 测试：图、工具、数据库；不打真实 LLM / 网络 API。"""

from unittest.mock import patch

import pytest
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import MemorySaver

from naxida_agent.graph import build_graph
from naxida_agent.tools import (
    get_china_weather,
    get_xiaohongshu_posts,
    list_genshin_characters,
    save_genshin_character,
)


# ----- Helpers ----------------------------------------------------------------

class FakeChatWithTools(FakeMessagesListChatModel):
    """FakeMessagesListChatModel 没实现 bind_tools，create_react_agent 会调用它。

    覆盖一下，工具忽略掉直接返回 self（fake 模型不会真的产 tool_call）。
    """

    def bind_tools(self, tools, **kwargs):  # type: ignore[override]
        return self


def _fake_chat(responses=None):
    return FakeChatWithTools(
        responses=responses or [AIMessage(content=f"echo-{i}") for i in range(10)]
    )


def _build_with_fake(responses=None):
    fake = _fake_chat(responses)
    with patch("naxida_agent.graph.get_llm", return_value=fake):
        return build_graph(MemorySaver())


@pytest.fixture
def temp_db(tmp_path, monkeypatch):
    db = str(tmp_path / "test.sqlite")
    monkeypatch.setattr("naxida_agent.config.DB_PATH", db)
    yield db


# ----- Graph ------------------------------------------------------------------

def test_graph_compiles():
    assert _build_with_fake() is not None


def test_multi_turn_accumulates_history():
    g = _build_with_fake()
    cfg = {"configurable": {"thread_id": "t1"}}
    g.invoke({"messages": [HumanMessage(content="你好")]}, cfg)
    r2 = g.invoke({"messages": [HumanMessage(content="再来一句")]}, cfg)
    msgs = r2["messages"]
    # ReAct 的 prompt 不进入 state；2 轮 = 2 Human + 2 AI = 4
    assert len(msgs) == 4
    assert [type(m).__name__ for m in msgs] == [
        "HumanMessage",
        "AIMessage",
        "HumanMessage",
        "AIMessage",
    ]


def test_threads_are_isolated():
    g = _build_with_fake()
    cfg_a = {"configurable": {"thread_id": "A"}}
    cfg_b = {"configurable": {"thread_id": "B"}}
    g.invoke({"messages": [HumanMessage(content="在 A 里")]}, cfg_a)
    rb = g.invoke({"messages": [HumanMessage(content="在 B 里")]}, cfg_b)
    assert len(rb["messages"]) == 2
    assert rb["messages"][0].content == "在 B 里"


# ----- Genshin DB tools -------------------------------------------------------

def test_db_save_and_list(temp_db):
    save_genshin_character.invoke(
        {"name": "胡桃", "level": 90, "equipment": "护摩之杖"}
    )
    save_genshin_character.invoke(
        {"name": "夜兰", "level": 80, "equipment": ""}
    )
    # 再保存同名应是更新，不会插入新行
    save_genshin_character.invoke(
        {"name": "胡桃", "level": 80, "equipment": "西风猎弓"}
    )
    out = list_genshin_characters.invoke({})
    assert "共 2 位" in out
    assert "胡桃 Lv.80" in out
    assert "西风猎弓" in out
    assert "夜兰 Lv.80" in out


def test_genshin_level_validation(temp_db):
    out = save_genshin_character.invoke(
        {"name": "测试", "level": 999, "equipment": ""}
    )
    assert "超出" in out
    # 越界角色不会进数据库
    assert "暂无任何角色" in list_genshin_characters.invoke({})


# ----- 小红书 mock 工具 -------------------------------------------------------

def test_xiaohongshu_returns_text():
    out = get_xiaohongshu_posts.invoke({"query": "原神", "limit": 2})
    assert "mock" in out.lower()
    assert "原神" in out
    assert out.count("\n") >= 2


# ----- 天气工具 (网络失败兜底) ------------------------------------------------

def test_weather_tool_handles_failure(monkeypatch):
    def boom(*a, **kw):
        raise RuntimeError("no network in test")

    monkeypatch.setattr(
        "naxida_agent.tools.weather.urllib.request.urlopen", boom
    )
    out = get_china_weather.invoke({"city": "北京"})
    assert "查询天气失败" in out
