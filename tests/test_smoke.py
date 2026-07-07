"""Smoke 测试：图、工具、数据库；不打真实 LLM / 网络 API。"""

from unittest.mock import patch

import numpy as np
import pytest
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.checkpoint.memory import MemorySaver

from naxida_agent.graph import build_graph
from naxida_agent.persona.prompt import build_nahida_system_prompt
from naxida_agent.persona.retriever import SentenceTransformerRetriever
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


def _fake_prompt_fn():
    """graph.build_graph 里 make_prompt_fn 需要拉模型，测试里换成透传。"""
    def _fn(state):
        msgs = state.get("messages", []) or []
        return [SystemMessage(content="[test-persona]")] + msgs
    return _fn


def _build_with_fake(responses=None):
    fake = _fake_chat(responses)
    with patch("naxida_agent.graph.get_llm", return_value=fake), patch(
        "naxida_agent.graph.make_prompt_fn",
        return_value=_fake_prompt_fn(),
    ):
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


# ----- 纳西妲人设 / RAG -------------------------------------------------------

class _StubEmbedder:
    """按关键词映射到固定向量的假 embedder，避开真实模型下载。

    每个 text 里包含哪些关键 token，就在对应维度置 1。
    """

    KEYS = ["雨", "笑话", "梦", "天气", "生日"]

    def encode(self, texts, normalize_embeddings=True, show_progress_bar=False):
        vecs = np.zeros((len(texts), len(self.KEYS)), dtype=np.float32)
        for i, t in enumerate(texts):
            for j, k in enumerate(self.KEYS):
                if k in t:
                    vecs[i, j] = 1.0
        if normalize_embeddings:
            norms = np.linalg.norm(vecs, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            vecs = vecs / norms
        return vecs


def test_retriever_top_k(tmp_path):
    docs = [
        {"category": "雨", "text": "下雨啦，快避雨"},
        {"category": "笑话", "text": "赛诺讲的笑话真深奥"},
        {"category": "梦", "text": "孩子们的梦有很多颜色"},
        {"category": "生日", "text": "祝你生日快乐"},
    ]
    with patch(
        "naxida_agent.persona.retriever.SentenceTransformerRetriever._get_model",
        return_value=_StubEmbedder(),
    ):
        r = SentenceTransformerRetriever(
            docs=docs,
            model_name="stub",
            cache_path=tmp_path / "emb.npz",
        )
        hits = r.top_k("赛诺讲的笑话怎么这么难懂", k=2)

    assert len(hits) == 2
    assert hits[0]["category"] == "笑话"
    assert hits[0]["score"] > hits[1]["score"]
    # 命中缓存文件
    assert (tmp_path / "emb.npz").exists()


def test_prompt_builder_contains_persona_and_examples():
    persona = {
        "element": "草元素",
        "nation": "须弥",
        "identity": "草之神",
        "traits": "宁静、明智",
        "alias": ["小吉祥草王"],
    }
    retrieved = [
        {"category": "初次见面", "text": "初次见面，我叫纳西妲"},
        {"category": "闲聊", "text": "要不要我带你去转转"},
    ]
    out = build_nahida_system_prompt(persona, retrieved)
    assert "纳西妲" in out
    assert "小吉祥草王" in out
    assert "初次见面，我叫纳西妲" in out
    assert "要不要我带你去转转" in out

    # 无检索时也不炸
    empty = build_nahida_system_prompt(persona, [])
    assert "无相似语录" in empty


def test_graph_still_uses_persona_prompt():
    """确认 build_graph 通过 make_prompt_fn 生成 prompt（即使被 mock）。"""
    with patch(
        "naxida_agent.graph.make_prompt_fn",
        return_value=_fake_prompt_fn(),
    ) as m, patch("naxida_agent.graph.get_llm", return_value=_fake_chat()):
        build_graph(MemorySaver())
    m.assert_called_once()


# ----- 天气工具 (网络失败兜底) ------------------------------------------------

def test_weather_tool_handles_failure(monkeypatch):
    def boom(*a, **kw):
        raise RuntimeError("no network in test")

    monkeypatch.setattr(
        "naxida_agent.tools.weather.urllib.request.urlopen", boom
    )
    out = get_china_weather.invoke({"city": "北京"})
    assert "查询天气失败" in out
