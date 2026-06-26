"""Smoke test：用 mock LLM + 内存 checkpointer 验证图行为，不打真实 API。"""

from unittest.mock import patch

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.checkpoint.memory import MemorySaver

from naxida_agent.graph import build_graph


class FakeLLM:
    def __init__(self):
        self.calls = []

    def invoke(self, messages):
        self.calls.append(list(messages))
        return AIMessage(content=f"echo:{messages[-1].content}")


def _build_with_fake():
    fake = FakeLLM()
    checkpointer = MemorySaver()
    with patch("naxida_agent.graph.get_llm", return_value=fake):
        graph = build_graph(checkpointer)
    return graph, fake


def test_graph_compiles():
    graph, _ = _build_with_fake()
    assert graph is not None


def test_multi_turn_accumulates_history():
    graph, fake = _build_with_fake()
    cfg = {"configurable": {"thread_id": "t1"}}

    with patch("naxida_agent.graph.get_llm", return_value=fake):
        r1 = graph.invoke(
            {"messages": [SystemMessage(content="sys"), HumanMessage(content="你好")]},
            cfg,
        )
        r2 = graph.invoke(
            {"messages": [HumanMessage(content="再来一句")]},
            cfg,
        )

    # 第一轮：system + human1 + ai1 = 3
    # 第二轮：再加 human2 + ai2 = 5
    assert len(r2["messages"]) == 5
    assert isinstance(r2["messages"][0], SystemMessage)
    assert [type(m).__name__ for m in r2["messages"]] == [
        "SystemMessage",
        "HumanMessage",
        "AIMessage",
        "HumanMessage",
        "AIMessage",
    ]
    # 第二轮调用 LLM 时，传入的 prompt 应包含完整历史（4 条：sys + h1 + ai1 + h2）
    assert len(fake.calls[1]) == 4
    assert fake.calls[1][-1].content == "再来一句"


def test_threads_are_isolated():
    graph, fake = _build_with_fake()
    cfg_a = {"configurable": {"thread_id": "A"}}
    cfg_b = {"configurable": {"thread_id": "B"}}

    with patch("naxida_agent.graph.get_llm", return_value=fake):
        graph.invoke({"messages": [HumanMessage(content="在 A 里")]}, cfg_a)
        rb = graph.invoke({"messages": [HumanMessage(content="在 B 里")]}, cfg_b)

    # B 线程不应看到 A 线程的消息：只有 human + ai
    assert len(rb["messages"]) == 2
    assert rb["messages"][0].content == "在 B 里"
