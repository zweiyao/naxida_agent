"""ReAct-style agent graph：LLM + 工具调用循环。"""

from langgraph.prebuilt import create_react_agent

from . import config
from .llm import get_llm
from .tools import ALL_TOOLS


def build_graph(checkpointer):
    """构造 ReAct agent，自动处理 tool-call 循环。

    返回的 graph 仍然是 messages 风格的 state，与原来的 CLI / checkpointer 兼容。
    """
    return create_react_agent(
        get_llm(),
        tools=ALL_TOOLS,
        checkpointer=checkpointer,
        prompt=config.SYSTEM_PROMPT,
    )
