"""ReAct-style agent graph：LLM + 工具调用循环 + 纳西妲人设 RAG。"""

from langgraph.prebuilt import create_react_agent

from . import config
from .llm import get_llm
from .persona import make_prompt_fn
from .tools import ALL_TOOLS


def build_graph(checkpointer):
    """构造 ReAct agent，自动处理 tool-call 循环。

    prompt 是每轮动态生成的 callable：拿最后一条 HumanMessage 检索纳西妲台词，
    拼进 SystemMessage 后前置。retriever 在闭包内单例，模型只加载一次。
    """
    prompt_fn = make_prompt_fn(
        persona_dir=config.PERSONA_DIR,
        model_name=config.EMBEDDING_MODEL,
        top_k=config.RETRIEVAL_TOP_K,
        min_score=config.RETRIEVAL_MIN_SCORE,
    )
    return create_react_agent(
        get_llm(),
        tools=ALL_TOOLS,
        checkpointer=checkpointer,
        prompt=prompt_fn,
    )
