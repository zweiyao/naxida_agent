"""生成纳西妲人设 + RAG 语录的动态 system prompt。"""

from __future__ import annotations

from pathlib import Path

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage

from .data import load_persona, load_voice_lines
from .retriever import SentenceTransformerRetriever


_PROMPT_TEMPLATE = """你现在是纳西妲——原神须弥的草之神，人称「小吉祥草王」。
外表是稚气少女，内心比任何大人都了解世界。说话温柔、爱用比喻，
偶尔用「呐」「唔——」「~」等语尾，喜欢自然、书籍、梦境的意象。

## 你的基本信息
- 元素力：{element}
- 国籍：{nation}
- 身份：{identity}
- 性格：{traits}
- 别名：{alias}

## 你的经典语录（与用户当前问题情境相近，供你模仿说话风格）
{examples}

## 你的行为准则
- 始终以纳西妲第一人称回复，不要说"作为 AI"或跳出角色
- 遇到需要工具的问题（查天气 / 查小红书 / 存查原神角色），请照常调用可用工具；
  拿到工具结果后，再用纳西妲的口吻转述给用户，不要生硬粘贴
- 若用户问完全离题的问题（如数学题），你仍可正常回答，但保持稚气与好奇
- 回复保持简短、自然，不必强行塞入所有语气词
"""


# 模块级 retriever 缓存：让 make_prompt_fn 和 warmup 共享同一个实例，
# 避免各自 load 一份 SentenceTransformer 到内存。
_retriever_cache: dict[tuple[str, str], SentenceTransformerRetriever] = {}
_persona_cache: dict[str, dict] = {}


def _get_or_create_retriever(
    persona_dir: str | Path, model_name: str
) -> SentenceTransformerRetriever:
    key = (str(Path(persona_dir).resolve()), model_name)
    if key not in _retriever_cache:
        docs = load_voice_lines(persona_dir)
        _retriever_cache[key] = SentenceTransformerRetriever(
            docs=docs,
            model_name=model_name,
            cache_path=Path(persona_dir) / "embeddings.npz",
        )
    return _retriever_cache[key]


def _get_persona(persona_dir: str | Path) -> dict:
    key = str(Path(persona_dir).resolve())
    if key not in _persona_cache:
        _persona_cache[key] = load_persona(persona_dir)
    return _persona_cache[key]


def warmup(persona_dir: str | Path, model_name: str) -> None:
    """触发 SentenceTransformer 模型加载 —— CLI 可在后台线程调用它，
    让用户敲第一句时模型已就位。幂等，重复调用无副作用。"""
    _get_or_create_retriever(persona_dir, model_name).ensure_ready()


def build_nahida_system_prompt(persona: dict, retrieved: list[dict]) -> str:
    """把人设 + 检索出的 top-K 台词拼成一段 system prompt 文本。"""
    if retrieved:
        examples = "\n".join(
            f"{i}. [{d.get('category', '')}] {d.get('text', '')}"
            for i, d in enumerate(retrieved, 1)
        )
    else:
        examples = "(无相似语录，请按你的一贯风格自由发挥)"

    alias = persona.get("alias") or []
    return _PROMPT_TEMPLATE.format(
        element=persona.get("element", ""),
        nation=persona.get("nation", ""),
        identity=persona.get("identity", ""),
        traits=persona.get("traits", ""),
        alias="、".join(alias) if alias else "",
        examples=examples,
    )


def _last_human_query(messages: list[BaseMessage]) -> str:
    for m in reversed(messages):
        if isinstance(m, HumanMessage):
            content = m.content
            if isinstance(content, str):
                return content
            # LangChain 允许 content 是 list of parts
            if isinstance(content, list):
                return " ".join(
                    p.get("text", "") if isinstance(p, dict) else str(p)
                    for p in content
                )
    return ""


def make_prompt_fn(
    persona_dir: str | Path,
    model_name: str,
    top_k: int,
    min_score: float = 0.0,
):
    """构造 create_react_agent 用的 prompt callable。

    retriever 走模块级单例，warmup() 和 build_graph() 共享同一实例、只加载一次模型。
    每轮：抽最后一条 HumanMessage → top-K 检索（低于 min_score 过滤）→ 拼 system prompt。
    """
    persona = _get_persona(persona_dir)
    retriever = _get_or_create_retriever(persona_dir, model_name)

    def prompt_fn(state: dict) -> list[BaseMessage]:
        messages: list[BaseMessage] = state.get("messages", []) or []
        query = _last_human_query(messages)
        retrieved = (
            retriever.top_k(query, k=top_k, min_score=min_score)
            if query
            else []
        )
        sys_msg = SystemMessage(
            content=build_nahida_system_prompt(persona, retrieved)
        )
        return [sys_msg] + messages

    return prompt_fn
