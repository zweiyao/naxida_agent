"""纳西妲人设 + 台词检索。"""

from .prompt import build_nahida_system_prompt, make_prompt_fn, warmup
from .retriever import SentenceTransformerRetriever

__all__ = [
    "build_nahida_system_prompt",
    "make_prompt_fn",
    "warmup",
    "SentenceTransformerRetriever",
]
