"""台词语义检索器：sentence-transformers + numpy 余弦。

79 条量级用不上 FAISS，直接 numpy 点积。
首次构建时把 embedding 存到 npz，之后启动直接 load。
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np


class SentenceTransformerRetriever:
    """按 `text` 语义相似度返回 top-K 条 doc。

    docs: [{"category": str, "text": str}, ...]
    """

    def __init__(
        self,
        docs: list[dict],
        model_name: str = "BAAI/bge-small-zh-v1.5",
        cache_path: str | Path | None = None,
    ):
        self.docs = docs
        self.model_name = model_name
        self.cache_path = Path(cache_path) if cache_path else None
        self._model = None  # 延迟加载
        self._doc_vecs = self._load_or_build_embeddings()

    def _get_model(self):
        if self._model is None:
            self._model = self._load_model()
        return self._model

    def _load_model(self):
        """优先离线加载：bge-small-zh 没有 adapter/processor 配置文件，
        联网时 sentence-transformers 会为每个不存在的文件重试 5 次，
        单机可卡住 60-90 秒。

        HF_HUB_OFFLINE 必须在 huggingface_hub 被 import 之前设置——
        它在模块级读到常量里，之后改 env 无效。
        所以这里先 setdefault 再 import。
        缓存缺失时（首次运行）自动退回联网下载。
        """
        import importlib
        import os

        prev_offline = os.environ.get("HF_HUB_OFFLINE")
        os.environ["HF_HUB_OFFLINE"] = "1"
        try:
            from sentence_transformers import SentenceTransformer
            return SentenceTransformer(self.model_name)
        except Exception:
            # 缓存缺失 —— 恢复 env、reimport hf 相关模块、再联网加载
            if prev_offline is None:
                os.environ.pop("HF_HUB_OFFLINE", None)
            else:
                os.environ["HF_HUB_OFFLINE"] = prev_offline
            for mod in list(os.sys.modules):
                if mod == "huggingface_hub" or mod.startswith("huggingface_hub."):
                    del os.sys.modules[mod]
            from sentence_transformers import SentenceTransformer  # 重新走一遍
            return SentenceTransformer(self.model_name)

    def _encode(self, texts: Iterable[str]) -> np.ndarray:
        vecs = self._get_model().encode(
            list(texts),
            normalize_embeddings=True,  # 直接归一化，后面用点积即余弦
            show_progress_bar=False,
        )
        return np.asarray(vecs, dtype=np.float32)

    def _load_or_build_embeddings(self) -> np.ndarray:
        n = len(self.docs)
        if self.cache_path and self.cache_path.exists():
            try:
                data = np.load(self.cache_path)
                if data["texts"].shape[0] == n and list(data["texts"]) == [
                    d["text"] for d in self.docs
                ]:
                    return data["vecs"].astype(np.float32)
            except Exception:
                pass  # cache 损坏就重建

        vecs = self._encode(d["text"] for d in self.docs)
        if self.cache_path:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(
                self.cache_path,
                vecs=vecs,
                texts=np.array([d["text"] for d in self.docs]),
            )
        return vecs

    def ensure_ready(self) -> None:
        """预加载模型，用于 CLI 冷启动后台预热，避免首次查询卡顿。"""
        self._get_model()

    def top_k(
        self, query: str, k: int = 5, min_score: float = 0.0
    ) -> list[dict]:
        """返回 top-K 条 doc；分数低于 min_score 的过滤掉，可能返回少于 K 条。"""
        if not query or not query.strip():
            return []
        qv = self._encode([query])[0]  # (dim,)
        sims = self._doc_vecs @ qv  # (n,)
        k = min(k, len(self.docs))
        idx = np.argpartition(-sims, k - 1)[:k]
        idx = idx[np.argsort(-sims[idx])]
        hits = [
            {**self.docs[i], "score": float(sims[i])}
            for i in idx
        ]
        if min_score > 0:
            hits = [h for h in hits if h["score"] >= min_score]
        return hits
