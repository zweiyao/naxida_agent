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
            from sentence_transformers import SentenceTransformer  # 延迟 import
            self._model = SentenceTransformer(self.model_name)
        return self._model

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

    def top_k(self, query: str, k: int = 5) -> list[dict]:
        if not query or not query.strip():
            return []
        qv = self._encode([query])[0]  # (dim,)
        sims = self._doc_vecs @ qv  # (n,)
        k = min(k, len(self.docs))
        idx = np.argpartition(-sims, k - 1)[:k]
        idx = idx[np.argsort(-sims[idx])]
        return [
            {**self.docs[i], "score": float(sims[i])}
            for i in idx
        ]
