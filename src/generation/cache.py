"""模块二 5.2.3 · 语义缓存。

对应方案"实现语义缓存：相同或高度相似的问题直接返回缓存答案（Embedding
相似度匹配），节省计算与时间"。

设计要点：

1. **语义匹配而非字符串匹配** —— 用问题的 Embedding 做余弦相似度比较，
   因此"这篇论文用了什么数据集？"与"该文章的数据集是什么"可以命中同一条缓存。
2. **阈值可调** —— 阈值越高越保守（只命中几乎相同的问法），越低越激进
   （可能返回不完全对口的答案）。默认 0.92，实验中可对比不同阈值的效果。
3. **限定知识库版本** —— 缓存条目记录索引指纹，知识库更新后旧答案自动失效，
   避免"新文档已入库但缓存仍在答旧内容"。
4. **有界 LRU** —— 超过容量按最近最少使用淘汰，避免内存无界增长。
"""

from __future__ import annotations

import hashlib
import json
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.models import Citation, RetrievalResult
from src.retrieval.embeddings import Embedder
from src.retrieval.vector_store import normalize_vectors
from src.text_utils import best_effort_write


@dataclass
class CacheEntry:
    """一条缓存记录。"""

    key: str
    query: str
    answer: str
    citations: List[Dict[str, Any]] = field(default_factory=list)
    retrieval: Optional[Dict[str, Any]] = None
    index_fingerprint: str = ""
    created_at: float = field(default_factory=time.time)
    hits: int = 0
    similarity: float = 1.0

    @property
    def age_seconds(self) -> float:
        return time.time() - self.created_at

    def to_dict(self) -> Dict[str, Any]:
        return {
            "key": self.key,
            "query": self.query,
            "answer": self.answer,
            "citations": self.citations,
            "retrieval": self.retrieval,
            "index_fingerprint": self.index_fingerprint,
            "created_at": self.created_at,
            "hits": self.hits,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CacheEntry":
        return cls(
            key=data["key"],
            query=data.get("query", ""),
            answer=data.get("answer", ""),
            citations=list(data.get("citations") or []),
            retrieval=data.get("retrieval"),
            index_fingerprint=data.get("index_fingerprint", ""),
            created_at=float(data.get("created_at") or time.time()),
            hits=int(data.get("hits") or 0),
        )


def calibrated_threshold(embedder: Embedder, requested: float = 0.92) -> float:
    """按 Embedding 类型校准缓存阈值。

    固定阈值并不通用：不同模型的相似度分布差异很大。语义模型（bge 等）
    对同义改写给出 0.9+ 的相似度，阈值取 0.92 合理；而非语义的哈希特征
    向量即使问法几乎一致也可能只有 0.8 左右，沿用 0.92 会导致缓存永不命中。
    """
    if getattr(embedder, "is_semantic", True):
        return requested
    return min(requested, 0.72)


class SemanticCache:
    """基于 Embedding 相似度的问题级语义缓存。"""

    def __init__(
        self,
        embedder: Embedder,
        *,
        threshold: float = 0.92,
        capacity: int = 1000,
        ttl_seconds: Optional[float] = None,
        index_fingerprint: str = "",
        path: Optional[str | Path] = None,
        enabled: bool = True,
    ) -> None:
        self.embedder = embedder
        self.threshold = calibrated_threshold(embedder, threshold)
        self.capacity = capacity
        self.ttl = ttl_seconds
        self.index_fingerprint = index_fingerprint
        self.path = Path(path) if path else None
        self.enabled = enabled

        self._entries: "OrderedDict[str, CacheEntry]" = OrderedDict()
        self._vectors: Dict[str, np.ndarray] = {}
        self._hits = 0
        self._misses = 0
        if self.path and self.path.exists():
            self.load()

    # ------------------------------------------------------------------ #
    # 读写
    # ------------------------------------------------------------------ #
    @staticmethod
    def make_key(query: str) -> str:
        return hashlib.sha1(query.strip().encode("utf-8")).hexdigest()[:20]

    def get(self, query: str) -> Optional[CacheEntry]:
        """按语义相似度查找缓存。命中则更新 LRU 顺序与命中计数。"""
        if not self.enabled or not self._entries:
            return None

        query_vector = normalize_vectors(self.embedder.encode_one(query))[0]
        best_key: Optional[str] = None
        best_similarity = -1.0
        for key, vector in self._vectors.items():
            similarity = float(np.dot(vector, query_vector))
            if similarity > best_similarity:
                best_similarity, best_key = similarity, key

        if best_key is None or best_similarity < self.threshold:
            self._misses += 1
            return None

        entry = self._entries.get(best_key)
        if entry is None:
            self._misses += 1
            return None

        # 知识库已变更 → 缓存失效
        if self.index_fingerprint and entry.index_fingerprint != self.index_fingerprint:
            self._drop(best_key)
            self._misses += 1
            return None

        if self.ttl is not None and entry.age_seconds > self.ttl:
            self._drop(best_key)
            self._misses += 1
            return None

        entry.hits += 1
        entry.similarity = best_similarity
        self._entries.move_to_end(best_key)          # LRU：最近使用排到最后
        self._hits += 1
        return entry

    def put(
        self,
        query: str,
        answer: str,
        *,
        citations: Sequence[Any] = (),
        retrieval: Optional[RetrievalResult] = None,
    ) -> CacheEntry:
        """写入缓存。空答案不缓存（避免把失败结果记成答案）。"""
        if not self.enabled or not answer.strip():
            return CacheEntry(key="", query=query, answer="")

        key = self.make_key(query)
        entry = CacheEntry(
            key=key,
            query=query,
            answer=answer,
            citations=[
                c.to_dict() if hasattr(c, "to_dict") else dict(c) for c in citations
            ],
            retrieval=retrieval.to_dict() if retrieval else None,
            index_fingerprint=self.index_fingerprint,
        )
        self._entries[key] = entry
        self._entries.move_to_end(key)
        self._vectors[key] = normalize_vectors(self.embedder.encode_one(query))[0]

        while len(self._entries) > self.capacity:
            oldest, _ = self._entries.popitem(last=False)
            self._vectors.pop(oldest, None)

        self.save()
        return entry

    def _drop(self, key: str) -> None:
        self._entries.pop(key, None)
        self._vectors.pop(key, None)

    # ------------------------------------------------------------------ #
    # 维护
    # ------------------------------------------------------------------ #
    def invalidate(self, *, index_fingerprint: Optional[str] = None) -> int:
        """清空缓存，或在知识库指纹变化时清空。返回清除条数。"""
        if index_fingerprint is not None and index_fingerprint == self.index_fingerprint:
            return 0
        removed = len(self._entries)
        self._entries.clear()
        self._vectors.clear()
        if index_fingerprint is not None:
            self.index_fingerprint = index_fingerprint
        self.save()
        return removed

    def clear(self) -> None:
        self._entries.clear()
        self._vectors.clear()
        self._hits = self._misses = 0
        self.save()

    @property
    def stats(self) -> Dict[str, Any]:
        total = self._hits + self._misses
        return {
            "enabled": self.enabled,
            "entries": len(self._entries),
            "capacity": self.capacity,
            "threshold": self.threshold,
            "hits": self._hits,
            "misses": self._misses,
            "hit_rate": round(self._hits / total, 4) if total else 0.0,
            "top_entry_hits": max((e.hits for e in self._entries.values()), default=0),
        }

    def entries(self) -> List[CacheEntry]:
        return list(self._entries.values())

    # ------------------------------------------------------------------ #
    # 持久化
    # ------------------------------------------------------------------ #
    def save(self) -> None:
        """持久化缓存：**尽力而为**（只读挂载/磁盘满时不抛异常）。

        缓存是纯优化 —— 写不进去只影响下次启动的命中率，不该打断当前问答。
        """
        if not self.path:
            return
        payload = {
            "index_fingerprint": self.index_fingerprint,
            "threshold": self.threshold,
            "entries": [e.to_dict() for e in self._entries.values()],
        }
        best_effort_write(self.path, json.dumps(payload, ensure_ascii=False, indent=2),
                          label="语义缓存")

    def load(self) -> None:
        if not self.path or not self.path.exists():
            return
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
        except Exception:
            return
        self._entries.clear()
        self._vectors.clear()
        for item in payload.get("entries", []):
            entry = CacheEntry.from_dict(item)
            self._entries[entry.key] = entry
            # 重新编码问题（向量不入盘，避免跨模型版本不可用）
            self._vectors[entry.key] = normalize_vectors(
                self.embedder.encode_one(entry.query)
            )[0]


def index_fingerprint(chunk_ids: Sequence[str]) -> str:
    """由索引中的 chunk_id 集合生成指纹，用于让缓存随知识库变化而失效。"""
    digest = hashlib.sha1("\u0001".join(sorted(chunk_ids)).encode("utf-8"))
    return digest.hexdigest()[:16]
