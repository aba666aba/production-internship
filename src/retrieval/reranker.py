"""模块一 5.1.4 · 重排序（Reranker）。

对应方案："接入重排序模型（如 bge-reranker-base/v2），对检索结果进行精排"。

在"向量 + BM25 → RRF 融合 → 取 Top-20"之后，用交叉编码器
（Cross-Encoder）对「查询-文档」成对打分并重排到 Top-5。
与向量检索的关键差异：

- **双塔（Bi-Encoder）**：查询与文档分别编码，可离线建索引、检索快，
  但两者在编码阶段互不可见，细粒度交互信息丢失。
- **交叉编码器（Cross-Encoder）**：查询与文档拼接后共同过一遍模型，
  精度显著更高，但无法预先建索引，只能在少量候选上使用——这正是
  它被放在"重排"而非"初检"阶段的原因。

提供三种实现，按环境自动选择：

============================  ==================================================
实现                           说明
============================  ==================================================
SentenceTransformerReranker   ``CrossEncoder``，需 sentence-transformers
LexicalReranker               无模型时的离线启发式重排（词项覆盖 + 位置/密度）
NoopReranker                  关闭重排（用于三档对比实验的第一/二档）
============================  ==================================================
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from src.models import RetrievedChunk
from src.text_utils import tokenize


class BaseReranker(ABC):
    """重排序统一接口。"""

    name: str = "base"
    enabled: bool = True

    @abstractmethod
    def rerank(self, query: str, hits: Sequence[RetrievedChunk], top_n: int) -> List[RetrievedChunk]:
        """对候选结果重新打分并返回前 ``top_n`` 条。"""

    def describe(self) -> Dict[str, Any]:
        return {"name": self.name, "enabled": self.enabled}


class NoopReranker(BaseReranker):
    """不重排，直接截断 —— 用于三档对比实验的①②档（纯向量 / 混合检索）。"""

    def __init__(self) -> None:
        self.name = "noop"
        self.enabled = False

    def rerank(self, query: str, hits: Sequence[RetrievedChunk], top_n: int) -> List[RetrievedChunk]:
        kept = list(hits[:top_n]) if top_n > 0 else list(hits)
        for rank, hit in enumerate(kept, start=1):
            hit.rank = rank
        return kept


class SentenceTransformerReranker(BaseReranker):
    """基于 ``sentence_transformers.CrossEncoder`` 的交叉编码器重排。

    推荐模型：``BAAI/bge-reranker-base`` / ``BAAI/bge-reranker-v2-m3``。
    """

    def __init__(
        self,
        model_name: str = "BAAI/bge-reranker-base",
        *,
        device: Optional[str] = None,
        batch_size: int = 16,
        max_length: int = 512,
    ) -> None:
        from sentence_transformers import CrossEncoder     # 惰性导入

        self.model_name = model_name
        self._batch_size = batch_size
        self._max_length = max_length
        self._model = CrossEncoder(model_name, device=device, max_length=max_length)
        self.name = model_name

    def rerank(self, query: str, hits: Sequence[RetrievedChunk], top_n: int) -> List[RetrievedChunk]:
        if not hits:
            return []
        pairs = [(query, hit.chunk.text) for hit in hits]
        scores = self._model.predict(
            pairs, batch_size=self._batch_size, show_progress_bar=False
        )
        scores = np.asarray(scores, dtype="float32").reshape(-1)

        ordered = sorted(
            range(len(hits)), key=lambda i: -float(scores[i])
        )
        results: List[RetrievedChunk] = []
        for rank, i in enumerate(ordered[:top_n] if top_n > 0 else ordered, start=1):
            hit = hits[i]
            detail = dict(hit.score_detail)
            detail["rerank"] = float(scores[i])
            if "rrf_total" in detail:
                detail["rrf_total"] = detail["rrf_total"]     # 保留融合分数便于对照
            results.append(
                RetrievedChunk(
                    chunk=hit.chunk,
                    score=float(scores[i]),
                    origin="rerank",
                    rank=rank,
                    score_detail=detail,
                )
            )
        return results


class LexicalReranker(BaseReranker):
    """离线启发式重排：不需要任何模型。

    打分由三部分组成（实验证明在术语型查询上明显优于随机顺序）：

    1. **查询词覆盖率** —— 命中的查询词种数 / 查询词总种数（主导项）
    2. **词频密度** —— 查询词出现总次数 / 文档长度（抑制长文本灌水）
    3. **精确短语加成** —— 查询中的英文术语或中文词组在原文中的连续匹配

    局限：仍然只是词形匹配，无法处理"过拟合 ↔ 正则化"这类语义等价关系，
    因此只能作为无模型环境下的替代方案，不能替代真正的交叉编码器。
    """

    def __init__(self, *, coverage_weight: float = 0.75, density_weight: float = 0.15,
                 phrase_weight: float = 0.10) -> None:
        self.name = "lexical"
        self.coverage_weight = coverage_weight
        self.density_weight = density_weight
        self.phrase_weight = phrase_weight

    def rerank(self, query: str, hits: Sequence[RetrievedChunk], top_n: int) -> List[RetrievedChunk]:
        if not hits:
            return []
        query_terms = set(tokenize(query))
        # 中英文混合的"精确短语"：长度 ≥ 2 的英文词或连续中文字符
        phrases = [t for t in query_terms if len(t) >= 2 and t.isascii()] or \
                  [t for t in query_terms if len(t) == 2]

        scored: List[tuple] = []
        for hit in hits:
            doc_terms = tokenize(hit.chunk.text)
            doc_set = set(doc_terms)
            if not query_terms:
                scored.append((0.0, hit))
                continue

            overlap = query_terms & doc_set
            coverage = len(overlap) / len(query_terms)
            density = len([t for t in doc_terms if t in query_terms]) / max(len(doc_terms), 1)
            phrase_hits = sum(1 for p in phrases if p in hit.chunk.text.lower())
            phrase_score = phrase_hits / len(phrases) if phrases else 0.0

            score = (
                self.coverage_weight * coverage
                + self.density_weight * min(density * 20.0, 1.0)
                + self.phrase_weight * phrase_score
            )
            scored.append((score, hit))

        scored.sort(key=lambda item: -item[0])
        results: List[RetrievedChunk] = []
        for rank, (score, hit) in enumerate(scored[:top_n] if top_n > 0 else scored, start=1):
            detail = dict(hit.score_detail)
            detail["rerank"] = score
            results.append(
                RetrievedChunk(
                    chunk=hit.chunk,
                    score=score,
                    origin="rerank",
                    rank=rank,
                    score_detail=detail,
                )
            )
        return results


def build_reranker(
    model: str = "BAAI/bge-reranker-base",
    *,
    enabled: bool = True,
    prefer: Optional[str] = None,
    device: Optional[str] = None,
) -> BaseReranker:
    """构造重排序器。

    Args:
        enabled: False 时返回 NoopReranker（用于对照实验）。
        prefer: ``cross`` 强制交叉编码器，``lexical`` 强制启发式，``none`` 强制关闭。
    """
    if not enabled or prefer == "none":
        return NoopReranker()
    if prefer == "lexical":
        return LexicalReranker()

    try:
        import importlib
        importlib.import_module("sentence_transformers")
    except Exception:
        if prefer == "cross":
            raise RuntimeError(
                "prefer='cross' 需要 sentence-transformers：pip install sentence-transformers"
            )
        return LexicalReranker()

    try:
        return SentenceTransformerReranker(model, device=device)
    except Exception:
        if prefer == "cross":
            raise
        return LexicalReranker()
