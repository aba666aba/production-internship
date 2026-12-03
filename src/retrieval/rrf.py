"""模块一 5.1.4 · RRF 倒数排名融合（**手写实现的核心算法之一**）。

对应方案："实现 RRF（倒数排名融合）算法，融合向量与 BM25 的检索结果"。

RRF 由 Cormack 等人于 2009 年提出，公式：

.. math::

    \\text{RRF}(d) = \\sum_{r \\in R} \\frac{1}{k + \\text{rank}_r(d)}

选择 RRF 而非加权求和的理由（写入技术设计文档的"关键技术决策"）：

1. **无需调参** —— 向量相似度（0~1）与 BM25 分数（0~∞）量纲完全不同，
   加权求和必须先归一化，而归一化方式本身又是一组超参；RRF 只用排名，
   从根上避开了量纲问题。
2. **鲁棒** —— 单路检索器的分数分布偏移（换模型、换语料）不会影响融合结果。
3. **可解释** —— 最终分数可分解为"向量贡献 + BM25 贡献"，便于 Bad Case 归因。

平滑常数 ``k`` 取 60（原论文经验值）：越大则各排名之间的差距被压得越平，
即更看重"多路都召回"而非"某一路排第一"。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from src.models import RetrievedChunk

RRF_K_DEFAULT = 60


@dataclass
class FusedItem:
    """融合后的单条结果，保留各路贡献以便归因。"""

    chunk_id: str
    score: float
    hit: RetrievedChunk
    contributions: Dict[str, float] = field(default_factory=dict)   # 来源 → 该路贡献
    ranks: Dict[str, int] = field(default_factory=dict)             # 来源 → 该路排名

    def to_dict(self) -> Dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "score": self.score,
            "contributions": dict(self.contributions),
            "ranks": dict(self.ranks),
        }


def reciprocal_rank_fusion(
    ranked_lists: Mapping[str, Sequence[RetrievedChunk]],
    *,
    k: int = RRF_K_DEFAULT,
    weights: Optional[Mapping[str, float]] = None,
    top_k: Optional[int] = None,
) -> List[RetrievedChunk]:
    """融合多路检索结果。

    Args:
        ranked_lists: ``{来源名: 已排序结果列表}``，如
            ``{"vector": [...], "bm25": [...]}``。列表内顺序即为排名依据，
            函数不依赖各路的原始分数，因此天然兼容不同量纲。
        k: RRF 平滑常数（默认 60）。
        weights: 各路权重，缺省为 1.0。用于实验"BM25 权重是否需要调"。
        top_k: 截断长度。

    Returns:
        融合后的 :class:`RetrievedChunk` 列表，按融合分数降序，``origin`` 为
        ``"hybrid"``，``score_detail`` 中记录各路贡献。
    """
    if k <= 0:
        raise ValueError("RRF 平滑常数 k 必须为正数")

    pooled: Dict[str, FusedItem] = {}

    for source, hits in ranked_lists.items():
        weight = float((weights or {}).get(source, 1.0))
        if weight == 0:
            continue
        for position, hit in enumerate(hits):
            # 优先使用检索器给出的 rank；缺失时退化为列表位置
            rank = hit.rank if hit.rank > 0 else position + 1
            contribution = weight / (k + rank)
            chunk_id = hit.chunk.chunk_id

            item = pooled.get(chunk_id)
            if item is None:
                item = FusedItem(chunk_id=chunk_id, score=0.0, hit=hit)
                pooled[chunk_id] = item
            item.score += contribution
            item.contributions[source] = item.contributions.get(source, 0.0) + contribution
            # 同一块在多路出现时保留排名更靠前的那一路信息
            previous = item.ranks.get(source)
            if previous is None or rank < previous:
                item.ranks[source] = rank
            # 保留分数更高的展示信息（文本内容相同，仅分数不同）
            if hit.score > item.hit.score:
                item.hit = hit

    ordered = sorted(pooled.values(), key=lambda item: -item.score)
    results: List[RetrievedChunk] = []
    for rank, item in enumerate(ordered[:top_k] if top_k else ordered, start=1):
        detail: Dict[str, float] = {
            f"rrf_{source}": value for source, value in sorted(item.contributions.items())
        }
        for source, value in sorted(item.ranks.items()):
            detail[f"rank_{source}"] = float(value)
        detail["rrf_total"] = item.score
        results.append(
            RetrievedChunk(
                chunk=item.hit.chunk,
                score=item.score,
                origin="hybrid",
                rank=rank,
                score_detail=detail,
            )
        )
    return results


def weighted_score_fusion(
    ranked_lists: Mapping[str, Sequence[RetrievedChunk]],
    *,
    weights: Optional[Mapping[str, float]] = None,
    top_k: Optional[int] = None,
) -> List[RetrievedChunk]:
    """加权分数融合（归一化后求和）——作为 RRF 的对照基线。

    每个来源先做 min-max 归一化再按权重求和。之所以把它实现出来，是为了在
    评测中**用数据说明 RRF 的优势**，而不是仅凭论断。
    """
    normalized: Dict[str, Dict[str, float]] = {}
    for source, hits in ranked_lists.items():
        if not hits:
            continue
        scores = [h.score for h in hits]
        low, high = min(scores), max(scores)
        span = (high - low) or 1.0
        normalized[source] = {
            h.chunk.chunk_id: (h.score - low) / span for h in hits
        }

    pooled: Dict[str, Tuple[float, RetrievedChunk]] = {}
    for source, mapping in normalized.items():
        weight = float((weights or {}).get(source, 1.0))
        # 注意：ranked_lists 的值是「一路检索结果」，遍历得到的是单条 chunk。
        # 这里曾把循环变量命名为 hits（与实际类型不符），mypy 因此一直报 4 处类型错误。
        for hit in ranked_lists[source]:
            chunk_id = hit.chunk.chunk_id
            value = mapping.get(chunk_id, 0.0) * weight
            current = pooled.get(chunk_id)
            if current is None:
                pooled[chunk_id] = (value, hit)
            else:
                merged = current[0] + value
                keep = current[1] if current[1].score >= hit.score else hit
                pooled[chunk_id] = (merged, keep)

    ordered = sorted(pooled.items(), key=lambda kv: -kv[1][0])
    results: List[RetrievedChunk] = []
    for rank, (_, (value, hit)) in enumerate(ordered[:top_k] if top_k else ordered, start=1):
        results.append(
            RetrievedChunk(
                chunk=hit.chunk,
                score=value,
                origin="weighted",
                rank=rank,
                score_detail={"weighted_total": value},
            )
        )
    return results


def dedupe_hits(hits: Sequence[RetrievedChunk], *, top_k: Optional[int] = None) -> List[RetrievedChunk]:
    """按 chunk_id 去重并重排名次，保留首次出现（即分数最高）的那条。"""
    seen: set = set()
    unique: List[RetrievedChunk] = []
    for hit in hits:
        if hit.chunk.chunk_id in seen:
            continue
        seen.add(hit.chunk.chunk_id)
        unique.append(hit)
    if top_k is not None:
        unique = unique[:top_k]
    for rank, hit in enumerate(unique, start=1):
        hit.rank = rank
    return unique


def format_contributions(hit: RetrievedChunk) -> str:
    """把融合贡献格式化为可读字符串，供日志与推理轨迹展示。

    输出形如 ``rrf_bm25=0.0164 + rrf_vector=0.0164``，保留来源前缀，
    便于一眼看出每一项来自哪一路检索。
    """
    parts = [
        f"{key}={value:.4f}"
        for key, value in hit.score_detail.items()
        if key.startswith("rrf_") and key != "rrf_total"
    ]
    return " + ".join(parts) if parts else f"score={hit.score:.4f}"
