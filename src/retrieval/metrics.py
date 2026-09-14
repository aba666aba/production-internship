"""检索质量评估指标（模块五 5.5.2 的算法基础，由后端提供实现）。

覆盖方案要求记录的指标：

- **Hit@k** —— 前 k 条是否命中任一相关文档（命中率，衡量"能不能找到"）
- **MRR** —— 第一个相关结果的排名倒数均值（衡量"排得够不够前"）
- **Recall@k** —— 前 k 条覆盖了多少比例的相关文档（衡量"找全了没有"）
- **Precision@k** —— 前 k 条中相关结果的比例（衡量"有没有噪声"）
- **NDCG@k** —— 考虑相关性分级的排序质量（可选，支持 graded relevance）

本模块不依赖 sklearn，纯 Python + numpy 实现，保证离线可运行。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set

import numpy as np


@dataclass
class RetrievalMetrics:
    """一批查询的聚合指标。"""

    queries: int = 0
    hit_at_k: float = 0.0
    mrr: float = 0.0
    recall_at_k: float = 0.0
    precision_at_k: float = 0.0
    ndcg_at_k: float = 0.0
    avg_latency_ms: float = 0.0
    k: int = 5
    label: str = ""
    per_query: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "label": self.label,
            "queries": self.queries,
            f"hit@{self.k}": round(self.hit_at_k, 4),
            "mrr": round(self.mrr, 4),
            f"recall@{self.k}": round(self.recall_at_k, 4),
            f"precision@{self.k}": round(self.precision_at_k, 4),
            f"ndcg@{self.k}": round(self.ndcg_at_k, 4),
            "avg_latency_ms": round(self.avg_latency_ms, 1),
        }

    def summary(self) -> str:
        head = f"{self.label or 'config'} (k={self.k}, {self.queries} 条查询)"
        return (
            f"{head}\n"
            f"  Hit@{self.k}       = {self.hit_at_k:.4f}\n"
            f"  MRR            = {self.mrr:.4f}\n"
            f"  Recall@{self.k}    = {self.recall_at_k:.4f}\n"
            f"  Precision@{self.k} = {self.precision_at_k:.4f}\n"
            f"  NDCG@{self.k}      = {self.ndcg_at_k:.4f}\n"
            f"  平均延迟        = {self.avg_latency_ms:.1f} ms"
        )


def hit_at_k(retrieved_ids: Sequence[str], relevant_ids: Set[str], k: int) -> float:
    """前 k 条中是否命中至少一个相关文档。"""
    if not relevant_ids:
        return 0.0
    return 1.0 if set(retrieved_ids[:k]) & relevant_ids else 0.0


def reciprocal_rank(retrieved_ids: Sequence[str], relevant_ids: Set[str], k: int) -> float:
    """第一个相关结果的排名倒数；前 k 条都未命中则为 0。"""
    if not relevant_ids:
        return 0.0
    for rank, doc_id in enumerate(retrieved_ids[:k], start=1):
        if doc_id in relevant_ids:
            return 1.0 / rank
    return 0.0


def recall_at_k(retrieved_ids: Sequence[str], relevant_ids: Set[str], k: int) -> float:
    """前 k 条覆盖的相关文档比例。用于评测集标注了多个相关文档的场景。"""
    if not relevant_ids:
        return 0.0
    return len(set(retrieved_ids[:k]) & relevant_ids) / len(relevant_ids)


def precision_at_k(retrieved_ids: Sequence[str], relevant_ids: Set[str], k: int) -> float:
    """前 k 条中相关结果的比例。分母取 min(k, 实际返回条数)，避免短列表被惩罚。"""
    if not retrieved_ids or not relevant_ids:
        return 0.0
    top = retrieved_ids[:k]
    return len(set(top) & relevant_ids) / len(top)


def ndcg_at_k(
    retrieved_ids: Sequence[str],
    relevance: Dict[str, float],
    k: int,
) -> float:
    """NDCG@k，支持分级相关性（如 2=高度相关，1=部分相关）。

    relevance 为 ``{doc_id: 相关性分值}``；未列出的文档视为 0。
    """
    if not relevance:
        return 0.0
    top = list(retrieved_ids[:k])
    dcg = sum(
        relevance.get(doc_id, 0.0) / math.log2(rank + 1)
        for rank, doc_id in enumerate(top, start=1)
    )
    ideal = sorted(relevance.values(), reverse=True)[:k]
    idcg = sum(value / math.log2(rank + 1) for rank, value in enumerate(ideal, start=1))
    return dcg / idcg if idcg > 0 else 0.0


def evaluate_queries(
    results: Sequence[Any],
    gold: Dict[str, Set[str]],
    *,
    k: int = 5,
    label: str = "",
    relevance: Optional[Dict[str, Dict[str, float]]] = None,
) -> RetrievalMetrics:
    """按查询逐一计算指标并聚合成均值。

    Args:
        results: ``RetrievalResult`` 列表（含 ``query`` 与 ``hits``）。
        gold: ``{query: {相关 chunk_id/doc_id}}``。
        k: 截断位置。
        relevance: 可选的 ``{query: {id: 分级分值}}``，用于 NDCG。
    """
    metrics = RetrievalMetrics(queries=0, k=k, label=label)
    if not results:
        return metrics

    totals = {"hit": 0.0, "rr": 0.0, "recall": 0.0, "precision": 0.0, "ndcg": 0.0, "latency": 0.0}
    counted = 0

    for result in results:
        relevant = gold.get(result.query, set())
        if not relevant:
            continue
        retrieved_ids = [hit.chunk.chunk_id for hit in result.hits]
        totals["hit"] += hit_at_k(retrieved_ids, relevant, k)
        totals["rr"] += reciprocal_rank(retrieved_ids, relevant, k)
        totals["recall"] += recall_at_k(retrieved_ids, relevant, k)
        totals["precision"] += precision_at_k(retrieved_ids, relevant, k)
        if relevance and result.query in relevance:
            totals["ndcg"] += ndcg_at_k(retrieved_ids, relevance[result.query], k)
        totals["latency"] += getattr(result, "latency_ms", 0.0)
        counted += 1

        metrics.per_query.append({
            "query": result.query,
            "hit": hit_at_k(retrieved_ids, relevant, k),
            "rr": round(reciprocal_rank(retrieved_ids, relevant, k), 4),
            "recall": round(recall_at_k(retrieved_ids, relevant, k), 4),
            "top_ids": retrieved_ids[:k],
            "gold_ids": sorted(relevant),
        })

    if counted:
        metrics.queries = counted
        metrics.hit_at_k = totals["hit"] / counted
        metrics.mrr = totals["rr"] / counted
        metrics.recall_at_k = totals["recall"] / counted
        metrics.precision_at_k = totals["precision"] / counted
        metrics.ndcg_at_k = totals["ndcg"] / counted if relevance else 0.0
        metrics.avg_latency_ms = totals["latency"] / counted
    return metrics


def compare_metrics(metrics_list: Sequence[RetrievalMetrics]) -> str:
    """把多档配置的指标渲染成对照表，供《分块策略对比实验报告》与评测报告使用。"""
    if not metrics_list:
        return "（无评测结果）"
    header = ["配置", "查询数", "Hit@k", "MRR", "Recall@k", "Precision@k", "NDCG@k", "延迟(ms)"]
    k = metrics_list[0].k
    rows = []
    for m in metrics_list:
        rows.append([
            m.label or "—",
            str(m.queries),
            f"{m.hit_at_k:.4f}",
            f"{m.mrr:.4f}",
            f"{m.recall_at_k:.4f}",
            f"{m.precision_at_k:.4f}",
            f"{m.ndcg_at_k:.4f}",
            f"{m.avg_latency_ms:.1f}",
        ])
    header[2] = f"Hit@{k}"
    header[4] = f"Recall@{k}"
    header[5] = f"Precision@{k}"
    header[6] = f"NDCG@{k}"

    widths = [max(len(r[i]) for r in [header] + rows) for i in range(len(header))]
    lines = ["  ".join(h.ljust(widths[i]) for i, h in enumerate(header))]
    lines.append("-" * len(lines[0]))
    for row in rows:
        lines.append("  ".join(c.ljust(widths[i]) for i, c in enumerate(row)))

    base = metrics_list[0]
    if base.hit_at_k > 0 and len(metrics_list) > 1:
        best = metrics_list[-1]
        delta = (best.hit_at_k - base.hit_at_k) / base.hit_at_k * 100
        lines.append(
            f"\n→ 第①档 → 第{len(metrics_list)}档：Hit@{k} 从 {base.hit_at_k:.1%} "
            f"提升至 {best.hit_at_k:.1%}（相对提升 {delta:+.1f}%）"
        )
    return "\n".join(lines)
