"""MMR（Maximal Marginal Relevance）多样性重排 —— 对应 Bad Case BC-A02。

**要解决的问题**：跨文档归纳题（"这些研究在数据集构建上有什么共同做法"）需要
多篇论文的证据，但纯相关性排序会把 Top-N 全部给同一篇论文的相邻段落 ——
信息冗余、覆盖面窄，答案因此漏要点。实测（BC-A02）：12 条归纳题里 3~4 条
在纯向量/混合档 Hit@5 = 0。

**做法**：MMR 在"相关性"与"与已选结果的差异度"之间做贪心权衡：

.. math::

    \\text{MMR} = \\arg\\max_{d_i \\in C \\setminus S}
        \\left[ \\lambda \\cdot \\text{rel}(d_i) - (1 - \\lambda)
        \\cdot \\max_{d_j \\in S} \\text{sim}(d_i, d_j) \\right]

- :math:`\\lambda = 1` 退化为纯相关性排序（等价于关闭 MMR）
- :math:`\\lambda` 越小越强调多样性；本模块默认 0.7（兼顾，不牺牲主相关性）

**实现要点**：候选集的向量在 :meth:`maximal_marginal_relevance` 内**一次批量编码**
（不是逐个编码），避免 N 次前向；相似度用归一化后的内积，与检索阶段口径一致。
"""

from __future__ import annotations

from typing import Any, List, Optional, Sequence

import numpy as np

from src.models import RetrievedChunk

#: 默认权衡系数：偏相关性但不牺牲多样性。
#:
#: λ 的敏感性与相关性**归一化**方式有关：候选分数在批次内被线性归一化到 0~1，
#: 因此"相关性差距"是相对的。λ=0.7 时，只有当两个候选的归一化相关性差
#: 小于 0.3×冗余度 时，多样性才可能改变顺序 —— 即默认档几乎不会打乱主排序，
#: 只在"分数几乎持平但内容重复"时才替换。需要更激进的多样化（如多篇论文综述题）
#: 可把 λ 降到 0.3~0.5；取 1.0 则完全等价于关闭 MMR。

DEFAULT_LAMBDA = 0.7


def maximal_marginal_relevance(
    hits: Sequence[RetrievedChunk],
    embedder: Any,
    *,
    top_n: int,
    lambda_: float = DEFAULT_LAMBDA,
    query: Optional[str] = None,
) -> List[RetrievedChunk]:
    """对候选块做 MMR 重排，返回 ``top_n`` 条。

    Args:
        hits: 候选块（应带相关性分数，通常来自重排器或 RRF 融合）。
        embedder: 用于把块文本编码成向量的 Embedder；为 None 或数量过少时原样返回。
        top_n: 期望返回条数。
        lambda_: 相关性权重（1.0 = 纯相关性，0.0 = 纯多样性）。
        query: 仅用于日志/调试，不参与计算（相关性取 ``hit.score``）。

    Returns:
        重排后的 ``RetrievedChunk`` 列表；``rank`` 会按新顺序重编号。
    """
    items = [hit for hit in hits if hit.chunk is not None and hit.chunk.text.strip()]
    if len(items) <= 1 or top_n <= 0:
        return list(items[:top_n]) if top_n > 0 else []
    if embedder is None or lambda_ >= 1.0:
        return list(items[:top_n])

    # 一次批量编码（候选通常 5~20 条，成本可忽略）
    vectors = np.asarray(embedder.encode([hit.chunk.text for hit in items]), dtype="float32")
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    vectors = vectors / np.clip(norms, 1e-8, None)

    # 相关性归一化到 0~1：不同档位的原始分数量纲不同（重排分 0~1、RRF 上限约 0.03），
    # 不归一化会让"多样性项"直接压过"相关性项"。
    relevance = np.asarray([float(hit.score) for hit in items], dtype="float32")
    span = float(relevance.max() - relevance.min())
    relevance = (relevance - relevance.min()) / span if span > 1e-9 else np.ones_like(relevance)

    selected: List[int] = []
    remaining = list(range(len(items)))
    similarity = vectors @ vectors.T                       # 两两相似度矩阵

    while remaining and len(selected) < top_n:
        if not selected:
            best = int(max(remaining, key=lambda i: relevance[i]))
        else:
            # 初值取第一个候选而不是 None：remaining 非空，循环至少走一轮，
            # 这样 best 始终是 int，不必再用 int(None) 兜底 + type: ignore 压类型。
            best, best_value = int(remaining[0]), -np.inf
            for i in remaining:
                redundancy = float(similarity[i][selected].max())
                value = lambda_ * float(relevance[i]) - (1.0 - lambda_) * redundancy
                if value > best_value:
                    best, best_value = i, value
        selected.append(best)
        remaining.remove(best)

    out: List[RetrievedChunk] = []
    for rank, index in enumerate(selected, start=1):
        hit = items[index]
        detail = dict(hit.score_detail or {})
        detail["mmr"] = {"lambda": lambda_, "original_rank": hit.rank,
                         "original_score": round(float(hit.score), 6)}
        out.append(
            RetrievedChunk(
                chunk=hit.chunk,
                score=hit.score,
                origin=hit.origin,
                rank=rank,
                score_detail=detail,
            )
        )
    return out
