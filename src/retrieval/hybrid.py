"""模块一 5.1.4 · 混合检索管道（模块一的对外总入口）。

把「向量检索 + BM25 → RRF 融合 → Reranker 精排」串成一条链路，
并支持方案要求的三档对比实验：

============  ==================================================
档位           配置
============  ①  纯向量检索（``use_bm25=False, use_reranker=False``）
②  混合检索（向量 + BM25 + RRF，``use_reranker=False``）
③  混合检索 + Rerank（全部开启，生产配置）
============  ==================================================

``PRESETS`` 中已内置这三档配置，评测脚本直接按名称取用即可。
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.models import Chunk, RetrievalResult, RetrievedChunk
from src.retrieval.bm25 import BM25Index
from src.retrieval.mmr import maximal_marginal_relevance
from src.retrieval.embeddings import Embedder, get_embedder
from src.retrieval.reranker import BaseReranker, build_reranker
from src.retrieval.rrf import RRF_K_DEFAULT, dedupe_hits, reciprocal_rank_fusion
from src.retrieval.vector_store import BaseVectorStore, build_vector_store

#: 三档对比实验的预设配置
PRESETS: Dict[str, Dict[str, Any]] = {
    "vector_only": {
        "label": "① 纯向量检索",
        "use_bm25": False,
        "use_reranker": False,
    },
    "hybrid": {
        "label": "② 混合检索（向量 + BM25 + RRF）",
        "use_bm25": True,
        "use_reranker": False,
    },
    "hybrid_rerank": {
        "label": "③ 混合检索 + Rerank",
        "use_bm25": True,
        "use_reranker": True,
    },
    # ④ 在 ③ 之上叠加 MMR 多样性重排（Bad Case BC-A02 的改进项）。
    # 单独成档而不是直接改 ③ 的默认值：保留原有三档结果的可比性，
    # 同时让"MMR 是否真的有用"可以被同一套指标验证。
    "hybrid_rerank_mmr": {
        "label": "④ 混合 + Rerank + MMR 多样性",
        "use_bm25": True,
        "use_reranker": True,
        "use_mmr": True,
        "mmr_lambda": 0.7,
    },
}


@dataclass
class RetrievalConfig:
    """检索参数。默认值与 :mod:`src.config` 保持一致。"""

    top_k: int = 20               # 初检候选数（重排前）
    top_n: int = 5                # 最终返回数
    use_bm25: bool = True
    use_reranker: bool = True
    rrf_k: int = RRF_K_DEFAULT
    bm25_k1: float = 1.5
    bm25_b: float = 0.75
    bm25_weight: float = 1.0
    vector_weight: float = 1.0
    min_score: float = 0.0        # 低于该分数视为"相关性低"（供 5.2.3 降级判断）
    label: str = ""

    @classmethod
    def from_preset(cls, name: str, **overrides: Any) -> "RetrievalConfig":
        if name not in PRESETS:
            raise ValueError(f"未知预设 {name!r}，可选 {sorted(PRESETS)}")
        params = {k: v for k, v in PRESETS[name].items() if k != "label"}
        params.update(overrides)
        config = cls(**params)
        config.label = PRESETS[name]["label"]
        return config

    def to_dict(self) -> Dict[str, Any]:
        return {
            "label": self.label,
            "top_k": self.top_k,
            "top_n": self.top_n,
            "use_bm25": self.use_bm25,
            "use_reranker": self.use_reranker,
            "rrf_k": self.rrf_k,
            "bm25_weight": self.bm25_weight,
            "vector_weight": self.vector_weight,
        }


    # ---- MMR 多样性重排（Bad Case BC-A02）----
    # 跨文档归纳题需要多篇论文的证据，纯相关性排序会把 Top-N 全给同一篇论文的相邻段落。
    # 打开后：重排/融合结果再走一次 MMR 贪心选择（相关性 vs 多样性的权衡）。
    use_mmr: bool = False
    mmr_lambda: float = 0.7


class HybridRetriever:
    """混合检索器：封装向量库、BM25 索引与重排序器。

    典型用法::

        retriever = HybridRetriever(embedder=..., store=...)
        retriever.index(chunks)
        result = retriever.retrieve("这篇论文用了什么数据集？")
        for hit in result.hits:
            print(hit.rank, hit.score, hit.chunk.source, hit.chunk.page)
    """

    def __init__(
        self,
        *,
        embedder: Optional[Embedder] = None,
        store: Optional[BaseVectorStore] = None,
        reranker: Optional[BaseReranker] = None,
        config: Optional[RetrievalConfig] = None,
        bm25: Optional[BM25Index] = None,
    ) -> None:
        self.embedder = embedder or get_embedder()
        self.store = store or build_vector_store("auto")
        self.reranker = reranker if reranker is not None else build_reranker()
        self.config = config or RetrievalConfig()
        self.bm25 = bm25 or BM25Index(k1=self.config.bm25_k1, b=self.config.bm25_b)

    # ------------------------------------------------------------------ #
    # 索引维护
    # ------------------------------------------------------------------ #
    def index(self, chunks: Sequence[Chunk], *, incremental: bool = True) -> int:
        """写入文本块。``incremental=True`` 时跳过已存在的块（对应增量更新要求）。

        Returns:
            实际新增的文本块数量。
        """
        if not chunks:
            return 0
        pending = [c for c in chunks if not self.store.contains(c.chunk_id)] if incremental else list(chunks)
        if not pending:
            self._sync_bm25()
            return 0
        vectors = self.embedder.encode([c.text for c in pending])
        added = self.store.add(pending, vectors)
        self._sync_bm25()
        return added

    def _sync_bm25(self) -> None:
        """让 BM25 索引与向量库保持一致（BM25 只依赖文本，不依赖模型）。"""
        if not self.config.use_bm25:
            return
        self.bm25.build(self.store.all_chunks())

    def delete_document(self, doc_id: str) -> int:
        removed = self.store.delete_document(doc_id)
        self._sync_bm25()
        return removed

    @property
    def size(self) -> int:
        return self.store.size

    def stats(self) -> Dict[str, Any]:
        return {
            "chunks": self.store.size,
            "store": self.store.stats().to_dict(),
            "embedder": self.embedder.describe(),
            "reranker": self.reranker.describe(),
            "bm25": self.bm25.stats(),
            "config": self.config.to_dict(),
        }

    # ------------------------------------------------------------------ #
    # 检索
    # ------------------------------------------------------------------ #
    def _vector_search(self, query: str, top_k: int) -> List[RetrievedChunk]:
        if self.store.size == 0:
            return []
        vector = self.embedder.encode_one(query)
        return self.store.search(vector, top_k=top_k)

    def retrieve(
        self,
        query: str,
        *,
        top_k: Optional[int] = None,
        top_n: Optional[int] = None,
        config: Optional[RetrievalConfig] = None,
    ) -> RetrievalResult:
        """执行一次完整检索。

        任一子环节（BM25、Reranker）在配置关闭或不可用时自动跳过，
        不会让整体检索失败。
        """
        cfg = config or self.config
        start = time.perf_counter()
        k = top_k or cfg.top_k
        n = top_n or cfg.top_n

        # ---- 第一层：双路初检 ----
        vector_hits = self._vector_search(query, k)
        ranked_lists: Dict[str, List[RetrievedChunk]] = {"vector": vector_hits}

        if cfg.use_bm25 and self.bm25.size:
            bm25_hits = self.bm25.search(query, top_k=k)
            if bm25_hits:
                ranked_lists["bm25"] = bm25_hits

        # 单路检索时直接用原始分数（保留可比性），多路时走 RRF 融合
        if len(ranked_lists) == 1:            candidates = dedupe_hits(next(iter(ranked_lists.values())), top_k=k)
        else:
            candidates = reciprocal_rank_fusion(
                ranked_lists,
                k=cfg.rrf_k,
                weights={"vector": cfg.vector_weight, "bm25": cfg.bm25_weight},
                top_k=k,
            )

        # ---- 第二层：重排 ----
        if cfg.use_reranker and self.reranker.enabled and candidates:
            hits = self.reranker.rerank(query, candidates, top_n=n)
        else:
            hits = dedupe_hits(candidates, top_k=n)

        hits = [h for h in hits if h.score >= cfg.min_score] if cfg.min_score > 0 else hits

        # ---- 第三层（可选）：MMR 多样性重排 ----
        # 放在相关性过滤之后：先去掉噪声，再在合格的候选里做"覆盖不同论文"的取舍。
        if cfg.use_mmr and len(hits) > 1:
            hits = maximal_marginal_relevance(
                hits, self.embedder, top_n=n, lambda_=cfg.mmr_lambda, query=query
            )

        latency_ms = (time.perf_counter() - start) * 1000

        return RetrievalResult(
            query=query,
            hits=hits,
            config=cfg.to_dict(),
            latency_ms=latency_ms,
            candidates=sum(len(v) for v in ranked_lists.values()),
            top_score=hits[0].score if hits else 0.0,
        )

    def retrieve_batch(
        self, queries: Sequence[str], *, config: Optional[RetrievalConfig] = None
    ) -> List[RetrievalResult]:
        """批量检索（评测脚本使用）。"""
        return [self.retrieve(q, config=config) for q in queries]

    # ------------------------------------------------------------------ #
    # 持久化
    # ------------------------------------------------------------------ #
    def save(self, directory: str | Path = "data/vectorstore") -> None:
        self.store.save(directory)

    def load(self, directory: str | Path = "data/vectorstore") -> None:
        self.store.load(directory)
        self._sync_bm25()


def build_retriever(
    *,
    preset: Optional[str] = None,
    embedder: Optional[Embedder] = None,
    embedder_model: str = "bge-large-zh",
    embedder_prefer: Optional[str] = None,
    reranker_model: str = "BAAI/bge-reranker-base",
    reranker_prefer: Optional[str] = None,
    store_backend: str = "auto",
    store_directory: str | Path = "data/vectorstore",
    **config_overrides: Any,
) -> HybridRetriever:
    """一站式构造检索器。

    Args:
        preset: 三档对比配置名（``vector_only`` / ``hybrid`` / ``hybrid_rerank``）。
        embedder: 直接传入 Embedding 实例（评测时复用同一实例，避免重复加载模型）。
        embedder_prefer: ``local`` / ``ollama`` / ``hash`` / ``remote``，None 表示自动。
        reranker_prefer: ``cross`` / ``lexical`` / ``none``。
    """
    config = (
        RetrievalConfig.from_preset(preset, **config_overrides)
        if preset else RetrievalConfig(**config_overrides)
    )
    if embedder is None:
        embedder = get_embedder(embedder_model, prefer=embedder_prefer)
    store = build_vector_store(store_backend, directory=store_directory,
                               dimension=embedder.dimension or None)

    # 关键：重排器是否启用必须由 config 决定。若直接沿用 build_reranker 的默认值，
    # 「② 混合检索（不重排）」这一档会意外启用重排，三档对比实验就失去意义。
    # 另外，无 sentence-transformers 时用启发式重排保证链路仍可运行，
    # 并按重排器类型升级配置里的"低相关"阈值。
    if config.use_reranker:
        reranker = build_reranker(reranker_model, enabled=True, prefer=reranker_prefer)
        if reranker.name == "lexical" and config.min_score == 0.0:
            config.min_score = 0.08
    else:
        reranker = build_reranker(reranker_model, enabled=False, prefer="none")
    return HybridRetriever(embedder=embedder, store=store, reranker=reranker, config=config)
