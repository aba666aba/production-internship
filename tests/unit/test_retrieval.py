"""单元测试：BM25 与 RRF（模块一 5.1.4 的两个核心手写算法）。"""

from __future__ import annotations

import pytest

from src.models import Chunk, RetrievedChunk
from src.retrieval.bm25 import BM25Index, build_bm25_index
from src.retrieval.embeddings import HashEmbedder
from src.retrieval.rrf import (
    dedupe_hits,
    format_contributions,
    reciprocal_rank_fusion,
    weighted_score_fusion,
)


def _chunk(cid: str, text: str, doc_id: str = "d1", page: int = 1) -> RetrievedChunk:
    return RetrievedChunk(
        chunk=Chunk(chunk_id=cid, text=text, doc_id=doc_id, source=f"{doc_id}.pdf", page=page),
        score=0.0,
    )


class TestBM25:
    @pytest.fixture()
    def index(self, sample_chunks) -> BM25Index:
        return build_bm25_index(sample_chunks)

    def test_builds_statistics(self, index: BM25Index, sample_chunks) -> None:
        assert index.size == len(sample_chunks)
        assert index.avg_doc_length > 0
        assert index.stats()["unique_terms"] > 0

    def test_exact_term_match(self, index: BM25Index) -> None:
        """英文专业术语应精确命中（BM25 的核心价值）。"""
        hits = index.search("BatchNormalization", top_k=5)
        assert hits, "应命中包含 BatchNormalization 的块"
        assert "BatchNormalization" in hits[0].chunk.text
        assert hits[0].rank == 1

    def test_chinese_query(self, index: BM25Index) -> None:
        """中文查询依赖混合分词（单字 + 二元组）。"""
        hits = index.search("过拟合", top_k=5)
        assert hits
        assert "过拟合" in hits[0].chunk.text

    def test_scores_are_descending(self, index: BM25Index) -> None:
        hits = index.search("注意力 图像分类", top_k=5)
        scores = [h.score for h in hits]
        assert scores == sorted(scores, reverse=True)

    def test_irrelevant_term_returns_empty(self, index: BM25Index) -> None:
        assert index.search("zzzzqqqq-nonexistent-term", top_k=5) == []

    def test_empty_query_returns_empty(self, index: BM25Index) -> None:
        assert index.search("", top_k=5) == []

    def test_incremental_add_matches_rebuild(self, sample_chunks) -> None:
        """增量新增后的检索结果应与全量重建一致（增量更新的正确性保证）。"""
        extra = [Chunk(chunk_id="extra1", text="本文提出一种新的对比学习损失函数，用于自监督预训练。",
                       doc_id="d9", source="d9.pdf", index=0)]

        incremental = BM25Index()
        incremental.add(sample_chunks)
        incremental.add(extra)

        rebuilt = BM25Index()
        rebuilt.build(list(sample_chunks) + extra)

        query = "对比学习 损失函数"
        inc_hits = [(h.chunk.chunk_id, round(h.score, 6)) for h in incremental.search(query, 5)]
        reb_hits = [(h.chunk.chunk_id, round(h.score, 6)) for h in rebuilt.search(query, 5)]
        assert inc_hits == reb_hits
        assert abs(incremental.avg_doc_length - rebuilt.avg_doc_length) < 1e-6

    def test_duplicate_add_is_noop(self, index: BM25Index, sample_chunks) -> None:
        assert index.add(sample_chunks) == 0
        assert index.size == len(sample_chunks)

    def test_delete_document(self, index: BM25Index, sample_chunks) -> None:
        target = sample_chunks[0].doc_id
        expected = sum(1 for c in sample_chunks if c.doc_id == target)
        assert index.delete_document(target) == expected
        assert all(c.doc_id != target for c in index._chunks)

    def test_top_terms_are_ranked_by_idf(self, index: BM25Index) -> None:
        terms = index.top_terms("BatchNormalization U-Net", limit=3)
        assert terms
        idfs = [value for _, value in terms]
        assert idfs == sorted(idfs, reverse=True)

    def test_parameter_validation(self) -> None:
        with pytest.raises(ValueError):
            BM25Index(b=1.5)


class TestRRF:
    def test_fusion_prefers_items_ranked_high_in_both_lists(self) -> None:
        a = _chunk("a", "注意力机制")
        b = _chunk("b", "正则化策略")
        c = _chunk("c", "扩散模型")

        vector = [a, b, c]
        bm25 = [b, a, c]

        fused = reciprocal_rank_fusion({"vector": vector, "bm25": bm25}, k=60, top_k=3)
        # a 与 b 在多路都靠前，应排在最前两位，c 最后
        assert [h.chunk.chunk_id for h in fused][:2] == ["a", "b"]
        assert fused[-1].chunk.chunk_id == "c"
        assert fused[0].origin == "hybrid"

    def test_rank_scale_independent(self) -> None:
        """RRF 只看排名——量纲差异极大的分数应得到相同结果。"""
        a, b = _chunk("a", "x"), _chunk("b", "y")

        list_small = [RetrievedChunk(chunk=a.chunk, score=0.01, rank=1),
                      RetrievedChunk(chunk=b.chunk, score=0.005, rank=2)]
        list_large = [RetrievedChunk(chunk=a.chunk, score=999.0, rank=1),
                      RetrievedChunk(chunk=b.chunk, score=12.5, rank=2)]

        fused = reciprocal_rank_fusion({"v": list_small, "b": list_large}, top_k=2)
        assert [h.chunk.chunk_id for h in fused] == ["a", "b"]
        assert fused[0].score == pytest.approx(2 / 61, rel=1e-6)

    def test_contributions_are_recorded(self) -> None:
        a = _chunk("a", "x")
        fused = reciprocal_rank_fusion({"vector": [a], "bm25": [a]}, top_k=1)
        detail = fused[0].score_detail
        assert detail["rrf_vector"] == pytest.approx(1 / 61, rel=1e-6)
        assert detail["rrf_bm25"] == pytest.approx(1 / 61, rel=1e-6)
        assert detail["rank_vector"] == 1
        assert "rrf_" in format_contributions(fused[0])

    def test_weight_of_zero_disables_source(self) -> None:
        a, b = _chunk("a", "x"), _chunk("b", "y")
        fused = reciprocal_rank_fusion(
            {"vector": [a], "bm25": [b]}, weights={"bm25": 0.0}, top_k=2
        )
        assert [h.chunk.chunk_id for h in fused] == ["a"]

    def test_manual_rank_used_when_present(self) -> None:
        """显式 rank 优先于列表位置。"""
        a = RetrievedChunk(chunk=_chunk("a", "x").chunk, score=1.0, rank=5)
        fused = reciprocal_rank_fusion({"vector": [a]}, k=60, top_k=1)
        assert fused[0].score == pytest.approx(1 / 65, rel=1e-6)

    def test_invalid_k_rejected(self) -> None:
        with pytest.raises(ValueError):
            reciprocal_rank_fusion({"v": []}, k=0)

    def test_weighted_fusion_normalizes(self) -> None:
        a = RetrievedChunk(chunk=_chunk("a", "x").chunk, score=10.0, rank=1)
        b = RetrievedChunk(chunk=_chunk("b", "y").chunk, score=5.0, rank=2)
        fused = weighted_score_fusion({"vector": [a, b]}, top_k=2)
        assert fused[0].chunk.chunk_id == "a"
        assert fused[0].score == pytest.approx(1.0)

    def test_dedupe_keeps_first_and_renumbers(self) -> None:
        a = _chunk("a", "x")
        a2 = _chunk("a", "x")
        b = _chunk("b", "y")
        result = dedupe_hits([a, a2, b])
        assert [h.chunk.chunk_id for h in result] == ["a", "b"]
        assert [h.rank for h in result] == [1, 2]


class TestMMRDiversity:
    """MMR 多样性重排（Bad Case BC-A02 的改进项）。"""

    @staticmethod
    def _hit(chunk_id: str, text: str, score: float):
        from src.models import Chunk, RetrievedChunk

        return RetrievedChunk(
            chunk=Chunk(chunk_id=chunk_id, text=text, doc_id=chunk_id, source="t.pdf", page=1),
            score=score, rank=0, origin="vector",
        )

    def test_top_n_respected_and_ranks_renumbered(self) -> None:
        from src.retrieval.mmr import maximal_marginal_relevance

        embedder = HashEmbedder(dimension=64)
        hits = [self._hit(f"c{i}", f"文本 {i} 内容", 1.0 - i * 0.05) for i in range(8)]
        out = maximal_marginal_relevance(hits, embedder, top_n=3)
        assert len(out) == 3
        assert [h.rank for h in out] == [1, 2, 3], "重排后必须重新编号"

    def test_lambda_one_equals_pure_relevance(self) -> None:
        """lambda=1 时退化为纯相关性排序，应保持原顺序（关闭 MMR 的等价路径）。"""
        from src.retrieval.mmr import maximal_marginal_relevance

        embedder = HashEmbedder(dimension=64)
        hits = [self._hit(f"c{i}", f"文本 {i}", 1.0 - i * 0.1) for i in range(5)]
        out = maximal_marginal_relevance(hits, embedder, top_n=5, lambda_=1.0)
        assert [h.chunk.chunk_id for h in out] == [h.chunk.chunk_id for h in hits]

    def test_prefers_diverse_over_near_duplicates(self) -> None:
        """近重复项的相关性优势很小时，MMR 应改选内容不同的一条。

        说明 λ（``mmr_lambda``）的作用边界：本用例把重复项分数**压到接近**（1.00 vs
        0.995）并取 λ=0.2，此时重复惩罚（≈0.2×1.0）才能压过相关性的微弱优势，
        从而选出内容不同的 b1。若 λ 取 0.7（默认），相关性优势 0.399 仍会胜出 ——
        这正是"默认偏相关性、不牺牲主排序"的设计意图，不是缺陷。
        """
        from src.retrieval.mmr import maximal_marginal_relevance

        embedder = HashEmbedder(dimension=128)
        duplicate = "水果多目标跟踪技术用于苹果柑橘猕猴桃葡萄的持续检测与计数"
        hits = [
            self._hit("a1", duplicate, 1.000),
            self._hit("a2", duplicate, 0.995),       # 与 a1 近乎重复，分数只差 0.005
            self._hit("b1", "红外热成像无损检测方法综述与展望", 0.750),   # 内容不同
        ]
        out = maximal_marginal_relevance(hits, embedder, top_n=2, lambda_=0.2)
        picked = [h.chunk.chunk_id for h in out]
        assert picked[0] == "a1", f"首选仍应是最高相关项：{picked}"
        assert "b1" in picked, f"第二条应优先多样化而非重复：{picked}"

    def test_default_lambda_keeps_pure_relevance_order_when_gap_is_large(self) -> None:
        """默认 λ=0.7 时，相关性差距大就不会被多样性带偏（防止 MMR 拖累主排序）。"""
        from src.retrieval.mmr import maximal_marginal_relevance

        embedder = HashEmbedder(dimension=128)
        duplicate = "水果多目标跟踪技术用于苹果柑橘猕猴桃葡萄的持续检测与计数"
        hits = [
            self._hit("a1", duplicate, 1.00),
            self._hit("a2", duplicate, 0.99),
            self._hit("b1", "红外热成像无损检测方法综述与展望", 0.60),
        ]
        out = maximal_marginal_relevance(hits, embedder, top_n=2)
        assert [h.chunk.chunk_id for h in out] == ["a1", "a2"]

    def test_preset_is_available_and_isolated(self) -> None:
        """新增第④档不应改变原有三档的配置。"""
        from src.retrieval import PRESETS

        assert "hybrid_rerank_mmr" in PRESETS
        assert PRESETS["hybrid_rerank"].get("use_mmr") is None, "③ 档不应被改动"
        assert PRESETS["hybrid_rerank_mmr"]["use_mmr"] is True
        assert PRESETS["hybrid_rerank_mmr"]["use_reranker"] is True

    def test_empty_and_single_candidate(self) -> None:
        from src.retrieval.mmr import maximal_marginal_relevance

        embedder = HashEmbedder(dimension=32)
        assert maximal_marginal_relevance([], embedder, top_n=3) == []
        one = [self._hit("only", "只有一个候选", 0.9)]
        assert len(maximal_marginal_relevance(one, embedder, top_n=3)) == 1
