"""单元测试：文本工具、分块策略、指标计算。"""

from __future__ import annotations

import math

import pytest

from src.ingestion.splitters.strategies import (
    SplitStats,
    compare_strategies,
    split_document,
    split_fixed,
    split_recursive,
    split_semantic,
)
from src.models import Document
from src.retrieval.metrics import (
    compare_metrics,
    evaluate_queries,
    hit_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)
from src.text_utils import (
    estimate_tokens,
    jaccard,
    normalize_text,
    split_sentences,
    tokenize,
    truncate_by_tokens,
)


class TestTextUtils:
    def test_normalize_removes_layout_noise(self) -> None:
        text = "中文结\n束符  多余空格\r\n\r\n\r\n段落"
        normalized = normalize_text(text)
        assert "中文结束符" in normalized
        assert "  " not in normalized
        assert "\n\n\n" not in normalized

    def test_normalize_fixes_pdf_hyphenation(self) -> None:
        assert "break" in normalize_text("word-\nbreak")

    def test_tokenize_handles_mixed_languages(self) -> None:
        tokens = tokenize("使用 BatchNormalization 加速收敛")
        assert "batchnormalization" in tokens
        assert "收" in tokens          # 中文单字
        assert "收敛" in tokens        # 中文二元组

    def test_tokenize_keeps_technical_tokens(self) -> None:
        tokens = tokenize("ResNet-50 与 bge-reranker-base")
        assert "resnet-50" in tokens
        assert "bge-reranker-base" in tokens

    def test_estimate_tokens_is_positive(self) -> None:
        assert estimate_tokens("") == 0
        assert estimate_tokens("hello world") > 0
        assert estimate_tokens("你好世界") > 0

    def test_truncate_by_tokens_respects_budget(self) -> None:
        text = "这是一个很长的句子。" * 60
        trimmed = truncate_by_tokens(text, 50)
        assert estimate_tokens(trimmed) <= 50
        assert len(trimmed) < len(text)

    def test_split_sentences_drops_markdown_headings(self) -> None:
        sentences = split_sentences("## Results\n在 ImageNet 上达到 85.2%。另一句。")
        assert sentences == ["在 ImageNet 上达到 85.2%", "另一句"]

    def test_jaccard(self) -> None:
        assert jaccard(["a", "b"], ["a", "b"]) == 1.0
        assert jaccard(["a"], ["b"]) == 0.0
        assert jaccard([], ["a"]) == 0.0


class TestSplitters:
    @pytest.fixture()
    def document(self, sample_dir) -> Document:
        from src.ingestion import load_file

        return load_file(sample_dir / "attention.md").document

    def test_all_strategies_produce_chunks(self, document: Document) -> None:
        for strategy in ("fixed", "recursive", "semantic"):
            chunks = split_document(document, strategy=strategy, chunk_size=200)
            assert chunks, f"{strategy} 未产出任何块"
            assert all(c.text.strip() for c in chunks)
            assert all(c.doc_id == document.doc_id for c in chunks)

    def test_chunk_ids_are_stable(self, document: Document) -> None:
        first = split_recursive(document, chunk_size=200)
        second = split_recursive(document, chunk_size=200)
        assert [c.chunk_id for c in first] == [c.chunk_id for c in second]

    def test_chunk_size_affects_chunk_count(self, document: Document) -> None:
        small = split_fixed(document, chunk_size=128, overlap=0)
        large = split_fixed(document, chunk_size=1024, overlap=0)
        assert len(small) >= len(large)

    def test_chunks_respect_size_bound(self, document: Document) -> None:
        chunks = split_recursive(document, chunk_size=150, overlap=0)
        # 允许少量超出（为保持句子完整），但不应该翻倍
        assert max(len(c.text) for c in chunks) <= 150 * 2

    def test_unknown_strategy_rejected(self, document: Document) -> None:
        with pytest.raises(ValueError):
            split_document(document, strategy="magic")

    def test_compare_strategies_reports_sizes(self, document: Document) -> None:
        report = compare_strategies(document, chunk_sizes=(128, 256))
        assert report
        assert all(isinstance(item, SplitStats) for item in report)
        assert all(item.chunk_count >= 0 for item in report)
        assert {item.chunk_size for item in report} >= {128, 256}

    def test_semantic_split_without_embedder_still_works(self, document: Document) -> None:
        stats = SplitStats(strategy="semantic", chunk_size=200)
        chunks = split_semantic(document, chunk_size=200, embedder=None, stats=stats)
        assert chunks
        assert stats.chunk_count == len(chunks)
        assert "启发式" in "".join(stats.notes)

    def test_semantic_split_uses_embedder(self, document: Document) -> None:
        from src.retrieval import HashEmbedder

        chunks = split_semantic(document, chunk_size=200, embedder=HashEmbedder(dimension=256))
        assert chunks


class TestMetrics:
    def test_hit_at_k(self) -> None:
        assert hit_at_k(["a", "b"], {"b"}, 2) == 1.0
        assert hit_at_k(["a", "b"], {"c"}, 2) == 0.0
        assert hit_at_k(["a"], set(), 1) == 0.0

    def test_reciprocal_rank(self) -> None:
        assert reciprocal_rank(["a", "b"], {"b"}, 2) == pytest.approx(0.5)
        assert reciprocal_rank(["a", "b"], {"a"}, 2) == pytest.approx(1.0)
        assert reciprocal_rank(["a"], {"z"}, 1) == 0.0
        # 超出 k 的相关结果不计分
        assert reciprocal_rank(["a", "b"], {"b"}, 1) == 0.0

    def test_recall_and_precision(self) -> None:
        assert recall_at_k(["a", "b"], {"a", "b", "c"}, 2) == pytest.approx(2 / 3)
        assert precision_at_k(["a", "b"], {"a"}, 2) == pytest.approx(0.5)
        # 返回条数少于 k 时分母取实际条数
        assert precision_at_k(["a"], {"a"}, 5) == pytest.approx(1.0)

    def test_ndcg_perfect_ranking(self) -> None:
        relevance = {"a": 2.0, "b": 1.0}
        assert ndcg_at_k(["a", "b"], relevance, 2) == pytest.approx(1.0)

    def test_ndcg_penalizes_wrong_order(self) -> None:
        relevance = {"a": 2.0, "b": 1.0}
        assert ndcg_at_k(["b", "a"], relevance, 2) < 1.0

    def test_ndcg_empty_relevance(self) -> None:
        assert ndcg_at_k(["a"], {}, 1) == 0.0

    def test_evaluate_queries_aggregates(self) -> None:
        class FakeResult:
            def __init__(self, query, ids, latency=10.0):
                from src.models import Chunk, RetrievalResult, RetrievedChunk

                hits = [
                    RetrievedChunk(chunk=Chunk(chunk_id=cid, text=f"t{cid}", source="s.pdf"),
                                   score=1.0, rank=i)
                    for i, cid in enumerate(ids, start=1)
                ]
                self.query = query
                self.hits = hits
                self.latency_ms = latency

        results = [
            FakeResult("q1", ["x1", "x2"], 10.0),
            FakeResult("q2", ["y2", "y1"], 20.0),
        ]
        gold = {"q1": {"x1"}, "q2": {"y1"}}
        metrics = evaluate_queries(results, gold, k=2, label="测试")

        assert metrics.queries == 2
        assert metrics.hit_at_k == 1.0
        assert metrics.mrr == pytest.approx((1.0 + 0.5) / 2)
        assert metrics.avg_latency_ms == pytest.approx(15.0)
        assert len(metrics.per_query) == 2

    def test_evaluate_skips_queries_without_gold(self) -> None:
        class FakeResult:
            query = "unknown"
            hits = []
            latency_ms = 1.0

        metrics = evaluate_queries([FakeResult()], {"other": {"a"}}, k=3)
        assert metrics.queries == 0

    def test_compare_metrics_table(self) -> None:
        class FakeResult:
            def __init__(self, ids):
                from src.models import Chunk, RetrievedChunk

                self.query = "q"
                self.hits = [
                    RetrievedChunk(chunk=Chunk(chunk_id=c, text="t", source="s.pdf"), rank=i)
                    for i, c in enumerate(ids, start=1)
                ]
                self.latency_ms = 1.0

        gold = {"q": {"b"}}
        first = evaluate_queries([FakeResult(["z", "z2"])], gold, k=2, label="差")
        second = evaluate_queries([FakeResult(["b", "z"])], gold, k=2, label="好")
        table = compare_metrics([first, second])
        assert "Hit@2" in table
        assert "好" in table and "差" in table
