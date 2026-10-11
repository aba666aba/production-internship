"""单元测试：文本工具、分块策略、指标计算。"""

from __future__ import annotations

import math

import pytest

from src.ingestion.splitters.strategies import (
    split_documents,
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
        metrics = evaluate_queries(results, gold, k=2, label="tests")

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


class TestWordLoader:
    """5.1.1 要求「实现 Word 文档加载器（python-docx）」。

    这里用 python-docx 现场生成 .docx（含段落与表格），验证加载器能把正文与
    表格一并取出；同时确认旧版 .doc 被明确拒绝而不是静默产出空文档。
    """

    @pytest.fixture()
    def docx_path(self, tmp_path):
        docx = pytest.importorskip("docx", reason="需要 python-docx")

        document = docx.Document()
        document.add_heading("ViT 论文笔记", level=1)
        document.add_paragraph("ViT 把图像切成 16×16 的 patch，再送入 Transformer 编码器。")
        document.add_paragraph("训练使用 ImageNet-21k 预训练 + ImageNet-1k 微调。")
        table = document.add_table(rows=2, cols=2)
        table.cell(0, 0).text = "数据集"
        table.cell(0, 1).text = "准确率"
        table.cell(1, 0).text = "ImageNet-1k"
        table.cell(1, 1).text = "88.55%"
        path = tmp_path / "notes.docx"
        document.save(str(path))
        return path

    def test_load_file_dispatches_to_python_docx(self, docx_path) -> None:
        from src.ingestion import load_file

        result = load_file(docx_path)
        assert result.ok, result.error
        assert result.backend == "python-docx"
        assert result.document is not None

    def test_word_paragraphs_and_tables_are_extracted(self, docx_path) -> None:
        from src.ingestion import load_file

        result = load_file(docx_path)
        text = result.document.text

        assert "16×16 的 patch" in text          # 正文段落
        assert "ImageNet-21k 预训练" in text
        assert "[表格]" in text                   # 表格被显式标记
        assert "数据集" in text and "88.55%" in text
        assert result.notes and "表格" in result.notes[0]
        assert result.document.metadata.get("title") == "notes"

    def test_word_text_is_normalized_and_chunkable(self, docx_path) -> None:
        from src.ingestion import load_file

        document = load_file(docx_path).document
        chunks = split_recursive(document, chunk_size=120)
        assert chunks, "Word 文档切不出块"
        assert all(c.text.strip() for c in chunks)
        assert all(c.source == str(docx_path) for c in chunks)

    def test_legacy_doc_is_rejected_with_clear_hint(self, tmp_path) -> None:
        from src.ingestion import load_file

        legacy = tmp_path / "old.doc"
        legacy.write_bytes(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1")   # OLE2 头，旧版 Word
        result = load_file(legacy)
        assert not result.ok
        assert "另存为 .docx" in result.error

    def test_discover_files_recognizes_word_suffixes(self, docx_path) -> None:
        from src.ingestion import discover_files

        found = discover_files([docx_path.parent])
        assert docx_path.name in [p.name for p in found]


class TestStableIds:
    """chunk_id 必须与"从哪个目录运行脚本"无关。

    回归背景（踩坑记录）：`Document.create` 早期直接用调用方传入的 source 字符串
    参与 doc_id 哈希，于是 `data/raw/x.pdf`（相对）与 `F:\\...\\data\\raw\\x.pdf`（绝对）
    会得到两套 chunk_id。后果是外部按旧 chunk_id 标注的评测金标准（`gold_ids`）全部失效，
    检索评测静默退回关键词匹配 —— 指标照常输出，却已不是同一套口径。
    """

    def test_doc_id_is_independent_of_relative_or_absolute_source(self, tmp_path, monkeypatch) -> None:
        pdf = tmp_path / "sample.pdf"
        pdf.write_bytes(b"%PDF-1.4\n%fake\n")
        text = "第一段正文。\n\n第二段正文。"

        absolute = Document.create(text=text, source=str(pdf))
        monkeypatch.chdir(tmp_path)
        relative = Document.create(text=text, source="sample.pdf")

        assert absolute.doc_id == relative.doc_id
        assert absolute.source != relative.source          # 展示用的 source 仍保持原样

    def test_chunk_ids_are_stable_across_working_directories(self, tmp_path, monkeypatch) -> None:
        pdf = tmp_path / "sample.pdf"
        pdf.write_bytes(b"%PDF-1.4\n%fake\n")
        text = "注意力机制用于图像分类。" * 40

        absolute_doc = Document.create(text=text, source=str(pdf))
        absolute_chunks = split_recursive(absolute_doc, chunk_size=128)

        monkeypatch.chdir(tmp_path)
        relative_doc = Document.create(text=text, source="sample.pdf")
        relative_chunks = split_recursive(relative_doc, chunk_size=128)

        assert [c.chunk_id for c in absolute_chunks] == [c.chunk_id for c in relative_chunks]

    def test_content_change_still_changes_chunk_id(self, tmp_path) -> None:
        pdf = tmp_path / "sample.pdf"
        pdf.write_bytes(b"%PDF-1.4\n%fake\n")
        first = Document.create(text="原始正文。", source=str(pdf))
        second = Document.create(text="已被修改的正文。", source=str(pdf))
        assert first.doc_id != second.doc_id


class TestPageRange:
    """BC-C02：块级页码区间（跨页块应能被识别，且页码文案正确）。"""

    @staticmethod
    def _doc(page_texts):
        from src.models import Document

        parts = []
        for index, body in enumerate(page_texts, start=1):
            parts.append(f"<<<PAGE:{index}>>>\n{body}")
        return Document.create(text="\n".join(parts), source="p.pdf", title="p")

    def test_page_range_recorded_per_chunk(self) -> None:
        document = self._doc(["第一页正文内容测试。" * 40, "第二页正文内容测试。" * 40])
        chunks = split_recursive(document, chunk_size=200, overlap=60)
        assert chunks, "应切出文本块"
        assert all(c.page > 0 for c in chunks), "页码应被解析出来"
        assert all(c.page_range[0] == c.page for c in chunks), "区间起点应等于 page"
        labels = {c.page_label() for c in chunks}
        assert "第 1 页" in labels and "第 2 页" in labels

    def test_text_content_is_plain_not_tuple_repr(self) -> None:
        """回归：改造页码区间时曾把块正文写成元组的 repr 字符串。"""
        document = self._doc(["第一页正文内容测试。" * 40, "第二页正文内容测试。" * 40])
        chunks = split_recursive(document, chunk_size=200, overlap=60)
        for chunk in chunks:
            assert not chunk.text.startswith("("), f"正文不应是元组 repr：{chunk.text[:30]!r}"
            assert "PAGE:" not in chunk.text, "页码标记不应残留在正文中"

    def test_cross_page_label_when_metadata_says_so(self) -> None:
        """metadata 显式声明跨页时，page_label 必须显示区间。"""
        from src.models import Chunk

        chunk = Chunk.create(text="跨页内容", doc_id="d", source="p.pdf", page=8,
                             index=0, page_range=[8, 9], cross_page=True)
        assert chunk.is_cross_page is True
        assert chunk.page_label() == "第 8–9 页"
        assert chunk.page_range == (8, 9)

    def test_missing_metadata_falls_back_to_page(self) -> None:
        from src.models import Chunk

        chunk = Chunk.create(text="单页内容", doc_id="d", source="p.pdf", page=5, index=0)
        assert chunk.page_range == (5, 5)
        assert chunk.is_cross_page is False
        assert chunk.page_label() == "第 5 页"
        unknown = Chunk.create(text="无页码", doc_id="d", source="p.pdf", index=0)
        assert unknown.page_label() == "页码未知"

    def test_all_strategies_keep_page_information(self) -> None:
        """三种分块策略都必须保留页码（改造后不得有策略丢字段）。"""
        document = self._doc(["第一页正文内容测试。" * 40, "第二页正文内容测试。" * 40])
        for strategy in ("fixed", "recursive", "semantic"):
            chunks, _stats = split_documents([document], strategy=strategy,
                                             chunk_size=200, overlap=60)
            assert chunks, f"{strategy} 应切出文本块"
            assert all(c.page > 0 for c in chunks), f"{strategy} 丢了页码"
            assert all(c.page_range[0] == c.page for c in chunks), f"{strategy} 区间异常"
