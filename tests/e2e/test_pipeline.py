"""端到端测试（对应方案 5.4.4）：完整链路与边缘场景。

主流程：上传文档 → 构建索引 → 发起对话 → 检索 + 生成 → 返回带引用的答案

使用离线 Embedding 与离线抽取式生成器，因此无需模型、无需网络即可运行。
"""

from __future__ import annotations

import pytest

from src.generation import (
    ExtractiveGenerator,
    NoopClient,
    RagConfig,
    RagPipeline,
    RequestLogger,
    build_qa_prompt,
)
from src.retrieval import build_index, build_retriever


@pytest.fixture()
def indexed(tmp_path, sample_dir):
    """构建好索引的检索器（离线后端）。"""
    store_dir = tmp_path / "vectorstore"
    indexer, stats = build_index(
        [sample_dir], embedder_prefer="hash", strategy="recursive", chunk_size=200,
        store_directory=store_dir,
    )
    retriever = build_retriever(preset="hybrid_rerank", embedder_prefer="hash",
                                store_directory=store_dir, top_k=10, top_n=5)
    retriever.load(store_dir)
    return retriever, indexer, stats


@pytest.fixture()
def pipeline(indexed, tmp_path):
    retriever, _, _ = indexed
    return RagPipeline(
        retriever=retriever,
        llm=ExtractiveGenerator(),
        logger=RequestLogger(tmp_path / "logs" / "req.jsonl"),
        cache_path=tmp_path / "cache" / "c.json",
        config=RagConfig(max_context_tokens=1500),
    )


class TestEndToEnd:
    def test_full_flow_returns_answer_with_citations(self, pipeline: RagPipeline) -> None:
        """上传 → 索引 → 对话 → 带引用答案。"""
        answer = pipeline.ask("这篇论文用了什么数据集？")
        assert answer.answer.strip()
        assert answer.citations, "应返回引用来源"
        assert all(c.source for c in answer.citations)
        assert answer.metrics.total_ms > 0
        assert answer.retrieval is not None

    def test_retrieval_finds_relevant_chunk(self, pipeline: RagPipeline) -> None:
        answer = pipeline.ask("BatchNormalization 的作用是什么？")
        joined = " ".join(h.chunk.text for h in answer.retrieval.hits)
        assert "BatchNormalization" in joined

    def test_citation_indices_align_with_context(self, pipeline: RagPipeline) -> None:
        """引用编号必须与 Prompt 中的资料编号一致。"""
        answer = pipeline.ask("正则化策略有什么作用？")
        assert [c.index for c in answer.citations] == list(
            range(1, len(answer.citations) + 1)
        )

    def test_stream_emits_expected_event_sequence(self, pipeline: RagPipeline) -> None:
        kinds = []
        chunks = []
        final = None
        for event in pipeline.stream("扩散模型的缺点是什么？"):
            kinds.append(event.kind)
            if event.kind == "chunk":
                chunks.append(event.text)
            if event.kind == "done":
                final = event.answer

        assert kinds[0] == "retrieval"
        assert "chunk" in kinds
        assert kinds[-1] == "done"
        assert final is not None
        assert "".join(chunks) == final.answer

    def test_cache_hit_on_repeat_question(self, pipeline: RagPipeline) -> None:
        first = pipeline.ask("用了什么主干网络？")
        second = pipeline.ask("用了什么主干网络？")
        assert first.metrics.cached is False
        assert second.metrics.cached is True
        assert second.answer == first.answer

    def test_request_log_written(self, pipeline: RagPipeline) -> None:
        pipeline.ask("实验结论是什么？")
        records = pipeline.logger.read_all()
        assert len(records) == 1
        assert records[0].question == "实验结论是什么？"
        assert records[0].metrics["total_ms"] > 0

    def test_quality_report_from_logs(self, pipeline: RagPipeline) -> None:
        for question in ("用了什么数据集？", "主干网络是什么？"):
            pipeline.ask(question)
        report = pipeline.quality_report()
        assert report.requests == 2
        assert report.top_score_mean > 0

    def test_incremental_index_skips_unchanged(self, indexed) -> None:
        """重复扫描同一目录时不应产生新增（增量更新的核心保证）。"""
        _, indexer, _ = indexed
        before = indexer.store.size
        stats = indexer.reindex(incremental=True)
        assert stats.chunks_added == 0
        assert stats.documents_unchanged == 2
        assert indexer.store.size == before

    def test_incremental_index_picks_up_new_file(self, indexed, sample_dir) -> None:
        """新增文档只索引新文件，不重建已有内容。"""
        _, indexer, _ = indexed
        before = indexer.store.size
        (sample_dir / "new_paper.md").write_text(
            "# Supervised Contrastive Learning\n\n本文提出一种监督对比学习损失，"
            "在 ImageNet 上优于交叉熵基线。\n",
            encoding="utf-8",
        )
        stats = indexer.reindex(incremental=True)
        assert stats.documents_added == 1
        assert stats.documents_unchanged == 2
        assert stats.chunks_added > 0
        assert indexer.store.size > before


class TestEdgeCases:
    """边缘场景（方案 5.4.4 明确要求）。"""

    def test_empty_knowledge_base_triggers_degradation(self, tmp_path) -> None:
        retriever = build_retriever(preset="hybrid_rerank", embedder_prefer="hash",
                                    store_directory=tmp_path / "empty")
        pipeline = RagPipeline(
            retriever=retriever,
            llm=ExtractiveGenerator(),
            logger=RequestLogger(enabled=False),
            cache_path=tmp_path / "c.json",
        )
        answer = pipeline.ask("量子计算在生物医药中的应用？")
        assert answer.degraded is True
        assert answer.retrieval is not None and answer.retrieval.is_empty
        assert any("未找到相关文档" in n for n in answer.notices)
        assert "未找到相关文档" in answer.answer

    def test_low_relevance_triggers_level_two_degradation(self, indexed, tmp_path) -> None:
        retriever, _, _ = indexed
        pipeline = RagPipeline(
            retriever=retriever,
            llm=ExtractiveGenerator(),
            logger=RequestLogger(enabled=False),
            cache=None,
            config=RagConfig(low_relevance_threshold=0.999, use_cache=False),
        )
        answer = pipeline.ask("这篇论文用了什么数据集？")
        assert answer.degraded is True
        assert any("相关性较低" in n for n in answer.notices)

    def test_model_failure_returns_friendly_message(self, indexed, tmp_path) -> None:
        """三级降级：模型不可用时不能抛异常，要给出可读说明。"""
        retriever, _, _ = indexed
        pipeline = RagPipeline(
            retriever=retriever,
            llm=NoopClient("模拟：Ollama 服务未启动"),
            logger=RequestLogger(enabled=False),
            cache=None,
        )
        answer = pipeline.ask("用了什么数据集？")
        assert "回答生成失败" in answer.answer
        assert "Ollama" in answer.answer
        # 降级时仍把检索到的资料展示给用户
        assert answer.retrieval is not None and answer.retrieval.hits

    def test_fallback_client_is_used_when_primary_fails(self, indexed, tmp_path) -> None:
        retriever, _, _ = indexed
        pipeline = RagPipeline(
            retriever=retriever,
            llm=NoopClient("primary down"),
            fallback_llm=ExtractiveGenerator(),
            logger=RequestLogger(enabled=False),
            cache=None,
        )
        answer = pipeline.ask("用了什么数据集？")
        assert "回答生成失败" not in answer.answer
        assert answer.citations

    def test_empty_question_handled(self, pipeline: RagPipeline) -> None:
        answer = pipeline.ask("   ")
        assert "请输入" in answer.answer

    def test_stream_with_empty_question(self, pipeline: RagPipeline) -> None:
        events = list(pipeline.stream(""))
        assert events[0].kind == "error"

    def test_very_long_question_does_not_crash(self, pipeline: RagPipeline) -> None:
        answer = pipeline.ask("这篇论文用了什么数据集？" * 200)
        assert answer.answer.strip()

    def test_context_budget_limits_prompt_size(self, indexed) -> None:
        """上下文预算收紧时，Prompt 必须随之变小（动态截断生效）。"""
        retriever, _, _ = indexed
        hits = retriever.retrieve("数据集 准确率 主干网络 正则化").hits

        generous = build_qa_prompt("数据集 准确率 主干网络 正则化", hits,
                                  max_context_tokens=5000)
        tight = build_qa_prompt("数据集 准确率 主干网络 正则化", hits,
                                max_context_tokens=80)

        assert tight.estimated_tokens < generous.estimated_tokens
        assert tight.context is not None and generous.context is not None
        assert len(tight.context.used_hits) < len(generous.context.used_hits)

    def test_long_conversation_many_requests(self, pipeline: RagPipeline) -> None:
        """连续多轮请求不应报错，且日志完整记录。"""
        questions = [
            "这篇论文用了什么数据集？",
            "主干网络是什么？",
            "正则化策略有什么作用？",
            "扩散模型的缺点是什么？",
            "BatchNormalization 在哪里用？",
        ]
        answers = [pipeline.ask(q) for q in questions]
        assert all(a.answer.strip() for a in answers)
        assert len(pipeline.logger.read_all()) == len(questions)
