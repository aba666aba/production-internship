"""单元测试：向量库、Embedding、引用溯源、语义缓存、Prompt 与 RAG 降级链路。"""

from __future__ import annotations

import numpy as np
import pytest
from types import SimpleNamespace

from src.generation.cache import SemanticCache, calibrated_threshold
from src.generation.citation import (
    build_citations,
    filter_citations,
    parse_citation_indices,
    resolve_citations,
    strip_citation_markers,
    validate_citations,
)
from src.generation.llm_client import ExtractiveGenerator, NoopClient, build_llm_client
from src.generation.prompts import build_context, build_degraded_prompt, build_qa_prompt
from src.models import Chunk, RetrievedChunk
from src.retrieval.embeddings import CachedEmbedder, HashEmbedder, get_embedder
from src.retrieval.vector_store import NumpyVectorStore, build_vector_store, normalize_vectors


def _hit(cid: str, text: str, page: int = 1, score: float = 1.0,
         source: str = "paperA.pdf") -> RetrievedChunk:
    return RetrievedChunk(
        chunk=Chunk(chunk_id=cid, text=text, doc_id="d1", source=source, page=page),
        score=score, rank=1, origin="vector",
    )


class TestEmbeddings:
    def test_hash_embedder_is_deterministic(self) -> None:
        embedder = HashEmbedder(dimension=256)
        first = embedder.encode_one("注意力机制")
        second = embedder.encode_one("注意力机制")
        assert np.allclose(first, second)

    def test_vectors_are_normalized(self) -> None:
        embedder = HashEmbedder(dimension=256)
        vectors = embedder.encode(["文本一", "文本二"])
        norms = np.linalg.norm(vectors, axis=1)
        assert np.allclose(norms, 1.0, atol=1e-5)

    def test_identical_text_similarity_is_one(self) -> None:
        embedder = HashEmbedder(dimension=512)
        assert embedder.similarity("扩散模型", "扩散模型") == pytest.approx(1.0, abs=1e-5)

    def test_shared_terms_increase_similarity(self) -> None:
        embedder = HashEmbedder(dimension=512)
        related = embedder.similarity("图像分类的准确率", "图像分类方法的准确率对比")
        unrelated = embedder.similarity("图像分类的准确率", "合同法违约责任条款")
        assert related > unrelated

    def test_empty_text_yields_zero_vector(self) -> None:
        embedder = HashEmbedder(dimension=64)
        vector = embedder.encode_one("")
        assert np.allclose(vector, 0.0)

    def test_auto_selection_returns_usable_embedder(self, empty_hf_cache, monkeypatch) -> None:
        """在"无本地模型、无 Ollama"的隔离环境下，get_embedder 应返回可用的降级后端。

        不隔离会依赖机器真实状态：开发机上 Ollama 可能正在运行、HF 缓存里可能
        已有真实模型，返回的是它们而非哈希后端。
        """
        import src.retrieval.embeddings as embeddings

        monkeypatch.setattr(embeddings, "ollama_available", lambda *a, **k: False)
        embedder = get_embedder("bge-large-zh")
        assert embedder.dimension > 0
        assert embedder.encode_one("tests").shape[0] == embedder.dimension

    def test_auto_selection_prefers_local_model_when_cached(self) -> None:
        """降级链优先级：本地缓存模型 > Ollama > 离线哈希。

        仅在本地缓存确实存在时断言"用了真实语义模型"。不假设 Ollama 里有
        embedding 模型 —— 开发机的 Ollama 可能只装了生成模型。
        """
        import src.retrieval.embeddings as embeddings

        if not embeddings.model_available_locally("BAAI/bge-small-zh-v1.5"):
            pytest.skip("本机未缓存 BAAI/bge-small-zh-v1.5")
        embedder = get_embedder("BAAI/bge-small-zh-v1.5")
        assert embedder.is_semantic is True, "有本地语义模型时不应降级"
        assert embedder.dimension == 512

    def test_fallback_reason_includes_real_load_error(self, monkeypatch) -> None:
        """加载语义模型失败时，降级提示必须带上**真实异常**，不能只说"已降级"。

        踩坑背景：早先这里 `except Exception:` 直接吞掉异常，只留下一行"已降级为哈希"。
        结果在云端排查 Embedding 不生效时，只能自己另写脚本打印堆栈才定位到
        （真实原因是 torch 版本低于 transformers 的要求）。降级行为要保留，
        但**原因必须可见**。
        """
        import src.retrieval.embeddings as embeddings

        def boom(*args, **kwargs):
            raise RuntimeError("模拟加载失败：transformers 需要 torch>=2.5")

        monkeypatch.setattr(embeddings, "TransformersEmbedder", boom)
        # 关掉 sentence-transformers 分支：否则它会去 HF 拉权重，
        # 在无外网的 CI 上抛 OSError 并覆盖掉这里的模拟异常，
        # 测试结果就变成"取决于跑测的机器有没有网"。
        monkeypatch.setattr(embeddings, "sentence_transformers_available", lambda: False)
        monkeypatch.setattr(embeddings, "ollama_available", lambda *a, **k: False)
        monkeypatch.setattr(embeddings, "transformers_available", lambda: True)
        monkeypatch.setattr(embeddings, "model_available_locally", lambda *a, **k: True)
        monkeypatch.setattr(embeddings, "_FALLBACK_WARNED", False)
        monkeypatch.setattr(embeddings, "_MIRROR_STATE",
                            {"resolved": True, "endpoint": None})

        captured: list[str] = []
        monkeypatch.setattr(embeddings, "_warn_fallback_once",
                            lambda reason: captured.append(reason))

        embedder = embeddings.get_embedder("BAAI/does-not-matter", prefer="local")
        assert embedder.is_semantic is False, "加载失败应降级为哈希后端"
        assert captured, "应触发一次降级提示"
        assert "模拟加载失败" in captured[0], f"提示里必须包含真实异常：{captured[0]}"
        assert "RuntimeError" in captured[0], f"提示里应包含异常类型：{captured[0]}"

    def test_cached_embedder_hits_cache(self) -> None:
        cached = CachedEmbedder(HashEmbedder(dimension=128))
        cached.encode(["同一段文本"])
        cached.encode(["同一段文本"])
        assert cached.stats["hits"] == 1
        assert cached.stats["hit_rate"] == pytest.approx(0.5)

    def test_calibrated_threshold_lowers_for_hash_embedder(self) -> None:
        assert calibrated_threshold(HashEmbedder()) == 0.72
        assert calibrated_threshold(HashEmbedder(), 0.5) == 0.5

        class SemanticEmbedder(HashEmbedder):
            is_semantic = True

        assert calibrated_threshold(SemanticEmbedder(), 0.92) == 0.92


class TestGenerationParameters:
    """生成参数（Temperature / Top-p / Top-k）必须真的传到 LLM 请求。

    踩坑背景：评测脚本早先只设 `TEMPERATURE` / `TOP_P` 环境变量，而
    ① `src.config.settings` 是**模块导入时构造的单例**，之后改环境变量不影响它；
    ② `RagPipeline` 用的是 `RagConfig` 自己的默认值。
    结果"参数对比实验"的三组配置实际跑的是同一套参数，数据全部无效。
    这组测试从两个方向锁死：配置字段存在 + 参数确实传到客户端。
    """

    def test_rag_config_exposes_three_sampling_params(self) -> None:
        from src.generation.rag_chain import RagConfig

        config = RagConfig(temperature=0.7, top_p=0.5, top_k=7)
        assert config.temperature == 0.7
        assert config.top_p == 0.5
        assert config.top_k == 7
        dumped = config.to_dict()
        for key in ("temperature", "top_p", "top_k"):
            assert key in dumped, f"to_dict 必须暴露 {key}，便于实验记录"

    def test_params_reach_llm_client(self, tmp_path) -> None:
        """RagPipeline.ask() 必须把三个采样参数透传给 LLM 客户端。"""
        from src.generation.llm_client import GenerationState

        from src.generation.rag_chain import RagConfig, RagPipeline
        from src.models import Chunk, RetrievalResult, RetrievedChunk

        captured: dict = {}

        class SpyClient:
            name = "spy"

            def is_available(self) -> bool:
                return True

            def describe(self) -> dict:
                return {"name": "spy"}

            def stream(self, messages, **kwargs):
                captured.update(kwargs)
                state = GenerationState(model="spy")

                def iterator():
                    state.append("答案 [1]")
                    yield "答案 [1]"

                return iterator(), state

        chunk = Chunk(chunk_id="c1", text="注意力机制用于图像分类。", doc_id="d1",
                      source="测试.pdf", page=1)
        hit = RetrievedChunk(chunk=chunk, score=0.9, rank=1, origin="vector")

        class StubRetriever:
            embedder = HashEmbedder(dimension=64)
            config = type("Cfg", (), {"use_reranker": True})()
            reranker = type("Reranker", (), {"enabled": True, "name": "stub"})()

            def retrieve(self, query, top_n=None):
                return RetrievalResult(query=query, hits=[hit], top_score=0.9,
                                       latency_ms=1.0)

            class _Store:
                def all_chunks(self):
                    return [chunk]

            store = _Store()

        pipeline = RagPipeline(
            retriever=StubRetriever(),
            llm=SpyClient(),
            config=RagConfig(temperature=0.7, top_p=0.5, top_k=7, use_cache=False),
            cache_path=tmp_path / "cache.json",
        )
        pipeline.ask("注意力机制有什么用？")

        assert captured.get("temperature") == 0.7, captured
        assert captured.get("top_p") == 0.5, captured
        assert captured.get("top_k") == 7, captured

    def test_settings_reload_picks_up_env_override(self, monkeypatch) -> None:
        """环境变量 → load_settings() 的覆盖路径必须有效（评测脚本依赖它）。"""
        from src.config import load_settings

        monkeypatch.setenv("TEMPERATURE", "0.66")
        monkeypatch.setenv("TOP_P", "0.44")
        monkeypatch.setenv("TOP_K_GEN", "9")
        model = load_settings().model
        assert model.temperature == pytest.approx(0.66)
        assert model.top_p == pytest.approx(0.44)
        assert model.top_k == 9


class TestVectorStore:
    @pytest.fixture()
    def store_and_chunks(self):
        store = NumpyVectorStore()
        embedder = HashEmbedder(dimension=128)
        chunks = [
            Chunk(chunk_id=f"c{i}", text=text, doc_id="d1" if i < 3 else "d2",
                  source="s.pdf", page=i, index=i)
            for i, text in enumerate([
                "图像分类的注意力机制",
                "正则化缓解过拟合",
                "扩散模型的去噪过程",
                "自监督对比学习",
            ])
        ]
        store.add(chunks, embedder.encode([c.text for c in chunks]))
        return store, chunks, embedder

    def test_add_and_size(self, store_and_chunks) -> None:
        store, chunks, _ = store_and_chunks
        assert store.size == len(chunks)
        assert store.dimension == 128

    def test_duplicate_add_is_skipped(self, store_and_chunks) -> None:
        store, chunks, embedder = store_and_chunks
        assert store.add(chunks, embedder.encode([c.text for c in chunks])) == 0

    def test_search_returns_best_match_first(self, store_and_chunks) -> None:
        store, _, embedder = store_and_chunks
        hits = store.search(embedder.encode_one("过拟合 正则化"), top_k=2)
        assert hits
        assert "过拟合" in hits[0].chunk.text
        assert hits[0].rank == 1

    def test_search_on_empty_store(self) -> None:
        store = NumpyVectorStore()
        assert store.search(np.zeros(8, dtype="float32"), top_k=3) == []

    def test_dimension_mismatch_raises(self, store_and_chunks) -> None:
        store, _, _ = store_and_chunks
        with pytest.raises(ValueError, match="维度不一致"):
            store.add([Chunk(chunk_id="x", text="t")], np.zeros((1, 64), dtype="float32"))

    def test_vector_count_mismatch_raises(self) -> None:
        store = NumpyVectorStore()
        with pytest.raises(ValueError, match="不匹配"):
            store.add([Chunk(chunk_id="a", text="t")], np.zeros((2, 8), dtype="float32"))

    def test_persistence_roundtrip(self, store_and_chunks, tmp_path) -> None:
        store, chunks, embedder = store_and_chunks
        store.save(tmp_path)
        reloaded = build_vector_store("numpy")
        reloaded.load(tmp_path)
        assert reloaded.size == len(chunks)
        assert reloaded.dimension == store.dimension
        before = store.search(embedder.encode_one("对比学习"), top_k=1)[0].chunk.chunk_id
        after = reloaded.search(embedder.encode_one("对比学习"), top_k=1)[0].chunk.chunk_id
        assert before == after

    def test_delete_document(self, store_and_chunks) -> None:
        store, _, _ = store_and_chunks
        assert store.delete_document("d2") == 1
        assert all(c.doc_id != "d2" for c in store.all_chunks())
        assert store.size == 3

    def test_faiss_backend_matches_numpy(self, store_and_chunks) -> None:
        """FAISS 后端与 numpy 参考实现的结果应一致。"""
        store, chunks, embedder = store_and_chunks
        faiss_store = build_vector_store("faiss")
        faiss_store.add(chunks, embedder.encode([c.text for c in chunks]))

        query = embedder.encode_one("扩散模型 去噪")
        numpy_ids = [h.chunk.chunk_id for h in store.search(query, top_k=3)]
        faiss_ids = [h.chunk.chunk_id for h in faiss_store.search(query, top_k=3)]
        assert numpy_ids == faiss_ids

    def test_faiss_incremental_add_keeps_index_consistent(self, store_and_chunks) -> None:
        """增量新增后 FAISS 的 ID 映射不能错位（曾出现过该 bug）。"""
        faiss_store = build_vector_store("faiss")
        embedder = HashEmbedder(dimension=128)
        first = [Chunk(chunk_id="a", text="图像分类")]
        second = [Chunk(chunk_id="b", text="扩散模型生成")]

        faiss_store.add(first, embedder.encode([c.text for c in first]))
        faiss_store.add(second, embedder.encode([c.text for c in second]))

        assert faiss_store.size == 2
        hit = faiss_store.search(embedder.encode_one("扩散模型生成"), top_k=1)[0]
        assert hit.chunk.chunk_id == "b"

    def test_normalize_vectors(self) -> None:
        vectors = normalize_vectors(np.array([[3.0, 4.0]], dtype="float32"))
        assert np.allclose(np.linalg.norm(vectors), 1.0)


class TestCitations:
    def test_parse_single_and_groups(self) -> None:
        assert parse_citation_indices("结论一[1]，结论二[2][3]") == [1, 2, 3]
        assert parse_citation_indices("合并写法[1,2]与范围[4-6]") == [1, 2, 4, 5, 6]

    def test_parse_deduplicates_and_orders(self) -> None:
        assert parse_citation_indices("[3] 然后 [1] 再 [3]") == [3, 1]

    def test_parse_ignores_non_numeric_brackets(self) -> None:
        assert parse_citation_indices("见表[表1]与公式") == []

    def test_build_citations_maps_page_and_source(self) -> None:
        citations = build_citations([
            _hit("c1", "注意力机制很好", page=3, source="papers/A.pdf"),
            _hit("c2", "正则化策略", page=7, source="papers/B.pdf"),
        ])
        assert [c.index for c in citations] == [1, 2]
        assert citations[0].label() == "A.pdf 第 3 页"
        assert citations[1].page == 7

    def test_label_without_page(self) -> None:
        assert build_citations([_hit("c1", "text", page=0, source="a/b/note.md")])[0].label() \
            == "note.md"

    def test_resolve_marks_invalid_indices(self) -> None:
        citations = build_citations([_hit("c1", "注意力机制在图像分类中效果显著")])
        report = resolve_citations("结论[1]，另一个结论[9]", citations)
        assert report.invalid_indices == [9]
        assert 1 in report.cited_indices

    def test_resolve_reports_uncited(self) -> None:
        citations = build_citations([_hit("c1", "甲"), _hit("c2", "乙")])
        report = resolve_citations("只用了第一条[1]", citations)
        assert report.uncited == [2]

    def test_resolve_coverage_counts(self) -> None:
        citations = build_citations([_hit("c1", "注意力机制在图像分类任务上表现良好")])
        report = resolve_citations(
            "第一个结论有引用标注[1]。第二个结论没有标注引用。", citations
        )
        assert report.total_cited_sentences >= 1
        assert 0 < report.citation_coverage <= 1.0

    def test_validate_flags_mismatched_citation(self) -> None:
        citations = build_citations([_hit("c1", "图像分类的注意力机制与准确率提升")])
        suspicious = validate_citations(
            "合同法中违约责任条款的规定十分明确[1]", citations, similarity_threshold=0.2
        )
        assert suspicious
        assert suspicious[0]["reason"].startswith("引用内容")

    def test_strip_citation_markers(self) -> None:
        assert strip_citation_markers("结论[1][2]如下") == "结论如下"

    def test_filter_drops_low_score_noise(self) -> None:
        """相关性极低的条目只会污染来源列表，应被剔除。"""
        citations = build_citations([
            _hit("c1", "注意力机制", page=1, score=0.87),
            _hit("c2", "噪声条目", page=9, score=0.0049),
            _hit("c3", "也是噪声", page=11, score=0.0014),
        ])
        kept = filter_citations(citations, min_score=0.05)
        assert [c.chunk_id for c in kept] == ["c1"]

    def test_filter_dedupes_same_page_keeping_best(self) -> None:
        """同一文档同一页被多次命中时，只保留分数最高的一条。"""
        citations = build_citations([
            _hit("c1", "低分同页", page=37, score=0.28),
            _hit("c2", "高分同页", page=37, score=0.75),
            _hit("c3", "另一页", page=38, score=0.60),
        ])
        kept = filter_citations(citations, min_score=0.05)
        assert [c.chunk_id for c in kept] == ["c2", "c3"]

    def test_filter_preserves_indices(self) -> None:
        """编号不能重排：答案正文的 [n] 与编号一一对应，重排会让引用指向错误来源。"""
        citations = build_citations([
            _hit("c1", "删掉这条", page=9, score=0.001),
            _hit("c2", "保留这条", page=10, score=0.90),
        ])
        kept = filter_citations(citations, min_score=0.05)
        assert [c.index for c in kept] == [2]
        assert kept[0].chunk_id == "c2"

    def test_filter_can_be_disabled(self) -> None:
        """min_score=0 时退回旧行为：不丢弃任何条目。"""
        citations = build_citations([
            _hit("c1", "甲", page=1, score=0.001),
            _hit("c2", "乙", page=2, score=0.002),
        ])
        assert len(filter_citations(citations, min_score=0.0, dedupe_page=False)) == 2


class TestCitationQualityWiring:
    """引用质量结果必须真的传到 RagAnswer，而不只是写进一句提示文本。"""

    @staticmethod
    def _pipeline(validate: bool = True):
        from src.generation.rag_chain import RagConfig, RagPipeline

        owner = SimpleNamespace(
            config=RagConfig(validate_citations=validate, citation_min_score=0.05),
            llm=SimpleNamespace(name="fake"),
        )
        return RagPipeline, owner

    @staticmethod
    def _retrieval(query: str):
        from src.models import RetrievalResult

        return RetrievalResult(query=query, hits=[], top_score=0.5)

    def test_finalize_exposes_suspicious_details(self) -> None:
        """引用与内容对不上时，明细要落在 RagAnswer.suspicious 上。"""
        RagPipeline, owner = self._pipeline()
        citations = build_citations([_hit("c1", "图像分类的注意力机制与准确率提升", score=0.9)])
        state = SimpleNamespace(
            text="合同法中违约责任条款的规定十分明确[1]", elapsed_ms=1.0,
            prompt_tokens=1, completion_tokens=1, model="fake",
        )

        answer = RagPipeline._collect(
            owner, state, SimpleNamespace(estimated_tokens=1), citations, [],
            self._retrieval("q"), cached=False, degraded=False, retrieval_ms=0.0,
        )

        assert answer.suspicious, "可疑引用明细丢失了"
        # 合并后引用流水线是「先校正（realign）→ 再语义校验（validate）」，
        # 因此第一个明细可能来自 realign（"未找到与句子内容重叠足够的资料"），
        # 也可能来自 validate（"引用内容与被引资料重叠度过低"）—— 两者都算正确，
        # 这里只要求明细里出现与"引用/来源"相关的判定，且结构可读。
        reasons = " ".join(item["reason"] for item in answer.suspicious)
        assert ("引用内容" in reasons) or ("未找到与句子内容重叠" in reasons), reasons
        # 明细可通过 to_dict 传递给上游（工具 metadata / 前端 / 评测）
        assert answer.to_dict()["suspicious"] == answer.suspicious

    def test_finalize_filters_noise_citations(self) -> None:
        """低于下限的噪声引用不进最终引用列表，并留下提示。"""
        RagPipeline, owner = self._pipeline(validate=False)
        citations = build_citations([
            _hit("c1", "相关内容", page=1, score=0.80),
            _hit("c2", "噪声条目", page=9, score=0.004),
        ])
        state = SimpleNamespace(
            text="结论[1][2]", elapsed_ms=1.0,
            prompt_tokens=1, completion_tokens=1, model="fake",
        )

        answer = RagPipeline._collect(
            owner, state, SimpleNamespace(estimated_tokens=1), citations, [],
            self._retrieval("q"), cached=False, degraded=False, retrieval_ms=0.0,
        )

        assert [c.chunk_id for c in answer.citations] == ["c1"]
        assert any("已过滤" in n for n in answer.notices)

    def test_finalize_without_suspicious_stays_empty(self) -> None:
        """引用对得上时不应误报，保持向后兼容。"""
        RagPipeline, owner = self._pipeline()
        citations = build_citations([_hit("c1", "注意力机制在图像分类任务上效果良好", score=0.9)])
        state = SimpleNamespace(
            text="注意力机制在图像分类任务上效果良好[1]", elapsed_ms=1.0,
            prompt_tokens=1, completion_tokens=1, model="fake",
        )

        answer = RagPipeline._collect(
            owner, state, SimpleNamespace(estimated_tokens=1), citations, [],
            self._retrieval("q"), cached=False, degraded=False, retrieval_ms=0.0,
        )

        assert answer.suspicious == []

    def test_finalize_filters_even_when_degraded(self) -> None:
        """降级（相关性低）路径也必须过滤引用——实测此时噪声引用最多。

        旧实现把过滤和解析一起放在 ``if not degraded`` 分支里，导致
        「Top-1 仅 0.15、其余条目 0.0014」这种最需要清理的场景反而完全不清理。
        """
        RagPipeline, owner = self._pipeline(validate=False)
        citations = build_citations([
            _hit("c1", "还过得去的资料", page=1, score=0.15),
            _hit("c2", "纯噪声", page=9, score=0.004),
            _hit("c3", "也是噪声", page=11, score=0.0014),
        ])
        state = SimpleNamespace(
            text="某个结论[1]", elapsed_ms=1.0,
            prompt_tokens=1, completion_tokens=1, model="fake",
        )

        answer = RagPipeline._collect(
            owner, state, SimpleNamespace(estimated_tokens=1), citations, [],
            self._retrieval("q"), cached=False, degraded=True, retrieval_ms=0.0,
        )

        assert [c.chunk_id for c in answer.citations] == ["c1"]
        assert any("已过滤 2 条" in n for n in answer.notices)

    def test_cache_hit_filters_stale_noise(self) -> None:
        """缓存命中分支也必须过滤引用。

        缓存条目可能是过滤逻辑上线之前写入的（引用了大量低分噪声），
        若命中分支直接返回，脏引用会绕过过滤一直出现在答案里。
        """
        from src.generation.cache import CacheEntry
        from src.generation.rag_chain import RagConfig, RagPipeline
        from src.models import RetrievalResult

        stale = CacheEntry(
            key="k1",
            query="什么是BatchNormalization",
            answer="结论[1][2]",
            citations=[
                {"index": 1, "chunk_id": "c1", "source": "p.pdf", "page": 42,
                 "snippet": "还算相关", "score": 0.1557},
                {"index": 2, "chunk_id": "c2", "source": "p.pdf", "page": 155,
                 "snippet": "纯噪声", "score": 0.0049},
            ],
            retrieval=None,
        )
        stale.similarity = 1.0

        class FakeCache:
            @staticmethod
            def get(_query: str):
                return stale

        owner = SimpleNamespace(
            config=RagConfig(citation_min_score=0.05, use_cache=True),
            llm=SimpleNamespace(name="fake"),
            cache=FakeCache(),
            logger=SimpleNamespace(log_answer=lambda *a, **k: None),
            retriever=SimpleNamespace(
                retrieve=lambda q: RetrievalResult(query=q, hits=[], top_score=1.0)
            ),
        )

        answer = RagPipeline.ask(owner, "什么是BatchNormalization", session_id="s")

        assert [c.chunk_id for c in answer.citations] == ["c1"]
        assert any("命中语义缓存" in n for n in answer.notices)
        assert any("已过滤 1 条" in n for n in answer.notices)


class TestPrompts:
    def test_qa_prompt_contains_all_four_parts(self) -> None:
        prompt = build_qa_prompt("用了什么数据集？", [_hit("c1", "在 ImageNet 上评估", page=2)])
        assert "【资料】" in prompt.user
        assert "【用户问题】" in prompt.user
        assert "【输出格式要求】" in prompt.user
        assert prompt.system.strip()
        assert "ImageNet" in prompt.user
        assert "第 2 页" in prompt.user

    def test_context_truncates_by_token_budget(self) -> None:
        hits = [_hit(f"c{i}", "很长的内容。" * 200) for i in range(5)]
        context = build_context(hits, max_tokens=200)
        assert context.tokens <= 200
        assert context.dropped > 0 or context.truncated

    def test_context_respects_max_chunks(self) -> None:
        hits = [_hit(f"c{i}", f"第 {i} 条内容") for i in range(6)]
        context = build_context(hits, max_tokens=5000, max_chunks=3)
        assert len(context.used_hits) == 3

    def test_context_strips_markdown_noise(self) -> None:
        context = build_context([_hit("c1", "## Results\n| a | b |\n实际结论如下。")])
        assert "## Results" not in context.text
        assert "| a | b |" not in context.text
        assert "实际结论如下" in context.text

    def test_degraded_prompt_marks_degradation(self) -> None:
        prompt = build_degraded_prompt("量子计算的应用？")
        assert prompt.degraded is True
        assert "未找到相关文档" in prompt.user
        assert "量子计算的应用？" in prompt.user

    def test_prompt_to_messages(self) -> None:
        messages = build_qa_prompt("问题", [_hit("c1", "资料")]).to_messages()
        assert [m["role"] for m in messages] == ["system", "user"]

    def test_prompt_dict_reports_context_stats(self) -> None:
        payload = build_qa_prompt("问题", [_hit("c1", "资料")]).to_dict()
        assert payload["context_chunks"] == 1
        assert payload["estimated_tokens"] > 0


class TestSemanticCache:
    @pytest.fixture()
    def cache(self, tmp_path) -> SemanticCache:
        return SemanticCache(HashEmbedder(dimension=512), threshold=0.8,
                             path=tmp_path / "cache.json")

    def test_hit_on_identical_question(self, cache: SemanticCache) -> None:
        cache.put("这篇论文用了什么数据集？", "在 ImageNet 上评估。")
        entry = cache.get("这篇论文用了什么数据集？")
        assert entry is not None
        assert entry.answer.startswith("在 ImageNet")

    def test_miss_on_unrelated_question(self, cache: SemanticCache) -> None:
        cache.put("这篇论文用了什么数据集？", "在 ImageNet 上评估。")
        assert cache.get("合同法违约责任如何认定？") is None

    def test_empty_answer_not_cached(self, cache: SemanticCache) -> None:
        cache.put("问题", "   ")
        assert cache.stats["entries"] == 0

    def test_lru_eviction(self, tmp_path) -> None:
        cache = SemanticCache(HashEmbedder(dimension=128), threshold=0.8, capacity=2,
                              path=tmp_path / "c.json")
        cache.put("问题一", "答案一")
        cache.put("问题二", "答案二")
        cache.put("问题三", "答案三")
        assert cache.stats["entries"] == 2

    def test_index_fingerprint_invalidation(self, tmp_path) -> None:
        cache = SemanticCache(HashEmbedder(dimension=128), threshold=0.8,
                              index_fingerprint="old", path=tmp_path / "c.json")
        cache.put("问题", "答案")
        cache.index_fingerprint = "new"
        cache.invalidate(index_fingerprint="new")
        assert cache.get("问题") is None

    def test_persistence_roundtrip(self, tmp_path) -> None:
        path = tmp_path / "c.json"
        cache = SemanticCache(HashEmbedder(dimension=256), threshold=0.8, path=path)
        cache.put("扩散模型的采样速度如何？", "需要约 1000 步去噪。")

        reloaded = SemanticCache(HashEmbedder(dimension=256), threshold=0.8, path=path)
        entry = reloaded.get("扩散模型的采样速度如何？")
        assert entry is not None
        assert "1000 步" in entry.answer

    def test_stats_track_hit_rate(self, cache: SemanticCache) -> None:
        cache.put("问题", "答案")
        cache.get("问题")
        cache.get("完全不相关的问题甲乙丙")
        stats = cache.stats
        assert stats["hits"] == 1
        assert stats["misses"] == 1
        assert stats["hit_rate"] == pytest.approx(0.5)


class TestLLMClients:
    def test_extractive_generator_uses_only_given_context(self) -> None:
        prompt = build_qa_prompt("这篇论文用了什么数据集？", [
            _hit("c1", "本文在 ImageNet 数据集上达到 85.2% 的 Top-1 准确率。", page=1),
        ])
        output = ExtractiveGenerator().generate(prompt.to_messages())
        assert "ImageNet" in output.text
        assert "[1]" in output.text

    def test_extractive_generator_handles_no_context(self) -> None:
        prompt = build_degraded_prompt("量子计算的应用？")
        output = ExtractiveGenerator().generate(prompt.to_messages())
        assert "未找到相关文档" in output.text

    def test_extractive_generator_excludes_prompt_boilerplate(self) -> None:
        """不得把 Prompt 自身的说明文字（输出格式要求）当成答案内容。"""
        prompt = build_qa_prompt("数据集是什么？", [_hit("c1", "本文在 ImageNet 上评估。")])
        output = ExtractiveGenerator().generate(prompt.to_messages())
        assert "输出格式要求" not in output.text
        assert "不要以" not in output.text

    def test_noop_client_raises(self) -> None:
        from src.generation.llm_client import LLMError

        with pytest.raises(LLMError):
            NoopClient().generate([{"role": "user", "content": "hi"}])

    def test_factory_falls_back_to_extractive_offline(self) -> None:
        client = build_llm_client("extractive")
        assert isinstance(client, ExtractiveGenerator)

    def test_stream_yields_multiple_chunks(self) -> None:
        prompt = build_qa_prompt("数据集？", [_hit("c1", "本文在 ImageNet 上评估准确率。")])
        iterator, state = ExtractiveGenerator().stream(prompt.to_messages())
        pieces = list(iterator)
        assert len(pieces) >= 1
        assert "".join(pieces) == state.text
        assert state.finish_reason == "stop"
