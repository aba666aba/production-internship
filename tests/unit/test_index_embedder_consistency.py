"""单元测试：Embedding 后端选择与「索引维度一致性」护栏。

覆盖两个实测踩过的坑（见 `docs/开发交接指南.md` 第 7.11 节）：

1. **Ollama 服务在、模型没 pull**：``/api/embed`` 返回 404，若只判断"服务可用"
   就会构造出一个注定失败的 Embedder，把整条 RAG 链路拖崩；
2. **索引维度与查询向量维度不一致**：FAISS 只抛一句裸的 ``AssertionError``，
   numpy 后端更糟 —— 静默算错相似度。

测试全部离线：Ollama 探测被 monkeypatch，不依赖本机是否装了 Ollama。
"""

from __future__ import annotations

import numpy as np
import pytest

from src.retrieval import embeddings as embeddings_module
from src.retrieval.embeddings import (
    HashEmbedder,
    OllamaEmbedder,
    get_embedder,
    known_embedding_dimension,
    ollama_model_installed,
)
from src.retrieval.vector_store import (
    NumpyVectorStore,
    check_query_dimension,
    normalize_vectors,
)


@pytest.fixture()
def ollama_fake(monkeypatch):
    """把 Ollama 探测替换成可控的假实现（服务在、模型列表由参数决定）。

    假实现刻意**复刻真实 ``_ollama_list_models`` 的归一化行为**：
    ``bge-large-zh:latest`` 同时收录带标签与不带标签两种写法，
    否则测试会给出与线上不一致的结论。
    """
    state = {"available": True, "models": set()}

    def _list_models(base_url, timeout=0.5):
        if not state["available"]:
            return None
        names = set()
        for name in state["models"]:
            names.add(name)
            names.add(str(name).split(":", 1)[0])
        return names

    monkeypatch.setattr(embeddings_module, "_OLLAMA_STATE", {})
    monkeypatch.setattr(embeddings_module, "_OLLAMA_MODELS_STATE", {})
    monkeypatch.setattr(embeddings_module, "_ollama_list_models", _list_models)
    return state


# --------------------------------------------------------------------------- #
# 坑 1：Ollama 模型是否真的装了
# --------------------------------------------------------------------------- #
class TestOllamaModelInstalled:
    def test_missing_model_is_reported_missing(self, ollama_fake) -> None:
        ollama_fake["models"] = {"qwen2.5:7b"}
        assert ollama_model_installed("bge-large-zh", "http://x") is False

    def test_installed_model_is_found_with_and_without_tag(self, ollama_fake) -> None:
        ollama_fake["models"] = {"bge-large-zh:latest"}
        assert ollama_model_installed("bge-large-zh", "http://x") is True
        assert ollama_model_installed("bge-large-zh:latest", "http://x") is True

    def test_service_down_is_not_installed(self, ollama_fake) -> None:
        ollama_fake["available"] = False
        assert ollama_model_installed("bge-large-zh", "http://x") is False

    def test_known_embedding_dimensions(self, tmp_path) -> None:
        assert known_embedding_dimension("bge-large-zh") == 1024
        assert known_embedding_dimension("bge-large-zh:latest") == 1024
        assert known_embedding_dimension("unknown-model-xyz") == 0
        # 本地目录读取 config.json 的 hidden_size
        (tmp_path / "config.json").write_text('{"hidden_size": 768}', encoding="utf-8")
        assert known_embedding_dimension(str(tmp_path)) == 768


class TestGetEmbedderFallback:
    def test_falls_back_to_hash_when_ollama_lacks_the_model(
        self, ollama_fake, empty_hf_cache, monkeypatch
    ) -> None:
        """服务可用但模型没 pull → 必须降级为离线哈希，而不是返回注定 404 的实现。"""
        ollama_fake["models"] = {"qwen2.5:7b"}
        monkeypatch.setattr(embeddings_module, "transformers_available", lambda: False)
        monkeypatch.setattr(embeddings_module, "sentence_transformers_available", lambda: False)

        embedder = get_embedder("bge-large-zh", base_url="http://x")
        assert isinstance(embedder, HashEmbedder)
        assert embedder.is_semantic is False

    def test_uses_ollama_when_model_is_installed(self, ollama_fake) -> None:
        ollama_fake["models"] = {"bge-large-zh:latest"}
        embedder = get_embedder("bge-large-zh", base_url="http://x")
        assert isinstance(embedder, OllamaEmbedder)

    def test_explicit_prefer_ollama_raises_with_actionable_message(self, ollama_fake) -> None:
        """显式指定 ollama 时不能静默降级 —— 报错要带 `ollama pull` 指引。"""
        ollama_fake["models"] = {"qwen2.5:7b"}
        with pytest.raises(RuntimeError) as excinfo:
            get_embedder("bge-large-zh", prefer="ollama", base_url="http://x")
        assert "ollama pull bge-large-zh" in str(excinfo.value)

    def test_ollama_encode_http_error_explains_the_fix(self, monkeypatch) -> None:
        """即使绕过选择逻辑，OllamaEmbedder 的 404 也要给出可读提示。"""
        import urllib.error

        embedder = OllamaEmbedder(model="bge-large-zh", base_url="http://x")

        def _raise(*args, **kwargs):
            raise urllib.error.HTTPError("http://x/api/embed", 404, "Not Found", None, None)

        monkeypatch.setattr(embeddings_module.urllib.request, "urlopen", _raise)
        with pytest.raises(RuntimeError) as excinfo:
            embedder.encode(["测试"])
        assert "ollama pull bge-large-zh" in str(excinfo.value)


# --------------------------------------------------------------------------- #
# 坑 2：索引维度一致性护栏
# --------------------------------------------------------------------------- #
class TestDimensionGuard:
    def test_check_query_dimension_accepts_matching(self) -> None:
        check_query_dimension(512, np.zeros((1, 512), dtype="float32"))

    def test_check_query_dimension_rejects_mismatch(self) -> None:
        with pytest.raises(ValueError) as excinfo:
            check_query_dimension(512, np.zeros((1, 1024), dtype="float32"), backend="faiss")
        message = str(excinfo.value)
        assert "1024" in message and "512" in message
        assert "build_index.py --rebuild" in message

    def test_check_query_dimension_skips_unknown_dimension(self) -> None:
        # 库维度未知（0）时不阻拦
        check_query_dimension(0, np.zeros((1, 1024), dtype="float32"))

    def test_numpy_store_raises_readable_error_instead_of_wrong_scores(self, sample_chunks) -> None:
        """numpy 后端原本会静默算错相似度，现在必须显式报错。"""
        store = NumpyVectorStore()
        store.add(sample_chunks, np.random.rand(len(sample_chunks), 512).astype("float32"))
        assert store.dimension == 512

        with pytest.raises(ValueError) as excinfo:
            store.search(np.zeros(1024, dtype="float32"), top_k=3)
        assert "build_index.py --rebuild" in str(excinfo.value)

    def test_faiss_store_raises_readable_error(self, sample_chunks) -> None:
        pytest.importorskip("faiss")
        from src.retrieval.vector_store import FaissVectorStore

        store = FaissVectorStore()
        store.add(sample_chunks, np.random.rand(len(sample_chunks), 512).astype("float32"))
        with pytest.raises(ValueError) as excinfo:
            store.search(np.zeros(1024, dtype="float32"), top_k=3)
        assert "维度" in str(excinfo.value)

    def test_matching_dimension_still_returns_hits(self, sample_chunks) -> None:
        store = NumpyVectorStore()
        vectors = normalize_vectors(np.random.rand(len(sample_chunks), 8).astype("float32"))
        store.add(sample_chunks, vectors)
        hits = store.search(vectors[0], top_k=2)
        assert hits and hits[0].chunk.chunk_id == sample_chunks[0].chunk_id
