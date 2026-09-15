"""单元测试：本地语义模型后端与"不静默下载"契约（模块一 5.1.3）。"""

from __future__ import annotations

import os

import numpy as np
import pytest

from src.retrieval.embeddings import (
    HashEmbedder,
    TransformersEmbedder,
    device_report,
    model_available_locally,
    resolve_device,
)


class TestDeviceDetection:
    def test_resolve_device_returns_known_value(self) -> None:
        assert resolve_device() in {"cuda", "mps", "cpu", "cuda:0"}

    def test_explicit_device_is_respected(self) -> None:
        assert resolve_device("cpu") == "cpu"

    def test_device_report_has_required_fields(self) -> None:
        report = device_report()
        for key in ("device", "torch", "transformers", "sentence_transformers"):
            assert key in report


class TestModelAvailability:
    def test_unknown_model_reports_unavailable(self) -> None:
        assert model_available_locally("definitely/not-a-real-model-xyz") is False

    def test_empty_model(self) -> None:
        assert model_available_locally("") is False

    def test_local_directory_without_weights_is_unavailable(self, tmp_path) -> None:
        """只放了 config.json 的目录不能被判定为可用。"""
        (tmp_path / "config.json").write_text("{}", encoding="utf-8")
        assert model_available_locally(str(tmp_path)) is False

    def test_local_directory_with_weights_is_available(self, tmp_path) -> None:
        (tmp_path / "config.json").write_text("{}", encoding="utf-8")
        (tmp_path / "model.safetensors").write_bytes(b"\x00" * 16)
        assert model_available_locally(str(tmp_path)) is True

    def test_cache_layout_without_weights_is_unavailable(self, tmp_path, monkeypatch) -> None:
        """HuggingFace 缓存里只有 config.json（下载中断）也应判为不可用。"""
        monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path))
        snapshot = tmp_path / "models--org--name" / "snapshots" / "abc"
        snapshot.mkdir(parents=True)
        (snapshot / "config.json").write_text("{}", encoding="utf-8")
        assert model_available_locally("org/name") is False

    def test_cache_layout_with_weights_is_available(self, tmp_path, monkeypatch) -> None:
        monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path))
        snapshot = tmp_path / "models--org--name" / "snapshots" / "abc"
        snapshot.mkdir(parents=True)
        (snapshot / "config.json").write_text("{}", encoding="utf-8")
        (snapshot / "model.safetensors").write_bytes(b"\x00" * 16)
        assert model_available_locally("org/name") is True


class TestNoSilentDownload:
    """默认路径不得触发模型下载（否则一次普通调用会卡在数 GB 下载上）。

    注意：``get_embedder`` 的标准降级链是 **本地语义模型 → Ollama → 离线哈希**。
    因此"降级到哈希"的用例必须同时隔离 Ollama —— 开发机上 Ollama 服务可能在
    运行，此时返回 OllamaEmbedder 是**正确行为**，不是缺陷。
    """

    @pytest.fixture()
    def no_backends(self, empty_hf_cache, monkeypatch):
        """隔离 Ollama，模拟"既无本地模型、也无 Ollama"的环境。"""
        import src.retrieval.embeddings as embeddings

        monkeypatch.setattr(embeddings, "ollama_available", lambda *a, **k: False)
        return empty_hf_cache

    def test_get_embedder_does_not_download_by_default(self, no_backends) -> None:
        from src.retrieval import get_embedder

        embedder = get_embedder("definitely/not-a-real-model-xyz")
        assert isinstance(embedder, HashEmbedder), "缺模型时应降级为哈希 Embedding"

    def test_get_embedder_raises_when_fallback_disabled(self, no_backends) -> None:
        from src.retrieval import get_embedder

        with pytest.raises(RuntimeError, match="无可用 Embedding 后端"):
            get_embedder("definitely/not-a-real-model-xyz", allow_hash_fallback=False)

    def test_build_reranker_falls_back_to_lexical(self, empty_hf_cache) -> None:
        from src.retrieval import build_reranker

        reranker = build_reranker("definitely/not-a-real-model-xyz")
        assert reranker.name == "lexical"

    def test_build_reranker_raises_when_cross_encoder_required(self, empty_hf_cache) -> None:
        from src.retrieval import build_reranker

        with pytest.raises(RuntimeError, match="交叉编码器"):
            build_reranker("definitely/not-a-real-model-xyz", prefer="cross")

    def test_cached_model_is_used_when_available(self) -> None:
        """反向用例：本地确有真实模型时应使用它而非降级。

        否则"降级判断写反"这类缺陷不会被发现。
        """
        if not model_available_locally("BAAI/bge-small-zh-v1.5"):
            pytest.skip("本机未缓存 BAAI/bge-small-zh-v1.5")
        from src.retrieval import get_embedder

        embedder = get_embedder("BAAI/bge-small-zh-v1.5")
        assert embedder.is_semantic is True
        assert embedder.dimension == 512


@pytest.mark.skipif(
    not model_available_locally("BAAI/bge-small-zh-v1.5"),
    reason="需要本地已缓存 BAAI/bge-small-zh-v1.5（python -m scripts.fetch_models --small）",
)
class TestTransformersEmbedder:
    """真实语义模型测试（仅在模型已缓存时运行）。"""

    @pytest.fixture(scope="class")
    def embedder(self):
        return TransformersEmbedder("BAAI/bge-small-zh-v1.5", device="cpu", batch_size=8)

    def test_dimension_and_semantic_flag(self, embedder) -> None:
        assert embedder.dimension == 512
        assert embedder.is_semantic is True

    def test_vectors_are_normalized(self, embedder) -> None:
        vectors = embedder.encode(["注意力机制", "扩散模型"])
        assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-4)

    def test_identical_text_similarity_is_one(self, embedder) -> None:
        assert embedder.similarity("图像分类", "图像分类") == pytest.approx(1.0, abs=1e-3)

    def test_related_more_similar_than_unrelated(self, embedder) -> None:
        """语义模型应把同主题文本判得更相似（哈希 Embedding 做不到）。"""
        related = embedder.similarity(
            "这篇论文用了什么数据集",
            "该工作是在哪个数据集上评估的",
        )
        unrelated = embedder.similarity(
            "这篇论文用了什么数据集",
            "混凝土抗压强度的测试方法",
        )
        assert related > unrelated, f"related={related:.4f} unrelated={unrelated:.4f}"

    def test_describe_reports_backend_details(self, embedder) -> None:
        info = embedder.describe()
        assert info["backend"] == "transformers"
        assert info["pooling"] in ("cls", "mean")
        assert "device" in info
