"""Embedding 适配层（模块一 5.1.3）。

对应方案要求"接入 Embedding 模型（对比 bge-large-zh、m3e-base 的效果与速度）"。

本层提供统一的 ``Embedder`` 接口与四种实现，按环境自动降级：

======================  ==================================================
实现                     说明
======================  ==================================================
SentenceTransformerEmbedder  本地 bge-large-zh / m3e-base（需 sentence-transformers）
OllamaEmbedder               本地 Ollama 服务（需运行 Ollama）
OpenAICompatEmbedder         云端 OpenAI 兼容接口（如阿里云 DashScope）
HashEmbedder                 纯离线确定性特征哈希，**零依赖，永远可用**
======================  ==================================================

``HashEmbedder`` 的存在不是权宜之计：它让检索层的全部逻辑（RRF 融合、
Reranker 接口、指标评测）在没有模型、没有网络的环境下依然可以被完整
测试与验证，也便于课堂上先讲算法、再换模型。
"""

from __future__ import annotations

import hashlib
import json
import math
import threading
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from src.text_utils import char_ngrams, normalize_text, tokenize


class Embedder(ABC):
    """Embedding 统一接口。"""

    #: 模型标识，用于缓存键与实验记录
    name: str = "base"
    #: 是否为「语义」模型。HashEmbedder 为 False，表示只能做词形匹配
    is_semantic: bool = True

    @property
    @abstractmethod
    def dimension(self) -> int:
        """向量维度。"""

    @abstractmethod
    def encode(self, texts: Sequence[str]) -> np.ndarray:
        """把文本编码为 L2 归一化后的向量矩阵，形状 (n, dim)。"""

    def encode_one(self, text: str) -> np.ndarray:
        return self.encode([text])[0]

    def similarity(self, a: str, b: str) -> float:
        """两段文本的余弦相似度（向量已归一化，点积即余弦）。"""
        vectors = self.encode([a, b])
        return float(np.dot(vectors[0], vectors[1]))

    def describe(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "dimension": self.dimension,
            "is_semantic": self.is_semantic,
        }


# --------------------------------------------------------------------------- #
# 实现一：纯离线确定性哈希 Embedding
# --------------------------------------------------------------------------- #
class HashEmbedder(Embedder):
    """基于特征哈希的确定性 Embedding，无需任何模型与网络。

    原理：把「英文词 / 中文单字与二元组 / 字符 n-gram」哈希到固定维度的
    稀疏特征桶，再做 L2 归一化。相同 token 的文本相似度必然为 1，
    共享词汇的文本相似度较高——因此足以支撑 BM25 融合、缓存命中、
    排序逻辑的正确性验证。

    局限（须在实验报告中如实说明）：**不具备真正的语义泛化能力**，
    无法理解"过拟合"与"正则化"之间的关系。生产环境应替换为
    bge-large-zh 等语义模型。
    """

    is_semantic = False

    def __init__(self, dimension: int = 1024, ngram: int = 3) -> None:
        self._dim = dimension
        self._ngram = ngram

    @property
    def dimension(self) -> int:
        return self._dim

    @property
    def name(self) -> str:                       # type: ignore[override]
        return f"hash-{self._dim}d-{self._ngram}gram"

    def _bucket(self, token: str) -> int:
        digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
        return int.from_bytes(digest, "little") % self._dim

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        matrix = np.zeros((len(texts), self._dim), dtype="float32")
        for row, text in enumerate(texts):
            normalized = normalize_text(text)
            if not normalized:
                continue
            counts: Dict[int, float] = {}
            # 词级特征（权重更高）：中英文混合分词
            for token in tokenize(normalized):
                bucket = self._bucket("w:" + token)
                counts[bucket] = counts.get(bucket, 0.0) + 1.0
            # 字符 n-gram 特征：缓解分词粒度损失
            for gram in char_ngrams(normalized, self._ngram):
                bucket = self._bucket("c:" + gram)
                counts[bucket] = counts.get(bucket, 0.0) + 0.5

            for bucket, value in counts.items():
                # 次线性缩放，抑制高频词主导
                matrix[row, bucket] = 1.0 + math.log(value)

            norm = float(np.linalg.norm(matrix[row]))
            if norm > 0:
                matrix[row] /= norm
        return matrix


# --------------------------------------------------------------------------- #
# 实现二：sentence-transformers 本地模型
# --------------------------------------------------------------------------- #
class SentenceTransformerEmbedder(Embedder):
    """本地语义模型（bge-large-zh / m3e-base / bge-small-zh 等）。"""

    def __init__(
        self,
        model_name: str = "BAAI/bge-large-zh-v1.5",
        *,
        device: Optional[str] = None,
        batch_size: int = 32,
        query_instruction: str = "为这个句子生成表示以用于检索相关文章：",
    ) -> None:
        from sentence_transformers import SentenceTransformer  # 惰性导入

        self.model_name = model_name
        self._batch_size = batch_size
        self._query_instruction = query_instruction
        self._model = SentenceTransformer(model_name, device=device)
        self._dim = int(self._model.get_sentence_embedding_dimension())
        self._lock = threading.Lock()

    @property
    def dimension(self) -> int:
        return self._dim

    @property
    def name(self) -> str:                       # type: ignore[override]
        return self.model_name

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self._dim), dtype="float32")
        with self._lock:
            vectors = self._model.encode(
                list(texts),
                batch_size=self._batch_size,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
        return np.asarray(vectors, dtype="float32")

    def encode_query(self, text: str) -> np.ndarray:
        """BGE 系列建议查询侧加指令前缀，文档侧不加。"""
        return self.encode([self._query_instruction + text])[0]


# --------------------------------------------------------------------------- #
# 实现三：Ollama 本地服务
# --------------------------------------------------------------------------- #
class OllamaEmbedder(Embedder):
    """通过 Ollama 服务获取 Embedding（如 ``bge-large-zh`` / ``nomic-embed-text``）。"""

    def __init__(self, model: str = "bge-large-zh", base_url: str = "http://localhost:11434",
                 timeout: float = 60.0) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self._dim: Optional[int] = None

    @property
    def dimension(self) -> int:
        if self._dim is None:
            self.encode(["维度探测"])
        return int(self._dim or 0)

    @property
    def name(self) -> str:                       # type: ignore[override]
        return f"ollama:{self.model}"

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self._dim or 0), dtype="float32")
        vectors: List[List[float]] = []
        for text in texts:
            payload = json.dumps({"model": self.model, "input": text}).encode("utf-8")
            request = urllib.request.Request(
                f"{self.base_url}/api/embed",
                data=payload,
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                body = json.loads(response.read().decode("utf-8"))
            embedding = body.get("embeddings") or [body.get("embedding")]
            vectors.append(list(embedding[0]))
        matrix = np.asarray(vectors, dtype="float32")
        if self._dim is None:
            self._dim = int(matrix.shape[1])
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        return matrix / np.clip(norms, 1e-8, None)


# --------------------------------------------------------------------------- #
# 实现四：OpenAI 兼容接口（降级备用）
# --------------------------------------------------------------------------- #
class OpenAICompatEmbedder(Embedder):
    """调用 OpenAI 兼容的 ``/v1/embeddings`` 接口（阿里云 DashScope 等）。

    ⚠️ 开启后检索内容会离开本地，涉及涉密文档时请勿使用。
    """

    def __init__(self, model: str, base_url: str, api_key: str, timeout: float = 60.0) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout
        self._dim: Optional[int] = None

    @property
    def dimension(self) -> int:
        if self._dim is None:
            self.encode(["dimension probe"])
        return int(self._dim or 0)

    @property
    def name(self) -> str:                       # type: ignore[override]
        return f"remote:{self.model}"

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self._dim or 0), dtype="float32")
        payload = json.dumps({"model": self.model, "input": list(texts)}).encode("utf-8")
        request = urllib.request.Request(
            f"{self.base_url}/v1/embeddings",
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
        )
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            body = json.loads(response.read().decode("utf-8"))
        ordered = sorted(body["data"], key=lambda item: item["index"])
        matrix = np.asarray([item["embedding"] for item in ordered], dtype="float32")
        if self._dim is None:
            self._dim = int(matrix.shape[1])
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        return matrix / np.clip(norms, 1e-8, None)


# --------------------------------------------------------------------------- #
# 工厂与缓存包装
# --------------------------------------------------------------------------- #
def ollama_available(base_url: str = "http://localhost:11434", timeout: float = 2.0) -> bool:
    """探测 Ollama 服务是否就绪。"""
    try:
        with urllib.request.urlopen(f"{base_url.rstrip('/')}/api/tags", timeout=timeout):
            return True
    except Exception:
        return False


def sentence_transformers_available() -> bool:
    try:
        import importlib
        importlib.import_module("sentence_transformers")
        return True
    except Exception:
        return False


def get_embedder(
    model: str = "bge-large-zh",
    *,
    prefer: Optional[str] = None,
    allow_hash_fallback: bool = True,
    hash_dimension: int = 1024,
    **kwargs: Any,
) -> Embedder:
    """按可用性自动选择 Embedding 实现。

    Args:
        model: 语义模型名（如 ``bge-large-zh`` / ``BAAI/bge-large-zh-v1.5`` / ``m3e-base``）。
        prefer: 强制指定实现，取 ``local`` / ``ollama`` / ``hash`` / ``remote``。
        allow_hash_fallback: 全部不可用时是否降级为离线 HashEmbedder。
    """
    if prefer == "hash":
        return HashEmbedder(dimension=hash_dimension)

    if prefer == "remote":
        return OpenAICompatEmbedder(
            model=model,
            base_url=kwargs.get("base_url", ""),
            api_key=kwargs.get("api_key", ""),
        )

    if prefer in (None, "local") and sentence_transformers_available():
        try:
            return SentenceTransformerEmbedder(model, device=kwargs.get("device"))
        except Exception:
            if prefer == "local":
                raise

    if prefer in (None, "ollama"):
        base_url = kwargs.get("base_url", "http://localhost:11434")
        if ollama_available(base_url):
            try:
                return OllamaEmbedder(model=model, base_url=base_url)
            except Exception:
                if prefer == "ollama":
                    raise

    if allow_hash_fallback:
        return HashEmbedder(dimension=hash_dimension)
    raise RuntimeError(
        "无可用 Embedding 后端：请安装 sentence-transformers 或启动 Ollama，"
        "或显式传 prefer='hash' 使用离线实现"
    )


class CachedEmbedder(Embedder):
    """带内存缓存的 Embedding 包装，避免重复编码同一文本（对应 5.2.3 缓存思路）。"""

    def __init__(self, inner: Embedder, capacity: int = 4096) -> None:
        self._inner = inner
        self._capacity = capacity
        self._cache: Dict[str, np.ndarray] = {}
        self._hits = 0
        self._misses = 0

    @property
    def name(self) -> str:                       # type: ignore[override]
        return f"cached:{self._inner.name}"

    @property
    def is_semantic(self) -> bool:               # type: ignore[override]
        return self._inner.is_semantic

    @property
    def dimension(self) -> int:
        return self._inner.dimension

    @property
    def stats(self) -> Dict[str, Any]:
        total = self._hits + self._misses
        return {
            "hits": self._hits,
            "misses": self._misses,
            "hit_rate": round(self._hits / total, 4) if total else 0.0,
            "entries": len(self._cache),
        }

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        keys = [hashlib.md5(t.encode("utf-8")).hexdigest() for t in texts]
        pending: List[int] = []
        vectors: List[Optional[np.ndarray]] = [None] * len(texts)

        for i, key in enumerate(keys):
            cached = self._cache.get(key)
            if cached is not None:
                vectors[i] = cached
                self._hits += 1
            else:
                pending.append(i)
                self._misses += 1

        if pending:
            fresh = self._inner.encode([texts[i] for i in pending])
            for slot, i in enumerate(pending):
                vectors[i] = fresh[slot]
                if len(self._cache) < self._capacity:
                    self._cache[keys[i]] = fresh[slot]

        dim = self._inner.dimension
        return np.vstack([v if v is not None else np.zeros(dim, dtype="float32")
                          for v in vectors]).astype("float32")

    def clear(self) -> None:
        self._cache.clear()
        self._hits = self._misses = 0
