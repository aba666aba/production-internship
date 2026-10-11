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
import os
import threading
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from pathlib import Path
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
# 实现二·推荐：torch + transformers 原生实现
# --------------------------------------------------------------------------- #
class TransformersEmbedder(Embedder):
    """直接用 ``torch`` + ``transformers`` 加载语义模型，不依赖 sentence-transformers。

    本项目推荐的本地语义后端，原因：

    - 本机已有 torch(CUDA) + transformers，无需再装包装库
    - 显存可控（支持 fp16 与批大小调节），能在 4GB 显存上运行
    - **池化方式显式可控**：BGE 系列用 CLS 池化，m3e / 多数中文模型用平均池化

    池化选错的后果很隐蔽——向量照算、相似度也"看起来正常"，只是检索质量悄悄下降。
    因此这里把 ``pooling`` 暴露为参数，并在 ``describe()`` 中返回，便于实验记录。

    ``local_files_only=True``（默认）时**绝不联网**：模型不在本地缓存就直接抛错，
    由调用方决定是否改为下载。这样默认路径永远不会因缺模型而卡在下载上。
    """

    def __init__(
        self,
        model_name: str = "BAAI/bge-large-zh-v1.5",
        *,
        device: Optional[str] = None,
        batch_size: int = 16,
        max_length: int = 512,
        pooling: str = "cls",
        use_fp16: bool = True,
        query_instruction: str = "为这个句子生成表示以用于检索相关文章：",
        trust_remote_code: bool = False,
        local_files_only: bool = True,
    ) -> None:
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.model_name = model_name
        self._batch_size = batch_size
        self._max_length = max_length
        self._pooling = pooling if pooling in ("cls", "mean") else "cls"
        self._query_instruction = query_instruction
        self._torch = torch
        self._lock = threading.Lock()

        self._device = device or resolve_device()
        load_kwargs: Dict[str, Any] = {
            "trust_remote_code": trust_remote_code,
            "local_files_only": local_files_only,
        }
        self._tokenizer = AutoTokenizer.from_pretrained(model_name, **load_kwargs)
        self._model = AutoModel.from_pretrained(model_name, **load_kwargs)
        self._model.eval()
        self._use_fp16 = bool(use_fp16 and self._device.startswith("cuda"))
        if self._use_fp16:
            self._model = self._model.half()
        self._model.to(self._device)

        config = getattr(self._model, "config", None)
        self._dim = int(getattr(config, "hidden_size", 0) or 0)
        if self._dim == 0:                     # 兜底：跑一次最小输入探测维度
            self._dim = int(self._forward(["维度探测"]).shape[-1])

    @property
    def dimension(self) -> int:
        return self._dim

    @property
    def name(self) -> str:                       # type: ignore[override]
        return self.model_name

    @property
    def device(self) -> str:
        return self._device

    def _forward(self, texts: Sequence[str]) -> np.ndarray:
        torch = self._torch
        encoded = self._tokenizer(
            list(texts),
            padding=True,
            truncation=True,
            max_length=self._max_length,
            return_tensors="pt",
        )
        encoded = {k: v.to(self._device) for k, v in encoded.items()}
        with torch.inference_mode():
            outputs = self._model(**encoded)

        hidden = outputs.last_hidden_state                        # (B, T, H)
        if self._pooling == "cls":
            pooled = hidden[:, 0]
        else:
            mask = encoded["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)

        vectors = pooled.float().cpu().numpy().astype("float32")
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        return vectors / np.clip(norms, 1e-8, None)

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self._dim), dtype="float32")
        with self._lock:
            batches = [
                self._forward(texts[start:start + self._batch_size])
                for start in range(0, len(texts), self._batch_size)
            ]
        return np.vstack(batches) if batches else np.zeros((0, self._dim), dtype="float32")

    def encode_query(self, text: str) -> np.ndarray:
        return self.encode([self._query_instruction + text])[0]

    def describe(self) -> Dict[str, Any]:
        info = super().describe()
        info.update({
            "backend": "transformers",
            "device": self._device,
            "fp16": self._use_fp16,
            "pooling": self._pooling,
            "batch_size": self._batch_size,
            "max_length": self._max_length,
        })
        return info

    def unload(self) -> None:
        """释放显存（评测中切换模型时调用）。"""
        import gc

        try:
            self._model.to("cpu")
        except Exception:
            pass
        del self._model
        gc.collect()
        if self._torch.cuda.is_available():
            self._torch.cuda.empty_cache()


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
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    body = json.loads(response.read().decode("utf-8"))
            except urllib.error.HTTPError as exc:
                # 最常见的原因就是模型没 pull 过（Ollama 对未知模型返回 404），
                # 直接抛出带修复指引的错误，避免调用方只看到一个裸 404。
                raise RuntimeError(
                    f"Ollama Embedding 调用失败（HTTP {exc.code}）：模型 {self.model} "
                    f"在 {self.base_url} 不可用。请先执行 `ollama pull {self.model}`，"
                    "或改用其它 Embedding 后端（get_embedder(..., prefer='hash')）。"
                ) from exc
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
# 设备与可用性探测
# --------------------------------------------------------------------------- #
def resolve_device(prefer: Optional[str] = None) -> str:
    """选择推理设备：cuda → mps → cpu。

    ``prefer`` 可强制指定（``cuda`` / ``cuda:1`` / ``cpu`` / ``mps``）。
    """
    if prefer:
        return prefer
    try:
        import torch
    except Exception:
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def device_report() -> Dict[str, Any]:
    """返回设备与依赖的可读报告（供环境自检与实验记录）。"""
    report: Dict[str, Any] = {
        "device": resolve_device(),
        "torch": None,
        "cuda": None,
        "gpu": None,
        "vram_gb": None,
        "transformers": None,
        "sentence_transformers": sentence_transformers_available(),
        "hf_endpoint": os.environ.get("HF_ENDPOINT") or "https://huggingface.co",
    }
    try:
        import torch

        report["torch"] = torch.__version__
        report["cuda"] = torch.version.cuda
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            report["gpu"] = props.name
            report["vram_gb"] = round(props.total_memory / 1024 ** 3, 2)
            report["compute_capability"] = f"{props.major}.{props.minor}"
    except Exception:
        pass
    try:
        import transformers

        report["transformers"] = transformers.__version__
    except Exception:
        pass
    return report


#: 镜像解析结果缓存：(已解析, 最终端点)。避免每次构造按需探测网络。
_MIRROR_STATE: Dict[str, Any] = {"resolved": False, "endpoint": None}
_MIRROR_LOCK = threading.Lock()

#: 降级提示是否已打印
_FALLBACK_WARNED = False

#: Ollama 可用性探测缓存：base_url → 是否可用
_OLLAMA_STATE: Dict[str, bool] = {}

#: Ollama 已安装模型名探测缓存：base_url → (模型名集合, 探测是否成功)
_OLLAMA_MODELS_STATE: Dict[str, tuple] = {}


def ensure_hf_mirror(*, probe: bool = True, timeout: float = 2.0) -> Optional[str]:
    """无网络直连 huggingface.co 时自动切换到 hf-mirror.com。

    国内环境常见情况：huggingface.co 不可达而 hf-mirror.com 可达。
    规则：
    - 用户已显式设置 ``HF_ENDPOINT`` → 完全尊重，不做任何探测
    - 每个进程只探测一次并缓存结果（探测失败会等待超时，绝不能每次调用都探）
    - ``probe=False`` 时仅返回已知结论，不发网络请求

    Returns:
        最终生效的端点；无需镜像时返回 None。
    """
    explicit = os.environ.get("HF_ENDPOINT")
    if explicit:
        return explicit

    if _MIRROR_STATE["resolved"]:
        return _MIRROR_STATE["endpoint"]
    if not probe:
        return None

    with _MIRROR_LOCK:
        if _MIRROR_STATE["resolved"]:            # 双重检查，避免并发重复探测
            return _MIRROR_STATE["endpoint"]

        endpoint: Optional[str] = None
        try:
            urllib.request.urlopen("https://huggingface.co", timeout=timeout)
        except Exception:
            try:
                urllib.request.urlopen("https://hf-mirror.com", timeout=timeout)
                os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
                endpoint = os.environ["HF_ENDPOINT"]
            except Exception:
                endpoint = None
        _MIRROR_STATE["resolved"] = True
        _MIRROR_STATE["endpoint"] = endpoint
        return endpoint


def _ollama_list_models(base_url: str, timeout: float = 0.5) -> Optional[set]:
    """拉取 Ollama 已安装模型名集合；服务不可用或接口异常时返回 None。

    只做一次 HTTP 请求并按 base_url 缓存 —— ``/api/tags`` 同时承载
    「服务是否就绪」与「某个模型是否真的 pull 过」两个问题，
    因此 :func:`ollama_available` 与 :func:`ollama_model_installed` 共用本函数，
    避免同一次构造里重复发请求。
    """
    base_url = _normalize_localhost(base_url)
    if base_url in _OLLAMA_MODELS_STATE:
        return _OLLAMA_MODELS_STATE[base_url]

    names: Optional[set] = None
    try:
        with urllib.request.urlopen(f"{base_url}/api/tags", timeout=timeout) as response:
            payload = json.loads(response.read().decode("utf-8"))
        names = set()
        for item in payload.get("models") or []:
            name = str(item.get("name") or item.get("model") or "").strip()
            if not name:
                continue
            names.add(name)                          # 形如 bge-large-zh:latest
            names.add(name.split(":", 1)[0])         # 同时收录不带标签的别名
    except Exception:
        names = None

    _OLLAMA_MODELS_STATE[base_url] = names
    return names


def ollama_available(
    base_url: str = "http://127.0.0.1:11434",
    timeout: float = 0.5,
    *,
    use_cache: bool = True,
) -> bool:
    """探测 Ollama 服务是否就绪。

    两个要点：
    1. 结果按 base_url 缓存 —— 该探测是 HTTP 请求，若每次构造 Embedding 都探测，
       批量评测会被拖慢数秒到数十秒（实测把测试套件从 6s 拖到 48s）。
    2. **用 ``127.0.0.1`` 而非 ``localhost``** —— Windows 上 ``localhost`` 先解析
       到 IPv6 ``::1``，而 Ollama 只监听 IPv4，会让每个请求先等约 2 秒超时
       （实测 2050ms → 1~24ms）。

    注意：本函数**只回答"服务活着"**，不代表要用的模型已经 pull 过 ——
    要判断模型是否真的可用请用 :func:`ollama_model_installed`。
    """
    base_url = _normalize_localhost(base_url)
    if use_cache and base_url in _OLLAMA_STATE:
        return _OLLAMA_STATE[base_url]
    available = _ollama_list_models(base_url, timeout=timeout) is not None
    _OLLAMA_STATE[base_url] = available
    return available


def ollama_model_installed(
    model: str,
    base_url: str = "http://127.0.0.1:11434",
    timeout: float = 0.5,
) -> bool:
    """Ollama 服务里是否**真的装了** ``model``（``ollama list`` 里能查到）。

    为什么必须单独判断：``/api/embed`` 对未安装的模型返回 HTTP 404，而
    :class:`OllamaEmbedder` 的 ``dimension`` 是惰性探测 —— 只检查"服务活着"
    会让构造期看起来成功、真正编码时才 404，把整条 RAG 链路拖崩。
    典型场景：配置里写 ``bge-large-zh``，但本机只 pull 了 ``qwen2.5:7b``。
    """
    model = (model or "").strip()
    if not model:
        return False
    names = _ollama_list_models(base_url, timeout=timeout)
    if not names:
        return False
    return model in names


def _normalize_localhost(url: str) -> str:
    """把 URL 中的 ``localhost`` 替换为 ``127.0.0.1``，避开 Windows 的 IPv6 超时。"""
    for scheme in ("http://", "https://"):
        if url.startswith(scheme + "localhost"):
            return url.replace(scheme + "localhost", scheme + "127.0.0.1", 1)
    return url


def sentence_transformers_available() -> bool:
    try:
        import importlib
        importlib.import_module("sentence_transformers")
        return True
    except Exception:
        return False


def transformers_available() -> bool:
    """torch + transformers 是否同时可用。"""
    try:
        import importlib
        importlib.import_module("torch")
        importlib.import_module("transformers")
        return True
    except Exception:
        return False


def model_available_locally(model: str) -> bool:
    """模型权重是否已在本地缓存（**不联网、不依赖 huggingface_hub**）。

    用于决定能否在"不下载"的前提下使用真实语义模型 —— 默认路径据此选择后端，
    避免一次简单的 ``get_embedder()`` 调用意外触发数 GB 下载而卡住。

    判定条件（缺一不可）：``snapshots/<rev>/`` 下同时存在
    - ``config.json``（模型结构）
    - 至少一个权重文件（``*.safetensors`` / ``*.bin`` / ``*.pt`` / ``*.onnx``）

    只检查"目录非空"是不够的：**只下载过 config.json 的中间状态也会被误判为可用**，
    随后加载才会失败。这里必须要求权重文件真实存在。
    """
    if not model:
        return False
    if os.path.isdir(model):
        # 本地路径：只查该目录**本身**的权重文件。不能用 rglob —— 那会搜到
        # 子目录里其它模型的权重，把"只放了 config.json 的目录"误判为可用。
        return any(next(Path(model).glob(pattern), None) is not None
                   for pattern in ("*.safetensors", "*.bin", "*.pt", "*.onnx"))

    cache_root = Path(
        os.environ.get("HF_HUB_CACHE")
        or Path(os.environ.get("HF_HOME") or (Path.home() / ".cache" / "huggingface")) / "hub"
    )
    snapshots = cache_root / ("models--" + model.replace("/", "--")) / "snapshots"
    if not snapshots.is_dir():
        return False

    weight_patterns = ("*.safetensors", "*.bin", "*.pt", "*.onnx")
    for snapshot in snapshots.iterdir():
        if not snapshot.is_dir():
            continue
        has_config = (snapshot / "config.json").is_file()
        has_weights = any(next(snapshot.rglob(p), None) is not None
                          for p in weight_patterns)
        if has_config and has_weights:
            return True
    return False


def known_embedding_dimension(model: str) -> int:
    """**不加载权重**地推断常见 Embedding 模型的向量维度，未知时返回 0。

    用途：健康检查要在界面上判断"索引维度 vs 当前后端维度"是否兼容 ——
    这个判断必须便宜（每次渲染都会跑），所以只读本地 ``config.json`` 的
    ``hidden_size``，绝不加载模型。

    覆盖两类来源：
    1. 本地权重目录、或 HF 缓存（``HF_HOME/hub/models--<org>--<name>/snapshots/*``）；
    2. 少数常见 Ollama Embedding 模型的已知维度（Ollama 端无本地 config 可读）。
    """
    model = (model or "").strip()
    if not model:
        return 0

    candidates: List[Path] = []
    if os.path.isdir(model):
        candidates.append(Path(model) / "config.json")
    else:
        cache_root = Path(
            os.environ.get("HF_HUB_CACHE")
            or Path(os.environ.get("HF_HOME") or (Path.home() / ".cache" / "huggingface")) / "hub"
        )
        snapshots = cache_root / ("models--" + model.replace("/", "--")) / "snapshots"
        if snapshots.is_dir():
            candidates.extend(sorted(snapshots.glob("*/config.json")))

    for config_path in candidates:
        try:
            payload = json.loads(config_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        for key in ("hidden_size", "dim", "embedding_dim", "d_model"):
            value = payload.get(key)
            if isinstance(value, int) and value > 0:
                return value

    # Ollama 端的模型没有本地 config 可读，这里只列实测/文档确定的少数几个
    return {
        "bge-large-zh": 1024,
        "bge-large-zh-v1.5": 1024,
        "bge-m3": 1024,
        "bge-small-zh-v1.5": 512,
        "nomic-embed-text": 768,
        "m3e-base": 768,
    }.get(model.split(":")[0], 0)


#: 最近一次"语义模型加载失败"的真实异常文本（用于让降级提示可诊断）。
#: 放在可变容器里，避免在 get_embedder 里用 global。
_LOAD_ERROR: Dict[str, str] = {"message": ""}


def get_embedder(
    model: str = "bge-large-zh",
    *,
    prefer: Optional[str] = None,
    allow_hash_fallback: bool = True,
    allow_download: bool = False,
    hash_dimension: int = 1024,
    **kwargs: Any,
) -> Embedder:
    """按可用性自动选择 Embedding 实现。

    选择顺序（``prefer=None`` 时）：本地语义模型（transformers / sentence-transformers）
    → Ollama → 离线哈希。

    **默认不下载模型权重**（``allow_download=False``）：只有在模型已存在于本地缓存、
    或显式传入 ``allow_download=True`` 时才会使用真实语义模型。这样一次普通的
    ``get_embedder()`` 调用不会意外触发数 GB 下载并卡住调用方。

    Args:
        model: 语义模型名（HuggingFace 仓库名或本地路径），如
            ``BAAI/bge-large-zh-v1.5`` / ``BAAI/bge-small-zh-v1.5`` / ``m3e-base``。
        prefer: 强制指定后端：``st`` / ``transformers`` / ``ollama`` / ``hash`` /
            ``remote`` / ``local``（= 自动选本地语义模型）。
        allow_download: 允许联网下载模型权重（首次使用真实模型时需置 True）。
        allow_hash_fallback: 全部不可用时是否降级为离线 HashEmbedder。
    """
    _LOAD_ERROR["message"] = ""      # 每次调用重新收集，避免沿用上一次的旧错误

    if prefer == "hash":
        return HashEmbedder(dimension=hash_dimension)

    if prefer == "remote":
        return OpenAICompatEmbedder(
            model=model,
            base_url=kwargs.get("base_url", ""),
            api_key=kwargs.get("api_key", ""),
        )

    # 判断能否使用真实语义模型：本地已有权重，或调用方明确允许下载
    wants_local = prefer in (None, "local", "st", "transformers")
    if wants_local:
        usable = model_available_locally(model) or allow_download
        if usable and (transformers_available() or sentence_transformers_available()):
            ensure_hf_mirror()          # 仅在确实要加载模型时探测模型源

        if usable and prefer in (None, "local", "transformers") and transformers_available():
            try:
                return TransformersEmbedder(
                    model,
                    device=kwargs.get("device"),
                    batch_size=kwargs.get("batch_size", 16),
                    max_length=kwargs.get("max_length", 512),
                    pooling=kwargs.get("pooling", "cls"),
                    use_fp16=kwargs.get("use_fp16", True),
                    local_files_only=not allow_download,
                )
            except Exception as exc:
                # 记住真实异常，供最终的降级提示使用。
                # 否则"模型加载失败"只会表现为一行"已降级为离线哈希"，排查时毫无线索
                # （实测踩坑：torch 版本低于 transformers 要求，只有自己另写脚本才定位到）。
                _LOAD_ERROR["message"] = f"{type(exc).__name__}: {exc}"
                if prefer == "transformers":
                    raise

        if usable and prefer in (None, "local", "st") and sentence_transformers_available():
            try:
                return SentenceTransformerEmbedder(model, device=kwargs.get("device"))
            except Exception as exc:
                _LOAD_ERROR["message"] = f"{type(exc).__name__}: {exc}"
                if prefer == "st":
                    raise

    if prefer in (None, "ollama"):
        base_url = kwargs.get("base_url", "http://localhost:11434")
        # 两个条件都必须满足：服务活着，**且要用的模型真的 pull 过**。
        # 少了第二个条件就会出现"构造成功、编码时 404"，把整条链路拖崩。
        if ollama_available(base_url) and ollama_model_installed(model, base_url):
            try:
                return OllamaEmbedder(model=model, base_url=base_url)
            except Exception:
                if prefer == "ollama":
                    raise
        elif prefer == "ollama":
            if not ollama_available(base_url):
                raise RuntimeError(
                    f"Ollama 服务不可用（{base_url}），无法使用 Embedding 模型 {model}"
                )
            raise RuntimeError(
                f"Ollama 中没有模型 {model}（服务可用）。请执行 `ollama pull {model}` 后重试"
            )

    if prefer in (None, "local", "st", "transformers", "ollama"):
        base_url = kwargs.get("base_url", "http://localhost:11434")
        if not model_available_locally(model) and not allow_download:
            reason = f"模型 {model} 不在本地缓存且未允许下载（allow_download=False）"
        elif not (transformers_available() or sentence_transformers_available()):
            reason = (
                f"本地已缓存 {model}，但未安装 transformers / sentence-transformers，"
                "无法在本进程内加载"
            )
        elif ollama_model_installed(model, base_url):
            reason = f"Ollama 可用且已安装 {model}，但本地语义模型 {model} 加载失败"
        elif ollama_available(base_url):
            reason = (
                f"语义模型 {model} 加载失败；Ollama 服务可用但没有模型 {model}"
                f"（可执行 `ollama pull {model}`）"
            )
        else:
            reason = f"语义模型 {model} 加载失败，且未检测到可用的 Ollama 服务"
    else:
        reason = f"未指定可用后端（prefer={prefer}）"

    detail = _LOAD_ERROR["message"]
    if detail:
        # 把真实异常并入原因：降级行为保留（评测可继续），但原因必须可见
        reason = f"{reason}；加载异常：{detail}"

    if allow_hash_fallback:
        _warn_fallback_once(reason)
        return HashEmbedder(dimension=hash_dimension)
    raise RuntimeError(
        f"无可用 Embedding 后端：{reason}。"
        "可显式传 prefer='hash' 使用离线实现，或 allow_download=True 下载语义模型"
    )


def _warn_fallback_once(reason: str) -> None:
    """降级提示只打印一次，避免批量评测时刷屏。"""
    global _FALLBACK_WARNED
    if _FALLBACK_WARNED:
        return
    _FALLBACK_WARNED = True
    import sys

    print(f"[get_embedder] 已降级为离线哈希 Embedding：{reason}", file=sys.stderr)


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
