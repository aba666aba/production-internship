"""模块一 5.1.4 · 重排序（Reranker）。

对应方案："接入重排序模型（如 bge-reranker-base/v2），对检索结果进行精排"。

在"向量 + BM25 → RRF 融合 → 取 Top-20"之后，用交叉编码器
（Cross-Encoder）对「查询-文档」成对打分并重排到 Top-5。
与向量检索的关键差异：

- **双塔（Bi-Encoder）**：查询与文档分别编码，可离线建索引、检索快，
  但两者在编码阶段互不可见，细粒度交互信息丢失。
- **交叉编码器（Cross-Encoder）**：查询与文档拼接后共同过一遍模型，
  精度显著更高，但无法预先建索引，只能在少量候选上使用——这正是
  它被放在"重排"而非"初检"阶段的原因。

提供三种实现，按环境自动选择：

============================  ==================================================
实现                           说明
============================  ==================================================
SentenceTransformerReranker   ``CrossEncoder``，需 sentence-transformers
LexicalReranker               无模型时的离线启发式重排（词项覆盖 + 位置/密度）
NoopReranker                  关闭重排（用于三档对比实验的第一/二档）
============================  ==================================================
"""

from __future__ import annotations

import json
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.models import RetrievedChunk
from src.text_utils import tokenize

#: 标定参数版本；改变打分公式时必须同步递增，否则旧缓存会被误用
_CALIBRATION_VERSION = 1


class BaseReranker(ABC):
    """重排序统一接口。"""

    name: str = "base"
    enabled: bool = True

    @abstractmethod
    def rerank(self, query: str, hits: Sequence[RetrievedChunk], top_n: int) -> List[RetrievedChunk]:
        """对候选结果重新打分并返回前 ``top_n`` 条。"""

    def describe(self) -> Dict[str, Any]:
        return {"name": self.name, "enabled": self.enabled}


class NoopReranker(BaseReranker):
    """不重排，直接截断 —— 用于三档对比实验的①②档（纯向量 / 混合检索）。"""

    def __init__(self) -> None:
        self.name = "noop"
        self.enabled = False

    def rerank(self, query: str, hits: Sequence[RetrievedChunk], top_n: int) -> List[RetrievedChunk]:
        kept = list(hits[:top_n]) if top_n > 0 else list(hits)
        for rank, hit in enumerate(kept, start=1):
            hit.rank = rank
        return kept


class SentenceTransformerReranker(BaseReranker):
    """基于 ``sentence_transformers.CrossEncoder`` 的交叉编码器重排。

    推荐模型：``BAAI/bge-reranker-base`` / ``BAAI/bge-reranker-v2-m3``。
    """

    def __init__(
        self,
        model_name: str = "BAAI/bge-reranker-base",
        *,
        device: Optional[str] = None,
        batch_size: int = 16,
        max_length: int = 512,
    ) -> None:
        from sentence_transformers import CrossEncoder     # 惰性导入

        self.model_name = model_name
        self._batch_size = batch_size
        self._max_length = max_length
        self._model = CrossEncoder(model_name, device=device, max_length=max_length)
        self.name = model_name

    def rerank(self, query: str, hits: Sequence[RetrievedChunk], top_n: int) -> List[RetrievedChunk]:
        if not hits:
            return []
        pairs = [(query, hit.chunk.text) for hit in hits]
        scores = self._model.predict(
            pairs, batch_size=self._batch_size, show_progress_bar=False
        )
        scores = np.asarray(scores, dtype="float32").reshape(-1)

        ordered = sorted(
            range(len(hits)), key=lambda i: -float(scores[i])
        )
        results: List[RetrievedChunk] = []
        for rank, i in enumerate(ordered[:top_n] if top_n > 0 else ordered, start=1):
            hit = hits[i]
            detail = dict(hit.score_detail)
            detail["rerank"] = float(scores[i])
            if "rrf_total" in detail:
                detail["rrf_total"] = detail["rrf_total"]     # 保留融合分数便于对照
            results.append(
                RetrievedChunk(
                    chunk=hit.chunk,
                    score=float(scores[i]),
                    origin="rerank",
                    rank=rank,
                    score_detail=detail,
                )
            )
        return results


class TransformersCrossEncoderReranker(BaseReranker):
    """用 ``torch`` + ``transformers`` 直接加载交叉编码器，不依赖 sentence-transformers。

    推荐模型：``BAAI/bge-reranker-base`` / ``BAAI/bge-reranker-v2-m3`` /
    ``BAAI/bge-reranker-large``。

    交叉编码器把一个 relevance 分类头加在预训练语言模型之上，
    输入是「查询 + 文档」拼接后的序列，输出一个相关性 logit。
    与双塔 Embedding 相比精度更高，但无法预建索引——这正是它用于重排
    （少量候选）而非初检的原因。
    """

    def __init__(
        self,
        model_name: str = "BAAI/bge-reranker-base",
        *,
        device: Optional[str] = None,
        batch_size: int = 8,
        max_length: int = 512,
        use_fp16: bool = True,
        trust_remote_code: bool = False,
        score_normalize: str = "sigmoid",
        local_files_only: bool = True,
    ) -> None:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        from src.retrieval.embeddings import resolve_device

        self.model_name = model_name
        self.name = model_name
        self._batch_size = batch_size
        self._max_length = max_length
        self._score_normalize = score_normalize
        self._torch = torch
        self._device = device or resolve_device()

        load_kwargs: Dict[str, Any] = {
            "trust_remote_code": trust_remote_code,
            "local_files_only": local_files_only,
        }
        self._tokenizer = AutoTokenizer.from_pretrained(model_name, **load_kwargs)
        self._model = AutoModelForSequenceClassification.from_pretrained(
            model_name, **load_kwargs
        )
        self._model.eval()
        self._use_fp16 = bool(use_fp16 and self._device.startswith("cuda"))
        if self._use_fp16:
            self._model = self._model.half()
        self._model.to(self._device)

    @property
    def device(self) -> str:
        return self._device

    def _predict(self, pairs: Sequence[Tuple[str, str]]) -> np.ndarray:
        torch = self._torch
        scores: List[np.ndarray] = []
        for start in range(0, len(pairs), self._batch_size):
            batch = pairs[start:start + self._batch_size]
            queries = [p[0] for p in batch]
            docs = [p[1] for p in batch]
            encoded = self._tokenizer(
                queries, docs,
                padding=True,
                truncation=True,
                max_length=self._max_length,
                return_tensors="pt",
            )
            encoded = {k: v.to(self._device) for k, v in encoded.items()}
            with torch.inference_mode():
                logits = self._model(**encoded).logits
            # 二分类头：取正类 logit；多分类头：取最后一维
            value = logits[:, -1] if logits.shape[-1] > 1 else logits[:, 0]
            scores.append(value.float().cpu().numpy())
        raw = np.concatenate(scores).astype("float32") if scores else np.zeros(0, dtype="float32")

        if self._score_normalize == "sigmoid":
            # 映射到 0~1，使生成层的"低相关"阈值（0.30）有可比含义
            return 1.0 / (1.0 + np.exp(-raw))
        return raw

    def rerank(self, query: str, hits: Sequence[RetrievedChunk], top_n: int) -> List[RetrievedChunk]:
        if not hits:
            return []
        pairs = [(query, hit.chunk.text) for hit in hits]
        scores = self._predict(pairs)

        ordered = sorted(range(len(hits)), key=lambda i: -float(scores[i]))
        results: List[RetrievedChunk] = []
        for rank, i in enumerate(ordered[:top_n] if top_n > 0 else ordered, start=1):
            hit = hits[i]
            detail = dict(hit.score_detail)
            detail["rerank"] = float(scores[i])
            results.append(
                RetrievedChunk(
                    chunk=hit.chunk,
                    score=float(scores[i]),
                    origin="rerank",
                    rank=rank,
                    score_detail=detail,
                )
            )
        return results

    def describe(self) -> Dict[str, Any]:
        info = super().describe()
        info.update({
            "backend": "transformers",
            "device": self._device,
            "fp16": self._use_fp16,
            "batch_size": self._batch_size,
            "score_normalize": self._score_normalize,
        })
        return info

    def unload(self) -> None:
        import gc

        try:
            self._model.to("cpu")
        except Exception:
            pass
        del self._model
        gc.collect()
        if self._torch.cuda.is_available():
            self._torch.cuda.empty_cache()


class LexicalReranker(BaseReranker):
    """离线启发式重排：不需要任何模型。

    打分由三部分组成（实验证明在术语型查询上明显优于随机顺序）：

    1. **查询词覆盖率** —— 命中的查询词种数 / 查询词总种数（主导项）
    2. **词频密度** —— 查询词出现总次数 / 文档长度（抑制长文本灌水）
    3. **精确短语加成** —— 查询中的英文术语或中文词组在原文中的连续匹配

    局限：仍然只是词形匹配，无法处理"过拟合 ↔ 正则化"这类语义等价关系，
    因此只能作为无模型环境下的替代方案，不能替代真正的交叉编码器。
    """

    def __init__(
        self,
        *,
        coverage_weight: float = 0.75,
        density_weight: float = 0.15,
        phrase_weight: float = 0.10,
        calibrate: bool = True,
        calibration_cache: str | Path = "data/vectorstore/rerank_calibration.json",
    ) -> None:
        self.name = "lexical"
        self.coverage_weight = coverage_weight
        self.density_weight = density_weight
        self.phrase_weight = phrase_weight
        # 启发式分数天然挤在 0.3~0.9 的窄区间，与交叉编码器的 0~1 分布不可比。
        # 若不标定，生成层的"低相关"阈值（0.30）会把几乎所有结果都判为相关，
        # 二级降级形同虚设。因此按候选样本做分位数标定，参数缓存到磁盘，
        # 由 QA 的评测脚本调用 calibrate_on() 触发。
        self.calibrate = calibrate
        self._calibration_cache = Path(calibration_cache)
        self._calibration: Optional[Tuple[float, float]] = None      # (low, high)
        self._load_calibration()

    # ------------------------------------------------------------------ #
    # 分数标定
    # ------------------------------------------------------------------ #
    @property
    def is_calibrated(self) -> bool:
        return self._calibration is not None

    def _load_calibration(self) -> None:
        if not self._calibration_cache.exists():
            return
        try:
            payload = json.loads(self._calibration_cache.read_text(encoding="utf-8"))
            if (payload.get("name") == self.name
                    and payload.get("version") == _CALIBRATION_VERSION):
                self._calibration = (float(payload["low"]), float(payload["high"]))
        except Exception:
            self._calibration = None

    def calibrate_on(self, samples: Sequence[Tuple[str, str]], *,
                     save: bool = True) -> Dict[str, Any]:
        """用真实的「查询-候选文本」样本标定原始分数量纲。

        Args:
            samples: ``[(query, doc_text), ...]``，应取自实际语料与真实问题。
            save: 是否写入缓存（避免每次评测都重算）。

        Returns:
            标定统计信息（分位数、样本量、原始分布）。
        """
        if not samples:
            raise ValueError("标定样本为空")

        raw = np.asarray(
            [self._raw_score(query, text) for query, text in samples], dtype="float32"
        )
        low, high = float(np.percentile(raw, 5)), float(np.percentile(raw, 95))
        if high - low < 1e-6:
            low, high = float(raw.min()), float(raw.max())
        if high - low < 1e-6:
            high = low + 1e-6

        self._calibration = (low, high)
        info = {
            "name": self.name,
            "version": _CALIBRATION_VERSION,
            "samples": len(samples),
            "low": round(low, 6),
            "high": round(high, 6),
            "raw_min": round(float(raw.min()), 6),
            "raw_max": round(float(raw.max()), 6),
            "raw_mean": round(float(raw.mean()), 6),
            "raw_median": round(float(np.median(raw)), 6),
        }
        if save:
            self._calibration_cache.parent.mkdir(parents=True, exist_ok=True)
            self._calibration_cache.write_text(
                json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        return info

    def _raw_score(self, query: str, text: str) -> float:
        """未标定的原始启发式分数。"""
        query_terms = set(tokenize(query))
        doc_terms = tokenize(text)
        if not query_terms or not doc_terms:
            return 0.0

        doc_set = set(doc_terms)
        coverage = len(query_terms & doc_set) / len(query_terms)
        density = len([t for t in doc_terms if t in query_terms]) / max(len(doc_terms), 1)
        phrases = [t for t in query_terms if len(t) >= 2 and t.isascii()] or \
                  [t for t in query_terms if len(t) == 2]
        phrase_hits = sum(1 for p in phrases if p in text.lower())
        phrase_score = phrase_hits / len(phrases) if phrases else 0.0

        return (
            self.coverage_weight * coverage
            + self.density_weight * min(density * 20.0, 1.0)
            + self.phrase_weight * phrase_score
        )

    def _calibrated(self, raw: float) -> float:
        """把原始分数线性映射到 0~1（基于候选样本的 5%~95% 分位）。"""
        if not self.calibrate or self._calibration is None:
            return raw
        low, high = self._calibration
        return min(max((raw - low) / (high - low), 0.0), 1.0)

    def rerank(self, query: str, hits: Sequence[RetrievedChunk], top_n: int) -> List[RetrievedChunk]:
        if not hits:
            return []
        scored: List[Tuple[float, float, RetrievedChunk]] = []
        for hit in hits:
            raw = self._raw_score(query, hit.chunk.text)
            scored.append((self._calibrated(raw), raw, hit))

        scored.sort(key=lambda item: -item[0])
        results: List[RetrievedChunk] = []
        for rank, (score, raw, hit) in enumerate(
            scored[:top_n] if top_n > 0 else scored, start=1
        ):
            detail = dict(hit.score_detail)
            detail["rerank"] = score
            if self._calibration is not None:
                detail["rerank_raw"] = raw
            results.append(
                RetrievedChunk(
                    chunk=hit.chunk,
                    score=score,
                    origin="rerank",
                    rank=rank,
                    score_detail=detail,
                )
            )
        return results


def build_reranker(
    model: str = "BAAI/bge-reranker-base",
    *,
    enabled: bool = True,
    prefer: Optional[str] = None,
    device: Optional[str] = None,
    allow_download: bool = False,
    calibration_cache: str | Path = "data/vectorstore/rerank_calibration.json",
    **kwargs: Any,
) -> BaseReranker:
    """构造重排序器。

    选择顺序（``prefer=None`` 时）：本地交叉编码器（transformers / sentence-transformers）
    → 启发式 LexicalReranker。

    **默认不下载模型权重**（``allow_download=False``）：模型不在本地缓存时直接使用
    启发式重排，避免一次普通构造意外触发数 GB 下载。需要使用真实交叉编码器时
    显式传 ``allow_download=True``。

    Args:
        enabled: False 时返回 NoopReranker（用于对照实验）。
        prefer: ``st`` / ``transformers`` / ``cross``（= 交叉编码器）、
            ``lexical``（启发式）、``none``（关闭）。
        calibration_cache: 启发式重排的分数标定缓存路径（跨进程复用）。
    """
    if not enabled or prefer == "none":
        return NoopReranker()
    if prefer == "lexical":
        return LexicalReranker(calibration_cache=calibration_cache)

    from src.retrieval.embeddings import (
        ensure_hf_mirror,
        model_available_locally,
        sentence_transformers_available,
        transformers_available,
    )

    usable = model_available_locally(model) or allow_download
    if prefer in (None, "cross", "st", "transformers") and usable:
        if transformers_available() or sentence_transformers_available():
            ensure_hf_mirror()          # 仅在确实要加载模型时探测模型源

        if prefer in (None, "cross", "transformers") and transformers_available():
            try:
                return TransformersCrossEncoderReranker(
                    model,
                    device=device,
                    batch_size=kwargs.get("batch_size", 8),
                    max_length=kwargs.get("max_length", 512),
                    use_fp16=kwargs.get("use_fp16", True),
                    local_files_only=not allow_download,
                )
            except Exception:
                if prefer == "transformers":
                    raise

        if prefer in (None, "cross", "st") and sentence_transformers_available():
            try:
                return SentenceTransformerReranker(model, device=device)
            except Exception:
                if prefer == "st":
                    raise

    if prefer in ("cross", "st", "transformers"):
        raise RuntimeError(
            f"无法加载交叉编码器 {model}："
            + ("模型不在本地缓存且未允许下载（allow_download=False）"
               if not usable else "加载失败")
            + "。首次使用可传 allow_download=True；国内环境可设 "
              "HF_ENDPOINT=https://hf-mirror.com"
        )
    return LexicalReranker(calibration_cache=calibration_cache)
