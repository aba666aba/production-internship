"""模块一 5.1.4 · BM25 关键词检索（**手写实现，不使用 rank_bm25**）。

对应方案要求"实现 BM25 关键词检索（使用 rank_bm25）"——按课程"关键算法手写、
工程部分可用框架"的原则，这里手写实现标准 BM25（Okapi），并自动使用
:mod:`src.text_utils` 的混合分词，从而原生支持中英混排的学术文献
（通用 BM25 库需另行配置中文分词器）。

BM25 公式：

.. math::

    \\text{score}(q, d) = \\sum_{t \\in q} \\text{IDF}(t) \\cdot
    \\frac{f(t, d) \\cdot (k_1 + 1)}{f(t, d) + k_1 \\cdot
    \\left(1 - b + b \\cdot \\frac{|d|}{\\text{avgdl}}\\right)}

其中 IDF 采用带平滑的形式，避免高频词贡献为负：

.. math::

    \\text{IDF}(t) = \\ln\\left(1 + \\frac{N - n(t) + 0.5}{n(t) + 0.5}\\right)

作用定位：向量检索负责"语义泛化"，BM25 负责"精确术语匹配"
（如 ``BatchNormalization``、``ResNet-50``、``bge-reranker``），
二者互补后由 RRF 融合。
"""

from __future__ import annotations

import math
import time
from collections import Counter
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from src.models import Chunk, RetrievedChunk
from src.text_utils import strip_citation_noise, tokenize


class BM25Index:
    """BM25 倒排索引。

    典型用法::

        index = BM25Index()
        index.build(chunks)
        hits = index.search("注意力机制 attention", top_k=20)
    """

    def __init__(self, k1: float = 1.5, b: float = 0.75, *, strip_citations: bool = True) -> None:
        """
        Args:
            k1: 词频饱和参数，越大则词频影响越强（常用 1.2 ~ 2.0）。
            b: 长度归一化强度，0 表示不归一化，1 表示完全归一化（常用 0.75）。
            strip_citations: 建索引时是否剔除参考文献编号、DOI、URL 等噪声。
        """
        if not 0 <= b <= 1:
            raise ValueError("b 必须在 [0, 1] 区间")
        self.k1 = k1
        self.b = b
        self.strip_citations = strip_citations

        self._chunks: List[Chunk] = []
        self._doc_ids: List[str] = []                 # 行号 → chunk_id
        self._id_to_row: Dict[str, int] = {}
        self._term_freqs: List[Counter] = []          # 每行的词频
        self._doc_lengths: List[int] = []
        self._df: Counter = Counter()                 # 词 → 含该词的文档数
        self._postings: Dict[str, List[int]] = {}     # 词 → 文档行号列表（倒排表）
        self._avgdl: float = 0.0

    # ------------------------------------------------------------------ #
    # 构建
    # ------------------------------------------------------------------ #
    def _terms(self, text: str) -> List[str]:
        source = strip_citation_noise(text) if self.strip_citations else text
        return tokenize(source)

    def build(self, chunks: Sequence[Chunk]) -> None:
        """重建索引（覆盖原有内容）。"""
        self._chunks = list(chunks)
        self._doc_ids = []
        self._id_to_row = {}
        self._term_freqs = []
        self._doc_lengths = []
        self._df = Counter()
        self._postings = {}

        for row, chunk in enumerate(self._chunks):
            terms = self._terms(chunk.text)
            freqs = Counter(terms)
            self._doc_ids.append(chunk.chunk_id)
            self._id_to_row[chunk.chunk_id] = row
            self._term_freqs.append(freqs)
            self._doc_lengths.append(max(len(terms), 1))
            for term in freqs:
                self._df[term] += 1
                self._postings.setdefault(term, []).append(row)

        self._avgdl = (
            sum(self._doc_lengths) / len(self._doc_lengths) if self._doc_lengths else 0.0
        )

    def add(self, chunks: Sequence[Chunk]) -> int:
        """增量追加（已存在的 chunk_id 跳过），避免每次新增文档都全量重建。

        增量更新 DF 统计：只对真正新增的文档累加，文档总数随之增加，
        与全量重建的结果完全一致。
        """
        fresh = [c for c in chunks if c.chunk_id not in self._id_to_row]
        if not fresh:
            return 0

        for chunk in fresh:
            terms = self._terms(chunk.text)
            freqs = Counter(terms)
            row = len(self._chunks)
            self._chunks.append(chunk)
            self._doc_ids.append(chunk.chunk_id)
            self._id_to_row[chunk.chunk_id] = row
            self._term_freqs.append(freqs)
            self._doc_lengths.append(max(len(terms), 1))
            for term in freqs:
                self._df[term] += 1
                self._postings.setdefault(term, []).append(row)

        total = sum(self._doc_lengths)
        self._avgdl = total / len(self._doc_lengths) if self._doc_lengths else 0.0
        return len(fresh)

    # ------------------------------------------------------------------ #
    # 检索
    # ------------------------------------------------------------------ #
    def _idf(self, term: str) -> float:
        total_docs = len(self._doc_ids)
        df = self._df.get(term, 0)
        return math.log(1.0 + (total_docs - df + 0.5) / (df + 0.5))

    def score(self, query: str, row: int) -> float:
        """单个文档的 BM25 分数。"""
        query_terms = self._terms(query)
        if not query_terms or not self._doc_ids:
            return 0.0
        freqs = self._term_freqs[row]
        length = self._doc_lengths[row]
        avgdl = self._avgdl or 1.0
        norm = self.k1 * (1.0 - self.b + self.b * length / avgdl)

        total = 0.0
        for term in set(query_terms):
            freq = freqs.get(term, 0)
            if freq == 0:
                continue
            total += self._idf(term) * (freq * (self.k1 + 1.0)) / (freq + norm)
        return total

    def search(self, query: str, top_k: int = 20) -> List[RetrievedChunk]:
        """检索并返回按 BM25 分数降序的结果。"""
        if not self._chunks or top_k <= 0:
            return []
        query_terms = self._terms(query)
        if not query_terms:
            return []

        # 倒排加速：只对包含至少一个查询词的文档打分
        candidate_rows = self._candidate_rows(query_terms)

        scored: List[Tuple[int, float]] = []
        for row in candidate_rows:
            value = self.score(query, row)
            if value > 0:
                scored.append((row, value))

        scored.sort(key=lambda item: -item[1])
        hits: List[RetrievedChunk] = []
        for rank, (row, value) in enumerate(scored[:top_k], start=1):
            hits.append(
                RetrievedChunk(
                    chunk=self._chunks[row],
                    score=value,
                    origin="bm25",
                    rank=rank,
                    score_detail={"bm25": value},
                )
            )
        return hits

    def _candidate_rows(self, query_terms: Sequence[str]) -> set:
        """倒排表加速：只返回含查询词之一的文档行号。

        没有倒排表时退化为全量扫描（功能一致，仅性能差异）。
        """
        if not self._postings:
            return set(range(len(self._doc_ids)))
        rows: set = set()
        for term in query_terms:
            rows.update(self._postings.get(term, ()))
        return rows

    # ------------------------------------------------------------------ #
    # 维护
    # ------------------------------------------------------------------ #
    @property
    def size(self) -> int:
        return len(self._chunks)

    @property
    def avg_doc_length(self) -> float:
        return self._avgdl

    def stats(self) -> Dict[str, Any]:
        return {
            "documents": len(self._chunks),
            "unique_terms": len(self._df),
            "avg_doc_length": round(self._avgdl, 2),
            "k1": self.k1,
            "b": self.b,
        }

    def delete_document(self, doc_id: str) -> int:
        """删除某文档的全部块并重建索引（BM25 统计量必须整体重算）。"""
        remaining = [c for c in self._chunks if c.doc_id != doc_id]
        removed = len(self._chunks) - len(remaining)
        if removed:
            self.build(remaining)
        return removed

    def reset(self) -> None:
        self.build([])

    def top_terms(self, query: str, limit: int = 5) -> List[Tuple[str, float]]:
        """返回查询词中 IDF 最高的若干词，用于解释"为什么命中"。"""
        terms = set(self._terms(query))
        ranked = sorted(((t, self._idf(t)) for t in terms), key=lambda x: -x[1])
        return ranked[:limit]


#: 兼容别名，便于与 vector_store 的 build_* 命名保持一致
def build_bm25_index(chunks: Sequence[Chunk], **kwargs: Any) -> BM25Index:
    index = BM25Index(**kwargs)
    index.build(chunks)
    return index
