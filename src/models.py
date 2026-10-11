"""模块一 / 模块二 共用的核心数据结构。

跨模块传递的数据一律使用本文件定义的结构，保证接口一致（对应方案 5.4.1
"确保各模块间的数据格式统一"）。所有结构均可无损序列化为 JSON。
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


def _stable_id(*parts: str, length: int = 16) -> str:
    """由内容生成稳定 ID：同一内容多次计算结果相同，便于增量索引去重。"""
    raw = "\u0001".join(str(p) for p in parts)
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:length]


@dataclass
class Document:
    """一份载入的原始文档。

    Attributes:
        doc_id: 稳定文档 ID（由来源路径与正文派生）。
        text: 文档全文。
        source: 文件路径或来源标识。
        metadata: 附加信息（页数、作者、标题等）。
    """

    doc_id: str
    text: str
    source: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def create(cls, text: str, source: str = "", **metadata: Any) -> "Document":
        """构造文档，并生成**与环境无关**的稳定 ``doc_id``。

        ``doc_id`` 用**绝对路径**参与哈希，而不是调用方传进来的字符串
        （踩坑记录）：调用方可能传相对路径（`data/raw/x.pdf`）也可能传绝对路径
        （`F:\\...\\data\\raw\\x.pdf`），两者会让同一份文档得到不同的 `doc_id`，
        而 `chunk_id = hash(doc_id + index + text)`，于是**同一语料在不同工作目录下
        重建索引会产生完全不同的 chunk_id**。

        后果很隐蔽：外部按旧 `chunk_id` 标注的评测金标准（`gold_ids`）会全部对不上，
        检索评测静默退回关键词匹配，指标看着照常输出却已不是同一套口径。
        因此这里统一按规范化绝对路径生成 id，保证"同一份文件 → 同一组 chunk_id"。
        """
        identity = source
        if source:
            try:
                identity = str(Path(source).resolve())
            except OSError:                      # 路径异常时退回原字符串，不阻断加载
                identity = source
        return cls(
            doc_id=_stable_id(identity, text[:4096]),
            text=text,
            source=source,
            metadata=metadata,
        )

    @property
    def char_count(self) -> int:
        return len(self.text)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Document":
        known = {"doc_id", "text", "source", "metadata"}
        return cls(
            doc_id=data["doc_id"],
            text=data.get("text", ""),
            source=data.get("source", ""),
            metadata=data.get("metadata") or {},
        ) if "doc_id" in data else cls(
            doc_id=_stable_id(str(data)),
            text=str(data),
            source="",
            metadata={k: v for k, v in data.items() if k not in known},
        )


@dataclass
class Chunk:
    """切分后的文本块 —— 索引与检索的最小单位。

    Attributes:
        chunk_id: 稳定块 ID（文档 ID + 序号 + 内容）。
        text: 块正文。
        doc_id: 所属文档 ID。
        source: 来源（用于引用溯源展示）。
        page: 起始页码（1 起；未知时为 0）。
        index: 在文档内的块序号（0 起）。
        metadata: 其余元信息（章节标题、切分策略等）。
    """

    chunk_id: str
    text: str
    doc_id: str = ""
    source: str = ""
    page: int = 0
    index: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def create(
        cls,
        text: str,
        doc_id: str = "",
        source: str = "",
        page: int = 0,
        index: int = 0,
        **metadata: Any,
    ) -> "Chunk":
        return cls(
            chunk_id=_stable_id(doc_id, str(index), text),
            text=text,
            doc_id=doc_id,
            source=source,
            page=page,
            index=index,
            metadata=metadata,
        )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @property
    def page_range(self) -> Tuple[int, int]:
        """块的页码区间 ``(起始页, 结束页)``（BC-C02）。

        跨页块（重叠部分来自上一页、或尾句来自下一页）在切分阶段记录；
        缺失时退化为 ``(page, page)``。只用 ``page`` 展示会让引用指向
        一页"其实不含该结论依据"的内容。
        """
        span = (self.metadata or {}).get("page_range")
        if isinstance(span, (list, tuple)) and len(span) == 2:
            try:
                start, end = int(span[0]), int(span[1])
                if start > 0 and end >= start:
                    return start, end
            except (TypeError, ValueError):
                pass
        page = int(self.page or 0)
        return page, page

    @property
    def is_cross_page(self) -> bool:
        """该块是否跨页（起始页 ≠ 结束页）。"""
        start, end = self.page_range
        return start > 0 and end > start

    def page_label(self) -> str:
        """面向引用展示的页码文案：跨页时显示区间。"""
        start, end = self.page_range
        if start <= 0:
            return "页码未知"
        return f"第 {start} 页" if end <= start else f"第 {start}–{end} 页"

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Chunk":
        return cls(
            chunk_id=data["chunk_id"],
            text=data.get("text", ""),
            doc_id=data.get("doc_id", ""),
            source=data.get("source", ""),
            page=int(data.get("page") or 0),
            index=int(data.get("index") or 0),
            metadata=data.get("metadata") or {},
        )


@dataclass
class RetrievedChunk:
    """带检索分数的文本块。

    score 统一约定为「越大越相关」。不同检索器的原始分数量纲不同
    （向量相似度、BM25 分数、Rerank 分数），因此每个来源单独记录其分数。
    """

    chunk: Chunk
    score: float = 0.0
    origin: str = ""          # vector | bm25 | hybrid | rerank
    rank: int = 0             # 在该路结果中的排名（1 起）
    score_detail: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "chunk": self.chunk.to_dict(),
            "score": self.score,
            "origin": self.origin,
            "rank": self.rank,
            "score_detail": dict(self.score_detail),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "RetrievedChunk":
        return cls(
            chunk=Chunk.from_dict(data["chunk"]),
            score=float(data.get("score") or 0.0),
            origin=data.get("origin", ""),
            rank=int(data.get("rank") or 0),
            score_detail=dict(data.get("score_detail") or {}),
        )


@dataclass
class RetrievalResult:
    """一次检索的完整结果，供生成层与可观测层消费。"""

    query: str
    hits: List[RetrievedChunk] = field(default_factory=list)
    config: Dict[str, Any] = field(default_factory=dict)
    latency_ms: float = 0.0
    candidates: int = 0        # 初检候选数
    top_score: float = 0.0     # Top-1 分数，用于相关性自评

    @property
    def is_empty(self) -> bool:
        return not self.hits

    @property
    def sources(self) -> List[str]:
        seen: List[str] = []
        for hit in self.hits:
            if hit.chunk.source not in seen:
                seen.append(hit.chunk.source)
        return seen

    def to_dict(self) -> Dict[str, Any]:
        return {
            "query": self.query,
            "hits": [h.to_dict() for h in self.hits],
            "config": dict(self.config),
            "latency_ms": self.latency_ms,
            "candidates": self.candidates,
            "top_score": self.top_score,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "RetrievalResult":
        return cls(
            query=data.get("query", ""),
            hits=[RetrievedChunk.from_dict(h) for h in data.get("hits", [])],
            config=dict(data.get("config") or {}),
            latency_ms=float(data.get("latency_ms") or 0.0),
            candidates=int(data.get("candidates") or 0),
            top_score=float(data.get("top_score") or 0.0),
        )


@dataclass
class Citation:
    """引用溯源条目：答案中的 [n] 标记 → 具体文档与页码。"""

    index: int
    chunk_id: str
    source: str
    page: int = 0
    snippet: str = ""
    score: float = 0.0

    def label(self) -> str:
        """人类可读的来源标签，如「attention.pdf 第 3 页」。"""
        name = self.source.rsplit("/", 1)[-1].rsplit("\\", 1)[-1] or self.source
        return f"{name} 第 {self.page} 页" if self.page else name

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["label"] = self.label()
        return data

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Citation":
        return cls(
            index=int(data["index"]),
            chunk_id=data.get("chunk_id", ""),
            source=data.get("source", ""),
            page=int(data.get("page") or 0),
            snippet=data.get("snippet", ""),
            score=float(data.get("score") or 0.0),
        )


@dataclass
class GenerationMetrics:
    """单次生成的运行指标（对应方案 5.2.4 日志与可观测性）。"""

    retrieval_ms: float = 0.0
    generation_ms: float = 0.0
    total_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached: bool = False
    degraded: str = ""         # 空字符串表示未降级
    model: str = ""
    top_score: float = 0.0
    hit_count: int = 0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["total_tokens"] = self.total_tokens
        return data


@dataclass
class RagAnswer:
    """RAG 问答的最终返回结构。"""

    question: str
    answer: str
    citations: List[Citation] = field(default_factory=list)
    retrieval: Optional[RetrievalResult] = None
    metrics: GenerationMetrics = field(default_factory=GenerationMetrics)
    degraded: bool = False
    notices: List[str] = field(default_factory=list)
    #: 可疑引用明细（引用与内容对不上 / 无法定位来源），供评测与前端直接取用。
    #: 来源有两处：validate_citations（句子与被引片段词项重叠过低）与
    #: realign_citations（找不到支撑该结论的资料）。过去只把条数写进 notices 文本，
    #: 结构化结果被丢弃，评测与前端都取不到。
    suspicious: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "question": self.question,
            "answer": self.answer,
            "citations": [c.to_dict() for c in self.citations],
            "retrieval": self.retrieval.to_dict() if self.retrieval else None,
            "metrics": self.metrics.to_dict(),
            "degraded": self.degraded,
            "notices": list(self.notices),
            "suspicious": list(self.suspicious),
        }

    def to_json(self, **kwargs: Any) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, **kwargs)


def chunks_to_dicts(chunks: Iterable[Chunk]) -> List[Dict[str, Any]]:
    return [c.to_dict() for c in chunks]


def dicts_to_chunks(items: Sequence[Dict[str, Any]]) -> List[Chunk]:
    return [Chunk.from_dict(item) for item in items]
