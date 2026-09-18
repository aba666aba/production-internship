"""论文类工具的共用语料访问层（模块三内部私有模块）。

``paper_meta`` / ``paper_compare`` / ``summarizer`` 都需要"按论文取全文或片段"，
统一实现在这里，避免三个工具各写一套分组、匹配与打分逻辑。

复用而非重写：论文内部检索直接用模块一的 :class:`~src.retrieval.bm25.BM25Index`
（手写 BM25 + 倒排表），句子级证据筛选复用模块一的分句与分词工具。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from src.models import Chunk, RetrievedChunk
from src.text_utils import jaccard, normalize_text, split_sentences, tokenize

# 句子作为"证据"的最小长度：太短的碎片（页码、表格残行）不是证据
MIN_EVIDENCE_LENGTH = 12


def basename(source: str) -> str:
    """取文件名（兼容 Windows 反斜杠与 POSIX 斜杠）。"""
    return (source or "").rsplit("/", 1)[-1].rsplit("\\", 1)[-1] or (source or "")


def clean_chunk_text(text: str) -> str:
    """清掉页码标记等机器痕迹，得到可展示的正文。"""
    if not text:
        return ""
    try:
        from src.ingestion.loaders.base import strip_page_markers
    except Exception:                                # pragma: no cover - 循环导入兜底
        strip_page_markers = None                    # type: ignore[assignment]
    cleaned = strip_page_markers(text) if strip_page_markers else text
    return normalize_text(cleaned)


@dataclass
class PaperRef:
    """一篇论文（= 索引里的一个文档）及其全部文本块。"""

    doc_id: str
    source: str
    chunks: List[Chunk] = field(default_factory=list)
    score: float = 0.0

    @property
    def name(self) -> str:
        return basename(self.source)

    @property
    def pages(self) -> List[int]:
        return sorted({c.page for c in self.chunks if c.page})

    @property
    def page_count(self) -> int:
        return len(self.pages)

    @property
    def char_count(self) -> int:
        return sum(len(c.text or "") for c in self.chunks)

    def ordered_chunks(self) -> List[Chunk]:
        """按页码与块序号排序，保证阅读顺序。"""
        return sorted(self.chunks, key=lambda c: (c.page or 0, c.index or 0))

    def text(self, max_chars: Optional[int] = None) -> str:
        parts: List[str] = []
        length = 0
        for chunk in self.ordered_chunks():
            body = clean_chunk_text(chunk.text)
            if not body:
                continue
            parts.append(body)
            length += len(body)
            if max_chars and length >= max_chars:
                break
        text = "\n".join(parts)
        return text[:max_chars] if max_chars else text

    def head_text(self, pages: int = 2) -> str:
        """前若干页的正文 —— 标题/作者/摘要通常都在开头。"""
        limit = set(self.pages[:pages]) or {0}
        parts = [
            clean_chunk_text(c.text)
            for c in self.ordered_chunks()
            if (c.page in limit) and clean_chunk_text(c.text)
        ]
        return "\n".join(parts)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "doc_id": self.doc_id,
            "source": self.source,
            "name": self.name,
            "chunk_count": len(self.chunks),
            "page_count": self.page_count,
            "char_count": self.char_count,
            "pages": self.pages[:20],
            "score": round(self.score, 4),
        }


def list_papers(retriever: Any) -> List[PaperRef]:
    """从检索器的向量库里取出全部论文，按来源分组。"""
    if retriever is None:
        return []
    store = getattr(retriever, "store", None)
    if store is None:
        return []
    try:
        chunks: Sequence[Chunk] = store.all_chunks()
    except Exception:                                # noqa: BLE001
        return []

    grouped: Dict[str, PaperRef] = {}
    for chunk in chunks:
        key = chunk.doc_id or chunk.source or chunk.chunk_id
        paper = grouped.get(key)
        if paper is None:
            paper = PaperRef(doc_id=key, source=chunk.source or key)
            grouped[key] = paper
        paper.chunks.append(chunk)
    return sorted(grouped.values(), key=lambda p: p.name)


def match_papers(
    papers: Sequence[PaperRef], hint: str, *, limit: int = 3
) -> List[PaperRef]:
    """按文件名/内容把用户或模型给的论文指称匹配到具体文档。

    打分规则（越大越像）：
    - 文件名包含整个 hint：0.95 +
    - hint 的词项覆盖率（hint 有多少词出现在文件名里）：最高 0.9
    - 文件名词项覆盖率：最高 0.5（避免短 hint 匹配到超长文件名）
    """
    text = (hint or "").strip()
    if not text:
        return list(papers)

    hint_terms = set(tokenize(text))
    hint_lower = text.lower()
    scored: List[PaperRef] = []

    for paper in papers:
        name = paper.name
        name_lower = name.lower()
        name_terms = set(tokenize(name))

        score = 0.0
        if hint_lower and hint_lower in name_lower:
            score = max(score, 0.95 + min(len(hint_lower) / max(len(name_lower), 1), 1) * 0.05)
        elif name_lower and name_lower in hint_lower:
            score = max(score, 0.9)

        if hint_terms:
            covered = len(hint_terms & name_terms) / len(hint_terms)
            score = max(score, covered * 0.9)
        if name_terms:
            score = max(score, jaccard(hint_terms, name_terms) * 0.5)
        if paper.doc_id and paper.doc_id.startswith(text) and len(text) >= 8:
            score = max(score, 0.95)

        if score > 0:
            scored.append(
                PaperRef(
                    doc_id=paper.doc_id,
                    source=paper.source,
                    chunks=paper.chunks,
                    score=score,
                )
            )

    scored.sort(key=lambda p: (-p.score, p.name))
    return scored[:limit]


def search_within(
    chunks: Sequence[Chunk], query: str, top_k: int = 5
) -> List[RetrievedChunk]:
    """在单篇论文内部检索（复用模块一的手写 BM25）。"""
    if not chunks or not (query or "").strip():
        return []
    from src.retrieval.bm25 import build_bm25_index

    index = build_bm25_index(chunks)
    return index.search(query, top_k=top_k)


def evidence_sentences(
    chunks: Sequence[Chunk],
    query: str,
    top_k: int = 5,
    *,
    max_per_chunk: int = 2,
) -> List[Dict[str, Any]]:
    """抽出与 query 最相关的句子，并带上出处（文档名 + 页码 + chunk_id）。

    用于 paper_meta / paper_compare / summarizer 的无模型（离线）路径：
    只摘录原文，不编造内容，且每条证据都可溯源。
    """
    query_terms = set(tokenize(query))
    if not query_terms:
        return []

    scored: List[Tuple[float, Dict[str, Any]]] = []
    for chunk in chunks:
        body = clean_chunk_text(chunk.text)
        if not body:
            continue
        taken = 0
        for sentence in split_sentences(body):
            sentence = sentence.strip()
            if len(sentence) < MIN_EVIDENCE_LENGTH or sentence.startswith(("#", "|", ">")):
                continue
            terms = set(tokenize(sentence))
            if not terms:
                continue
            overlap = len(query_terms & terms) / len(query_terms)
            if overlap <= 0:
                continue
            # 长度归一，避免长句总是胜出；同分时优先靠前的句子
            score = overlap + min(len(terms) / 400.0, 0.03)
            scored.append((
                score,
                {
                    "sentence": sentence,
                    "score": round(score, 4),
                    "source": chunk.source,
                    "name": basename(chunk.source),
                    "page": chunk.page,
                    "chunk_id": chunk.chunk_id,
                },
            ))
            taken += 1
            if taken >= max_per_chunk:
                break

    scored.sort(key=lambda item: -item[0])
    picked: List[Dict[str, Any]] = []
    seen: set = set()
    for _, item in scored:
        key = item["sentence"][:48]
        if key in seen:
            continue
        seen.add(key)
        picked.append(item)
        if len(picked) >= top_k:
            break
    return picked


def format_evidence(items: Iterable[Dict[str, Any]], *, indent: str = "- ") -> str:
    """把证据句子渲染成带出处的一行行文本。"""
    lines: List[str] = []
    for item in items:
        location = f"{item['name']} 第 {item['page']} 页" if item.get("page") else item.get("name", "")
        lines.append(f"{indent}{item['sentence']}（{location}）")
    return "\n".join(lines)
