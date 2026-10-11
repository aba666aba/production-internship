"""模块一 5.1.2 · 文本分块策略。

实现三种可对比的切分策略（对应方案"实现 3 种以上切分策略"）：

1. **固定大小切分** ``fixed`` —— 按字符数滑窗，可对比 chunk_size = 256 / 512 / 1024
2. **递归字符切分** ``recursive`` —— 依次尝试 段落 → 换行 → 句号 → 空格 → 硬切
3. **语义切分** ``semantic`` —— 以句子为最小单元，按语义相似度寻找切分点

针对学术论文的优化（方案明确要求）：
- **双栏排版** —— 由加载器的按列排序处理，此处按段落边界保护
- **跨页表格** —— 表格行整体保留，不与其他正文混切
- **公式保留** —— 公式块（``$$..$$`` / ``\\begin{equation}``）作为原子单元不被切断
- **页码溯源** —— PDF 加载器写入的页码标记在切分时解析为 ``page`` 字段
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from src.ingestion.loaders.base import split_page_markers
from src.models import Chunk, Document
from src.text_utils import estimate_tokens, normalize_text, split_paragraphs, split_sentences

# 需要整体保留的原子块模式（公式、表格、代码）
ATOMIC_PATTERNS: Tuple[re.Pattern, ...] = (
    re.compile(r"\$\$.+?\$\$", re.DOTALL),                       # $$ ... $$
    re.compile(r"\\\[.+?\\\]", re.DOTALL),                        # \[ ... \]
    re.compile(r"\\begin\{(?:equation|align|table|tabular)\*?\}.+?\\end\{[a-z*]+\}", re.DOTALL),
    re.compile(r"```.+?```", re.DOTALL),                          # 代码块
)

#: 递归切分的分隔符优先级（从粗到细）
RECURSIVE_SEPARATORS: Tuple[str, ...] = (
    "\n\n", "\n", "。", "！", "？", ". ", "! ", "? ", "；", "; ", "，", ", ", " ", "",
)


@dataclass
class SplitStats:
    """切分统计，用于生成《分块策略对比实验报告》。"""

    strategy: str
    chunk_size: int
    doc_id: str = ""
    source: str = ""
    chunk_count: int = 0
    avg_chars: float = 0.0
    avg_tokens: float = 0.0
    min_chars: int = 0
    max_chars: int = 0
    atomic_kept: int = 0        # 完整保留的公式/表格块数
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "strategy": self.strategy,
            "chunk_size": self.chunk_size,
            "doc_id": self.doc_id,
            "source": self.source,
            "chunk_count": self.chunk_count,
            "avg_chars": round(self.avg_chars, 1),
            "avg_tokens": round(self.avg_tokens, 1),
            "min_chars": self.min_chars,
            "max_chars": self.max_chars,
            "atomic_kept": self.atomic_kept,
            "notes": list(self.notes),
        }


# --------------------------------------------------------------------------- #
# 公共工具
# --------------------------------------------------------------------------- #
def _protect_atomic_blocks(text: str) -> Tuple[str, Dict[str, str]]:
    """把公式/表格/代码块替换为占位符，避免被切断，切分后还原。"""
    store: Dict[str, str] = {}
    result = text
    counter = 0
    for pattern in ATOMIC_PATTERNS:
        while True:
            match = pattern.search(result)
            if not match:
                break
            token = f"\u0000ATOM{counter}\u0000"
            store[token] = match.group(0)
            result = result[: match.start()] + token + result[match.end():]
            counter += 1
    return result, store


def _restore_atomic_blocks(text: str, store: Dict[str, str]) -> Tuple[str, int]:
    kept = 0
    for token, original in store.items():
        if token in text:
            text = text.replace(token, original)
            kept += 1
    return text, kept


def _iter_pages(document: Document) -> List[Tuple[int, str]]:
    """把文档拆成 (页码, 文本) 片段；纯文本文件返回 [(0, 全文)]。"""
    pages = split_page_markers(document.text)
    if not pages:
        return [(0, document.text)]
    return pages


def _build_chunks(
    pieces: Sequence[Any],
    document: Document,
    stats: SplitStats,
    page_default: int = 0,
) -> List[Chunk]:
    """把 (文本, 页码) 片段转为 Chunk 列表并填充统计。"""
    chunks: List[Chunk] = []
    for local_index, piece in enumerate(pieces):
        # 先判类型再取长度：字符串的 len 也可能 ≥3（"abc"），按长度分支会误判
        if isinstance(piece, (tuple, list)) and len(piece) >= 3:
            text, start_page, end_page = str(piece[0]), int(piece[1]), int(piece[2])
        elif isinstance(piece, (tuple, list)) and len(piece) == 2:
            text, start_page = str(piece[0]), int(piece[1])
            end_page = start_page
        else:
            text, start_page, end_page = str(piece), int(page_default), int(page_default)
        text = text.strip()
        if not text:
            continue
        chunks.append(
            Chunk.create(
                text=text,
                doc_id=document.doc_id,
                source=document.source,
                page=start_page,
                index=local_index,
                strategy=stats.strategy,
                chunk_size=stats.chunk_size,
                title=document.metadata.get("title", ""),
                # BC-C02：记录页码区间，供引用展示"第 x–y 页"
                page_range=[start_page, end_page],
                cross_page=end_page > start_page > 0,
            )
        )
    _fill_stats(chunks, stats)
    return chunks


def _fill_stats(chunks: Sequence[Chunk], stats: SplitStats) -> None:
    stats.chunk_count = len(chunks)
    if not chunks:
        return
    lengths = [len(c.text) for c in chunks]
    stats.avg_chars = sum(lengths) / len(lengths)
    stats.avg_tokens = sum(estimate_tokens(c.text) for c in chunks) / len(chunks)
    stats.min_chars = min(lengths)
    stats.max_chars = max(lengths)


def _window(text: str, size: int, overlap: int, page: int) -> List[Tuple[str, int]]:
    """定长滑窗，尽量在空白/标点边界断开。"""
    if size <= 0:
        return [(text, page)]
    step = max(size - max(overlap, 0), 1)
    out: List[Tuple[str, int]] = []
    pos = 0
    while pos < len(text):
        end = min(pos + size, len(text))
        piece = text[pos:end]
        if end < len(text):
            for boundary in ("\n", "。", ". ", " ", "，"):
                cut = piece.rfind(boundary)
                if cut > size * 0.6:
                    piece = piece[: cut + len(boundary)]
                    end = pos + cut + len(boundary)
                    break
        if piece.strip():
            out.append((piece, page))
        if end >= len(text):
            break
        pos = max(end - max(overlap, 0), pos + 1)
    return out


# --------------------------------------------------------------------------- #
# 策略一：固定大小切分
# --------------------------------------------------------------------------- #
def split_fixed(
    document: Document,
    *,
    chunk_size: int = 512,
    overlap: int = 50,
    stats: Optional[SplitStats] = None,
) -> List[Chunk]:
    """固定大小切分：按字符数滑窗，用于对比 chunk_size 的影响。"""
    st = stats or SplitStats(strategy="fixed", chunk_size=chunk_size,
                             doc_id=document.doc_id, source=document.source)
    pieces: List[Tuple[str, int, int]] = []
    for page, page_text in _iter_pages(document):
        protected, store = _protect_atomic_blocks(normalize_text(page_text))
        page_pieces = _window(protected, chunk_size, overlap, page)
        for text, pg in page_pieces:
            restored, kept = _restore_atomic_blocks(text, store)
            st.atomic_kept += kept
            pieces.append((restored, pg, pg))
    st.notes.append(f"滑窗 {chunk_size} 字符 / 重叠 {overlap} 字符")
    return _build_chunks(pieces, document, st)


# --------------------------------------------------------------------------- #
# 策略二：递归字符切分
# --------------------------------------------------------------------------- #
def _recursive_split(text: str, separators: Sequence[str], size: int, depth: int = 0) -> List[str]:
    """按分隔符优先级递归切分，直到每块不超过 size。"""
    if len(text) <= size or not separators:
        return [text] if text.strip() else []

    sep, rest = separators[0], separators[1:]
    if sep == "":
        return [text[i:i + size] for i in range(0, len(text), size)]

    parts = text.split(sep)
    out: List[str] = []
    buffer = ""
    for part in parts:
        candidate = f"{buffer}{sep}{part}" if buffer else part
        if len(candidate) <= size:
            buffer = candidate
            continue
        if buffer:
            out.append(buffer)
        if len(part) > size:
            out.extend(_recursive_split(part, rest, size, depth + 1))
            buffer = ""
        else:
            buffer = part
    if buffer:
        out.append(buffer)
    return [o for o in out if o.strip()]


def split_recursive(
    document: Document,
    *,
    chunk_size: int = 512,
    overlap: int = 50,
    separators: Sequence[str] = RECURSIVE_SEPARATORS,
    stats: Optional[SplitStats] = None,
) -> List[Chunk]:
    """递归字符切分：优先保持段落与句子完整。"""
    st = stats or SplitStats(strategy="recursive", chunk_size=chunk_size,
                             doc_id=document.doc_id, source=document.source)
    pieces: List[Tuple[str, int, int]] = []
    for page, page_text in _iter_pages(document):
        protected, store = _protect_atomic_blocks(normalize_text(page_text))
        raw_pieces = _recursive_split(protected, separators, chunk_size)
        # 先按页内做重叠合并（得到 三元组），再做原子块还原，保持页码信息不丢
        merged = _merge_with_overlap(raw_pieces, chunk_size, overlap, page)
        for piece_text, start_page, end_page in merged:
            restored, kept = _restore_atomic_blocks(piece_text, store)
            st.atomic_kept += kept
            pieces.append((restored, start_page, end_page))
    st.notes.append(f"分隔符优先级 {len(separators)} 级，目标 {chunk_size} 字符")
    return _build_chunks(pieces, document, st)


def _merge_with_overlap(
    pieces: Sequence[Any], size: int, overlap: int, page: int = 0
) -> List[Tuple[str, int, int]]:
    """给相邻块添加重叠尾部，保持上下文连续，并**传播页码区间**。

    返回 ``(文本, 起始页, 结束页)``。BC-C02：重叠会让当前块带上"上一块的尾部"，
    若上一块来自上一页，本块就跨页了 —— 只用起始页展示会让引用指向错误的页。
    兼容入参为纯字符串序列（此时页码统一取 ``page``）。
    """
    items: List[Tuple[str, int, int]] = []
    for piece in pieces:
        if isinstance(piece, str):
            items.append((piece, page, page))
        elif len(piece) >= 3:                       # (text, start, end)
            items.append((str(piece[0]), int(piece[1]), int(piece[2])))
        elif len(piece) == 2:                       # (text, page)
            items.append((str(piece[0]), int(piece[1]), int(piece[1])))
        else:
            continue

    if overlap <= 0 or len(items) <= 1:
        return [(text, start, end) for text, start, end in items if text.strip()]

    out: List[Tuple[str, int, int]] = []
    for index, (piece, start, end) in enumerate(items):
        if index == 0:
            out.append((piece, start, end))
            continue
        previous_text, previous_start, _ = out[-1]
        tail = previous_text[-overlap:] if previous_text else ""
        merged = f"{tail} {piece}".strip() if tail else piece
        merged_start = min(previous_start, start) if previous_start > 0 and start > 0 else (start or previous_start)
        out.append((merged, merged_start, max(end, start)))
    return out


# --------------------------------------------------------------------------- #
# 策略三：语义切分
# --------------------------------------------------------------------------- #
def split_semantic(
    document: Document,
    *,
    chunk_size: int = 512,
    overlap: int = 50,
    embedder: Any = None,
    similarity_threshold: float = 0.55,
    stats: Optional[SplitStats] = None,
) -> List[Chunk]:
    """语义切分：在**语义边界**断开，并把相邻语义单元合并到 size 上限。

    与固定/递归切分的区别：切分点不在字数达到上限处，而在
    **相邻句子语义不再连贯**处，使每个块内部主题更聚焦。

    两层处理：
    1. 段落内：按相邻句子相似度骤降处分组（有 embedder 时）
    2. 段落间：把相邻语义单元**贪心合并**到 ``chunk_size`` 上限

    第 2 步不可省略 —— 否则每个句子都成为独立极小块，且 ``chunk_size``
    完全失效（这是初版实现的实际缺陷，已修复并加测试覆盖）。

    Args:
        embedder: 需实现 ``encode(list[str]) -> np.ndarray``。为 None 时
                  退化为「段落 + 句边界」的启发式语义切分。
        similarity_threshold: 相邻句子相似度低于该值时在中间断开。
    """
    st = stats or SplitStats(strategy="semantic", chunk_size=chunk_size,
                             doc_id=document.doc_id, source=document.source)
    pieces: List[Tuple[str, int]] = []
    for page, page_text in _iter_pages(document):
        protected, store = _protect_atomic_blocks(normalize_text(page_text))

        # ---- 第一层：段落内按语义分组 ----
        units: List[str] = []
        for paragraph in split_paragraphs(protected) or [protected]:
            sentences = split_sentences(paragraph) or [paragraph]
            groups = (
                _semantic_grouping(sentences, embedder, similarity_threshold)
                if embedder is not None else [sentences]
            )
            units.extend("".join(group) for group in groups if "".join(group).strip())

        # ---- 第二层：贪心合并到 chunk_size ----
        for piece_text, start_page, end_page in _pack_groups(units, chunk_size, overlap, page):
                restored, kept = _restore_atomic_blocks(piece_text, store)
                st.atomic_kept += kept
                pieces.append((restored, start_page, end_page))
    st.notes.append(
        "基于句子嵌入的语义断点 + 贪心合并" if embedder is not None
        else "无 embedding，退化为段落+句边界启发式"
    )
    return _build_chunks(pieces, document, st)


def _semantic_grouping(sentences: Sequence[str], embedder: Any, threshold: float) -> List[List[str]]:
    """按相邻句子余弦相似度分组成语义连贯的段落组。"""
    import numpy as np

    if len(sentences) <= 1:
        return [list(sentences)]

    vectors = np.asarray(embedder.encode(list(sentences)), dtype="float32")
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    vectors = vectors / np.clip(norms, 1e-8, None)

    groups: List[List[str]] = [[sentences[0]]]
    for i in range(1, len(sentences)):
        similarity = float(np.dot(vectors[i - 1], vectors[i]))
        if similarity < threshold:
            groups.append([])
        groups[-1].append(sentences[i])
    return groups


def _pack_groups(groups: Sequence[Any], size: int, overlap: int, page: int = 0) -> List[Tuple[str, int, int]]:
    """把句子（或语义组）打包到不超过 size 的块中。"""
    units: List[str] = []
    for group in groups:
        if isinstance(group, str):
            units.append(group)
        else:
            units.append("".join(group))

    packed: List[str] = []
    buffer = ""
    for unit in units:
        if not unit.strip():
            continue
        candidate = f"{buffer}{unit}" if buffer else unit
        if len(candidate) <= size:
            buffer = candidate
            continue
        if buffer:
            packed.append(buffer)
        if len(unit) > size:                     # 单句超长，硬切
            for i in range(0, len(unit), size):
                packed.append(unit[i:i + size])
            buffer = ""
        else:
            buffer = unit
    if buffer:
        packed.append(buffer)
    return _merge_with_overlap([p for p in packed if p.strip()], size, overlap, page)


# --------------------------------------------------------------------------- #
# 统一入口
# --------------------------------------------------------------------------- #
SPLITTERS: Dict[str, Callable[..., List[Chunk]]] = {
    "fixed": split_fixed,
    "recursive": split_recursive,
    "semantic": split_semantic,
}


def split_document(
    document: Document,
    *,
    strategy: str = "recursive",
    chunk_size: int = 512,
    overlap: int = 50,
    embedder: Any = None,
    stats: Optional[SplitStats] = None,
) -> List[Chunk]:
    """按策略名分块。strategy 取 fixed / recursive / semantic。"""
    if strategy not in SPLITTERS:
        raise ValueError(f"未知切分策略 {strategy!r}，可选 {sorted(SPLITTERS)}")
    kwargs: Dict[str, Any] = {"chunk_size": chunk_size, "overlap": overlap, "stats": stats}
    if strategy == "semantic":
        kwargs["embedder"] = embedder
    return SPLITTERS[strategy](document, **kwargs)


def split_documents(
    documents: Sequence[Document],
    *,
    strategy: str = "recursive",
    chunk_size: int = 512,
    overlap: int = 50,
    embedder: Any = None,
) -> Tuple[List[Chunk], List[SplitStats]]:
    """批量分块，返回所有块与每个文档的统计。"""
    chunks: List[Chunk] = []
    all_stats: List[SplitStats] = []
    for document in documents:
        stats = SplitStats(strategy=strategy, chunk_size=chunk_size,
                           doc_id=document.doc_id, source=document.source)
        chunks.extend(
            split_document(document, strategy=strategy, chunk_size=chunk_size,
                           overlap=overlap, embedder=embedder, stats=stats)
        )
        all_stats.append(stats)
    return chunks, all_stats


def compare_strategies(
    document: Document,
    *,
    chunk_sizes: Sequence[int] = (256, 512, 1024),
    overlap: int = 50,
    embedder: Any = None,
) -> List[SplitStats]:
    """生成《分块策略对比实验报告》所需的统计表。

    覆盖方案要求的对比维度：三种策略 × 三档 chunk_size。
    """
    report: List[SplitStats] = []
    for strategy in ("fixed", "recursive", "semantic"):
        for size in chunk_sizes:
            if strategy == "semantic" and size != chunk_sizes[0] and embedder is None:
                continue     # 无 embedding 时语义切分结果与大小无关，避免重复
            stats = SplitStats(strategy=strategy, chunk_size=size,
                               doc_id=document.doc_id, source=document.source)
            split_document(document, strategy=strategy, chunk_size=size,
                           overlap=overlap, embedder=embedder, stats=stats)
            report.append(stats)
    return report
