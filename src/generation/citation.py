"""模块二 5.2.1 · 引用溯源（Citation）。

对应方案"设计引用溯源机制：答案中标注信息来源（文档名+页码），确保可追溯"。

链路设计：

1. Prompt 阶段给每条资料编号（由 :mod:`src.generation.prompts` 生成 ``[1] [2] ...``）
2. 模型在答案中以 ``[n]`` 标注结论来源
3. 本模块从答案中**解析**这些标记，剔除不存在的编号（模型偶尔会引用
   未提供的编号——这类"引用错误"正是评测中要统计的 Bad Case 之一），
   并把合法编号映射回 :class:`~src.models.Citation`（文档名 + 页码 + 片段）
4. 前端据此渲染可点击的来源卡片

同时提供 ``validate_citations``，用于评测"引用准确性"这一人工评分维度：
把答案中每个带引用标记的句子与对应来源文本做重叠度比较，给出可疑引用提示。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from src.models import Citation, RetrievedChunk
from src.text_utils import jaccard, split_sentences, tokenize

# 匹配 [1]、[1,2]、[1-3]、[1][2]
_CITATION_GROUP_RE = re.compile(r"\[(\d+(?:\s*[,\-–]\s*\d+)*)\]")
_CITATION_SINGLE_RE = re.compile(r"\[(\d+)\]")


def parse_citation_indices(answer: str) -> List[int]:
    """从答案中解析所有引用编号（按出现顺序、去重）。

    支持 ``[1]``、``[1,2]``、``[1-3]`` 三种写法，也支持 ``[1][3]`` 连写。
    """
    if not answer:
        return []
    found: List[int] = []
    for group in _CITATION_GROUP_RE.finditer(answer):
        body = group.group(1)
        for part in re.split(r"[,\u3001]", body):
            part = part.strip()
            if not part:
                continue
            range_match = re.fullmatch(r"(\d+)\s*[\-–]\s*(\d+)", part)
            if range_match:
                low, high = int(range_match.group(1)), int(range_match.group(2))
                if low <= high and high - low <= 50:      # 防止异常大范围
                    found.extend(range(low, high + 1))
                continue
            if part.isdigit():
                found.append(int(part))
    seen: Set[int] = set()
    ordered: List[int] = []
    for index in found:
        if index not in seen:
            seen.add(index)
            ordered.append(index)
    return ordered


@dataclass
class CitationReport:
    """一条答案的引用校验结果（供评测报告与前端提示使用）。"""

    citations: List[Citation] = field(default_factory=list)
    cited_indices: List[int] = field(default_factory=list)
    invalid_indices: List[int] = field(default_factory=list)     # 引用了不存在的编号
    uncited: List[int] = field(default_factory=list)             # 提供了但未被引用的资料
    sentences_without_citation: int = 0
    total_cited_sentences: int = 0
    suspicious: List[Dict[str, Any]] = field(default_factory=list)   # 引用与内容不匹配

    @property
    def citation_coverage(self) -> float:
        """有引用的句子占全部事实性句子的比例（粗略的引用密度指标）。"""
        total = self.total_cited_sentences + self.sentences_without_citation
        return self.total_cited_sentences / total if total else 0.0

    @property
    def has_invalid(self) -> bool:
        return bool(self.invalid_indices)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "citations": [c.to_dict() for c in self.citations],
            "cited_indices": self.cited_indices,
            "invalid_indices": self.invalid_indices,
            "uncited": self.uncited,
            "sentences_without_citation": self.sentences_without_citation,
            "total_cited_sentences": self.total_cited_sentences,
            "citation_coverage": round(self.citation_coverage, 4),
            "suspicious": self.suspicious,
        }


def build_citations(hits: Sequence[RetrievedChunk]) -> List[Citation]:
    """按检索结果的顺序生成编号引用表（编号与 Prompt 中的 [n] 一致）。

    只生成被实际纳入上下文的资料；调用方应传入
    ``ContextBuildResult.used_hits``。
    """
    citations: List[Citation] = []
    for index, hit in enumerate(hits, start=1):
        snippet = hit.chunk.text.strip().replace("\n", " ")
        if len(snippet) > 220:
            snippet = snippet[:220] + "…"
        citations.append(
            Citation(
                index=index,
                chunk_id=hit.chunk.chunk_id,
                source=hit.chunk.source,
                page=hit.chunk.page,
                snippet=snippet,
                score=hit.score,
            )
        )
    return citations


def resolve_citations(
    answer: str,
    citations: Sequence[Citation],
    *,
    keep_uncited: bool = True,
) -> CitationReport:
    """把答案中的 ``[n]`` 解析并映射为引用对象。

    Args:
        keep_uncited: 是否保留"提供了但答案没引用"的资料。前端通常保留，
            以便用户看到系统检索到了什么；评测时也可据此判断召回是否有用。
    """
    by_index = {c.index: c for c in citations}
    indices = parse_citation_indices(answer)

    report = CitationReport(cited_indices=indices)
    report.invalid_indices = [i for i in indices if i not in by_index]
    report.uncited = [i for i in sorted(by_index) if i not in set(indices)]

    used = list(indices) if not keep_uncited else sorted({
        *indices, *(i for i in by_index if keep_uncited)
    })
    for index in used:
        citation = by_index.get(index)
        if citation is not None:
            report.citations.append(citation)

    # 统计"没有引用标记的句子"，用于估算引用覆盖率
    for sentence in split_sentences(answer):
        if len(sentence) < 8:
            continue
        if _CITATION_SINGLE_RE.search(sentence):
            report.total_cited_sentences += 1
        else:
            report.sentences_without_citation += 1

    return report


def validate_citations(
    answer: str,
    citations: Sequence[Citation],
    *,
    similarity_threshold: float = 0.12,
) -> List[Dict[str, Any]]:
    """检查引用是否与所在句子的内容对得上（引用错误 Bad Case 的自动筛查）。

    做法：把答案按句切分，对每个含 ``[n]`` 的句子，计算它与被引用资料片段的
    词项 Jaccard 相似度；低于阈值即标记为"可疑引用"交由人工复核。

    这是启发式筛查，不能替代人工判断（同义改写会降低词项重叠），
    但能把需要人工看的量从"每句都看"降到"只看可疑的几句"。
    """
    by_index = {c.index: c for c in citations}
    suspicious: List[Dict[str, Any]] = []

    for sentence in split_sentences(answer):
        indices = [int(i) for i in _CITATION_SINGLE_RE.findall(sentence)]
        if not indices:
            continue
        sentence_terms = tokenize(sentence)
        for index in indices:
            citation = by_index.get(index)
            if citation is None:
                suspicious.append({
                    "sentence": sentence,
                    "index": index,
                    "reason": "引用了不存在的编号",
                    "similarity": 0.0,
                })
                continue
            similarity = jaccard(sentence_terms, tokenize(citation.snippet))
            if similarity < similarity_threshold:
                suspicious.append({
                    "sentence": sentence,
                    "index": index,
                    "reason": "引用内容与被引资料重叠度过低",
                    "similarity": round(similarity, 4),
                    "source": citation.label(),
                })
    return suspicious


def filter_citations(
    citations: Sequence[Citation],
    *,
    min_score: float = 0.0,
    dedupe_page: bool = True,
) -> List[Citation]:
    """过滤低分引用与同页重复引用。

    背景：检索在相关性很低时仍会返回若干条目（实测噪声条目的相似度可低至
    ``0.0014``），它们既无参考价值，又会污染前端的来源列表；同一文档同一页
    也常被多次命中并重复展示。

    两条规则：

    1. ``min_score``：低于该分数视为噪声，直接丢弃（``0`` 表示不过滤）；
    2. ``dedupe_page``：同一 ``(source, page)`` 只保留分数最高的一条。

    **不改动 ``index``**：编号与 Prompt 中的 ``[n]`` 以及答案正文一一对应，
    重新编号会让答案里的标记指向错误的来源，因此这里只做"删减"不做"重排"。
    若答案引用了被删掉的编号，调用方的 ``resolve_citations`` 会把它识别为
    非法编号并剔除，同时给出提示。
    """
    kept: List[Citation] = []
    seen: Set[Tuple[str, int]] = set()

    # 分数降序：同页重复时保证留下分数最高的那条
    for citation in sorted(citations, key=lambda c: c.score, reverse=True):
        if min_score > 0 and citation.score < min_score:
            continue
        if dedupe_page:
            key = (citation.source, citation.page)
            if key in seen:
                continue
            seen.add(key)
        kept.append(citation)

    # 恢复原有编号顺序，便于前端按编号展示
    kept.sort(key=lambda c: c.index)
    return kept


def strip_citation_markers(answer: str, *, keep: bool = False) -> str:
    """去除答案中的引用标记（用于纯文本导出；``keep=True`` 时保留）。"""
    if keep or not answer:
        return answer
    cleaned = _CITATION_GROUP_RE.sub("", answer)
    return re.sub(r"[ \t]{2,}", " ", cleaned).strip()


def citation_footnote(citations: Sequence[Citation]) -> str:
    """生成 Markdown 脚注形式的参考来源列表，供前端展示。"""
    if not citations:
        return ""
    lines = ["**参考来源**", ""]
    for citation in citations:
        lines.append(f"- [{citation.index}] {citation.label()}")
    return "\n".join(lines)
