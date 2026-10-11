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
# 按句切分但保留分隔符（用于逐句改写引用编号时保持原文格式不变）
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[。！？!?；;])\s*")
# 按引用标记组切分（用捕获组保留分隔符）：把"上文 + [n]"作为一个处理单元。
# 不能用 look-behind —— Python 的 re 只支持定宽 look-behind，而编号长度不固定。
_CITATION_SPLIT_RE = re.compile(r"(\[\d+(?:\s*[,\-–]\s*\d+)*\])")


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


# --------------------------------------------------------------------------- #
# 引用校正：把 [n] 改指真正支撑该句的资料
# --------------------------------------------------------------------------- #
#: 片段正文（去掉标题式短词后）短于该长度，视为"薄片段"——几乎不含可用信息
THIN_SNIPPET_CHARS = 30

#: 判定"资料支撑该句"的最低词项蕴含度（句子词项有多大比例出现在资料中）
SUPPORT_CONTAINMENT = 0.5
#: 最低词项重叠数，避免短句偶然"全包含"被误判为强支撑
MIN_SUPPORT_TERMS = 2


def keep_best_source(
    answer: str,
    citations: Sequence[Citation],
    *,
    min_containment: float = SUPPORT_CONTAINMENT,
    min_terms: int = MIN_SUPPORT_TERMS,
) -> Tuple[List[Citation], List[Citation]]:
    """只保留**主导来源**论文的引用，剔除"顺带被检索进来"的其他论文页码。

    背景（实测）：检索会把多篇论文里写法相近的片段一起召回（例如多篇论文都写了
    查准率与召回率公式），生成时这些片段都会进 Prompt 的编号表，最终来源列表里就会出现
    "用声呐回波、采茶机、车型检测三篇论文的页码去支撑 Pipe-YOLO 的训练超参"这类错引。

    做法：对答案里的每个句子计算各条引用的词项蕴含度，得到该句的支撑来源；
    统计每个来源论文被多少句真正支撑，只保留支撑最多的那篇（含并列）的引用，
    同时**保留未被任何来源支撑的引用**（这类条目会由 ``validate_citations`` 单独标为可疑，
    这里不替它下结论）。

    返回 ``(保留的引用, 被剔除的引用)``；两列表的并集即原列表（不重排、不改编号）。
    """
    citations = list(citations)
    if not answer or len(citations) < 2:
        return citations, []

    sources = {c.source for c in citations}
    if len(sources) < 2:
        return citations, []

    sentences = [s for s in _split_sentences_terms(answer) if s]
    support_hits: Dict[str, int] = {}
    support_chars: Dict[str, int] = {}
    unsupported: Set[int] = set()
    for terms, sentence in sentences:
        best = _best_supporter(terms, citations, min_containment=min_containment,
                               min_terms=min_terms)
        if best is None:
            continue
        _, _, _, citation = best
        support_hits[citation.source] = support_hits.get(citation.source, 0) + 1
        support_chars[citation.source] = support_chars.get(citation.source, 0) + len(sentence)

    if not support_hits:
        return citations, []

    # 裁剪策略：**只丢弃"整篇都没有任何句子支撑"的来源**。
    # 这是可以客观判定的信号 —— 该论文的片段既没被答案句子用到、答案里也没有指向它的编号，
    # 说明它只是被检索顺带召回（实测：用三篇无关论文的页码去支撑 Pipe-YOLO 的超参）。
    # 反过来，只要有句子能被它支撑（跨文献归纳题里每篇都承担一部分），就一律保留，
    # 这样既不会漏引多来源答案，也不会保留纯噪声条目。
    # 另：答案里显式引用过的编号一律保留，交给可疑引用筛查环节判断。
    used_indices = set(parse_citation_indices(answer))
    supported_sources = set(support_hits)
    kept: List[Citation] = []
    dropped: List[Citation] = []
    for citation in citations:
        if citation.source in supported_sources or citation.index in used_indices:
            kept.append(citation)
        else:
            dropped.append(citation)
    kept.sort(key=lambda c: c.index)
    dropped.sort(key=lambda c: c.index)
    return kept, dropped


def _split_sentences_terms(answer: str) -> List[Tuple[Set[str], str]]:
    """把答案切成 (词项集合, 原句) 列表，供主导来源判定使用。"""
    raw = re.split(r"(?<=[。！？；!?;])|\n{2,}", answer or "")
    out: List[Tuple[Set[str], str]] = []
    for piece in raw:
        sentence = piece.strip()
        if len(sentence) < 6:
            continue
        terms = set(tokenize(sentence))
        if terms:
            out.append((terms, sentence))
    return out


def is_thin_snippet(text: str, *, min_chars: int = THIN_SNIPPET_CHARS) -> bool:
    """片段是否"薄"——去掉标题式重复短词后信息量过小。

    典型来源：PDF 页首标题块（整块正文只有一个"神经网络"），却因为与查询词
    高度重合而拿到最高相似度（实测 0.9996），被模型当成首选引用，出现
    "答案对了、引用指到几乎空的标题块"的现象。
    """
    terms = [t for t in tokenize(text or "")]
    if not terms:
        return True
    # 去掉只出现一次的超短词后，剩下的字符量才代表真正可用信息
    meaningful = "".join(t for t in terms if len(t) > 1) or "".join(terms)
    return len(meaningful) < min_chars


def _support(sentence_terms: Set[str], snippet: str) -> Tuple[float, float, int]:
    """返回 (词项蕴含度, Jaccard, 重叠词数)：句子的词有多大比例能在资料里找到。"""
    snippet_terms = set(tokenize(snippet or ""))
    if not sentence_terms or not snippet_terms:
        return 0.0, 0.0, 0
    overlap = sentence_terms & snippet_terms
    containment = len(overlap) / len(sentence_terms)
    return containment, jaccard(sentence_terms, snippet_terms), len(overlap)


def _best_supporter(
    sentence_terms: Set[str],
    citations: Sequence[Citation],
    *,
    exclude: Optional[Set[int]] = None,
    min_containment: float = SUPPORT_CONTAINMENT,
    min_terms: int = MIN_SUPPORT_TERMS,
    prefer_thin: bool = False,
) -> Optional[Tuple[float, float, int, Citation]]:
    """在资料里找蕴含度最高的支撑来源；不达标返回 None。"""
    excluded = exclude or set()
    scored: List[Tuple[float, float, int, Citation]] = []
    for citation in citations:
        if citation.index in excluded:
            continue
        if is_thin_snippet(citation.snippet) and not prefer_thin:
            continue
        containment, jaccard_score, overlap = _support(sentence_terms, citation.snippet)
        if containment < min_containment or overlap < min_terms:
            continue
        scored.append((containment, jaccard_score, overlap, citation))
    if not scored:
        return None
    scored.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)
    return scored[0]


def realign_citations(
    answer: str,
    citations: Sequence[Citation],
    *,
    min_containment: float = SUPPORT_CONTAINMENT,
    min_terms: int = MIN_SUPPORT_TERMS,
    prefer_thin: bool = False,
) -> Tuple[str, List[Dict[str, Any]], List[Dict[str, Any]]]:
    """把答案里的 ``[n]`` 改指**真正支撑该句**的资料。

    动机（实测）：模型给的编号经常只反映"检索排序"，而不是"哪条资料支撑这句话"。
    典型表现是首句引用 ``[1][2]``，而这两条是页首标题块（正文只有一个词），
    这句话真正的出处是排在第 3、4 位的正文块。

    做法：按句切分，对每个含 ``[n]`` 的句子，在所有资料里找**词项蕴含度**最高的一条；
    蕴含度达标才改写编号，并把改动记录进 ``changes`` 供审计。语义等价改写的句子
    无法靠词项匹配识别，这类会进 ``unsupported``（由调用方交给人工/评测复核）。

    Args:
        prefer_thin: 为 True 时允许把"薄片段"也当作支撑来源（默认不允许 ——
            标题块不该成为结论依据）。

    Returns:
        ``(新答案, changes, unsupported)``；没有任何句子需要处理时原样返回。
    """
    citations = list(citations)
    if not answer or not citations:
        return answer, [], []

    changes: List[Dict[str, Any]] = []
    unsupported: List[Dict[str, Any]] = []
    by_index = {c.index: c for c in citations}

    def _replace(sentence: str) -> str:
        """处理一段文本（形如「…结论。[1][2]」），返回改写后的文本。

        判定规则（**保守优先**，宁可漏改也不改错）：

        1. 被引资料里**至少有一条能支撑**该段（非薄片段 + 蕴含度达标）→ 不动；
        2. 被引资料**全都不支撑**（标题式薄片段 / 蕴含度不足）→ 改指蕴含度最高的
           资料（这才是实测那个"答案对、引用指向页首标题块"的真问题）；
        3. 连"最佳支撑来源"都达不到阈值 → 不改写，记入 ``unsupported`` 交给人工复核
           （语义等价改写靠词项匹配识别不了，不能瞎猜）。

        注意：这里按**引用标记组**定位，不按句号切分 —— 句号切分会把 ``[1]``
        这类标记甩到下一段，导致永远匹配不到资料（实测踩过）。
        """
        indices = parse_citation_indices(sentence)
        if not indices:
            return sentence

        plain = _CITATION_GROUP_RE.sub("", sentence)
        sentence_terms = set(tokenize(plain))
        if not sentence_terms:
            return sentence

        cited = [by_index[i] for i in indices if i in by_index]
        non_thin_cited = [c for c in cited if not is_thin_snippet(c.snippet)]
        if any(
            _support(sentence_terms, c.snippet)[0] >= min_containment
            and _support(sentence_terms, c.snippet)[2] >= min_terms
            for c in non_thin_cited
        ):
            return sentence                       # 规则 1：已有引用站得住，不动

        best = _best_supporter(
            sentence_terms, citations,
            min_containment=min_containment, min_terms=min_terms, prefer_thin=prefer_thin,
        )
        if best is None:
            if not cited:
                return sentence
            if not non_thin_cited:
                reason = "检索到的资料均为标题式薄片段，无法判定来源"
            else:
                reason = "未找到与句子内容重叠足够的资料（可能为归纳/改写）"
            unsupported.append({
                "sentence": plain.strip(),
                "reason": reason,
                "indices": indices,
            })
            return sentence                       # 规则 3：不改，标疑

        containment, jaccard_score, _overlap, citation = best
        if indices == [citation.index]:
            return sentence                       # 已指向唯一最佳来源（含薄片段被剔除的情形）

        changes.append({
            "sentence": plain.strip(),
            "from": indices,
            "to": citation.index,
            "source": citation.label(),
            "containment": round(containment, 4),
            "jaccard": round(jaccard_score, 4),
            "reason": "原编号所指资料不支撑该结论，已改指检索到的最佳支撑来源",
        })
        # 原标记**整体替换**为最佳来源：不能只换第一个，否则残留的 [2] 仍指向
        # 不支撑结论的薄片段（实测：会变成「…[3][2]」这种一半对一半错的样子）
        head = _CITATION_GROUP_RE.sub("", sentence).rstrip()
        return f"{head}[{citation.index}]"        # 规则 2

    rebuilt: List[str] = []
    for line in answer.splitlines(keepends=True):
        if not line.strip():
            rebuilt.append(line)
            continue
        # 按引用标记组切分：marker 与它前面的文本合并成一段（"上文 + [n]"）
        pieces = _CITATION_SPLIT_RE.split(line)
        merged: List[str] = []
        for piece in pieces:
            if not piece:
                continue
            if _CITATION_GROUP_RE.fullmatch(piece) and merged:
                merged[-1] += piece
            else:
                merged.append(piece)
        rebuilt.append("".join(_replace(part) for part in merged))
    new_answer = "".join(rebuilt)

    # 复查编号合法性：改写后若出现超出范围的编号，回退原答案（保证绝不放坏数据出去）
    if any(index not in by_index for index in parse_citation_indices(new_answer)):
        return answer, [], unsupported
    return new_answer, changes, unsupported


def _markers_of(indices: Sequence[int]) -> str:
    """把编号列表还原成连写标记，如 [1, 2] → ``[1][2]``。"""
    return "".join(f"[{index}]" for index in indices)
