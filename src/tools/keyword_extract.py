"""关键词提取工具（方案 5.3.2 第 4 项）。

纯离线算法（不依赖任何模型），流程分四步，每一步都能解释：

1. **切段** —— 按标点/空白、疑问词（如何/什么/为什么…）与少数虚词（的/了/之…）
   把文本切成短语段。中文没有空格，这一步是替代分词的关键：它保证候选词
   **不会横跨词边界**（否则会切出"制如何提升小"这种碎片）。
2. **段内生成候选** —— 每段内生成 2–6 字 n-gram；段落本身若不超过 8 字，
   也作为一个候选并加成（短段通常就是一个术语，如"注意力机制"）。
3. **打分** —— ``词频 × 词长 × 位置 × 边缘 × 类型``：

   ======  ==============================================================
   因子     说明
   ======  ==============================================================
   词频     相对最高频次归一化（重复出现的才是主题词）
   词长     越长越具体；上限 6 字（覆盖"卷积神经网络"）
   位置     出现在前 30% 的略加权（标题/摘要区）
   边缘     以虚词/套话开头结尾的碎片降权（"本文提出一种"）
   类型     英文术语与数字/百分数加成（ImageNet、85.2%）
   ======  ==============================================================

4. **去重** —— 丢弃与已选词在原文中**字符区间重叠**的候选，以及二元组高度重叠
   的错位切分（"注意力机制" vs "意力机制"）。

中英文混排的停用词表直接复用模块一 :mod:`src.text_utils`，保证与检索层口径一致 ——
否则"关键词"和"检索命中"会对不上。
"""

from __future__ import annotations

import re
from typing import Any, Dict, Iterable, List, Sequence, Set

from src.text_utils import _STOPWORDS, normalize_text, tokenize
from src.tools.base import BaseTool, ToolError, ToolResult

_CJK_RUN_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]+")
_LATIN_RE = re.compile(r"[A-Za-z][A-Za-z0-9]*(?:[._\-][A-Za-z0-9]+)*")
_NUMBER_RE = re.compile(r"\d+(?:\.\d+)?%?")
# 段落切分：标点/空白 + 疑问请求词 + 少量虚词（保守选择，避免把词内字符切开）
_SEGMENT_SPLIT_RE = re.compile(
    r"[。！？；;，,、：:\.\!\?\(\)\[\]（）【】“”\"'\s]+|"
    r"(?:如何|怎么|怎样|为什么|为何|什么|哪些|哪个|哪种|是否|多少|请问|请|帮我|介绍|说明|解释|"
    r"以及|并且|同时|然后|我们|本文|的|了|之|其|该|此)"
)
# 中文候选词长度：2-6 字（覆盖「注意力机制」「卷积神经网络」）
_CJK_NGRAM_SIZES = (2, 3, 4, 5, 6)
# 整段即候选（短段）时的加成：短段通常就是一个完整术语
_EXACT_SEGMENT_BONUS = 1.35
_EXACT_SEGMENT_MAX_LEN = 8
_LATIN_BONUS = 1.20          # 英文术语（ImageNet / Transformer）信息量高
_SINGLE_CHAR_WEIGHT = 0.35
# 以虚词/套话开头或结尾的 n-gram 基本都是"切歪的碎片"
# （"本文提出一种""基于注意"），给一个分数惩罚而不是直接丢弃 ——
# 因为它们偶尔也是真词（如"基于图的"）。
_WEAK_EDGE_RE = re.compile(
    r"^(?:本文|本人|一种|一个|我们|提出|基于|随着|利用|通过|采用|由于|为了|可以|能够|"
    r"具有|以及|同时|并且|因此|其中|但是|如果|虽然|关于|主要|不同|各种|大量|相应"
    r"|于|由|以|从|对|把|被|而|并|则|即|就|还|也|都|很|更|最|再|又|才|只|仅|出|取|得|使|让|向|给)"
    r"|(?:的|了|和|与|在|是|为|及|或|等|中|上|下|之|其|该|此|于|由|以|从|对|把|被|而|并|则|即)$"
)
_WEAK_EDGE_PENALTY = 0.5
_EXTRA_STOPWORDS = {
    "本文", "我们", "研究", "方法", "结果", "以及", "进行", "通过", "基于", "不同",
    "可以", "这些", "一个", "如图", "如表", "所示", "其中", "因此", "然而", "为了",
    "the", "and", "for", "with", "that", "this", "are", "was", "from", "using",
}


def _split_segments(text: str) -> List[str]:
    """按标点/疑问词/虚词把文本切成短语段（替代分词的关键一步）。"""
    return [piece.strip() for piece in _SEGMENT_SPLIT_RE.split(text) if piece and piece.strip()]


def _candidate_terms(text: str) -> Dict[str, Dict[str, Any]]:
    """生成候选词及其属性。

    Returns:
        ``{term: {"count": 频次, "exact": 是否整段, "latin": 是否英文术语}}``
    """
    candidates: Dict[str, Dict[str, Any]] = {}
    lowered = text.lower()

    def add(term: str, *, exact: bool = False, latin: bool = False) -> None:
        if not term:
            return
        entry = candidates.setdefault(term, {"count": 0, "exact": False, "latin": latin})
        entry["count"] += 1
        entry["exact"] = entry["exact"] or exact
        entry["latin"] = entry["latin"] or latin

    for segment in _split_segments(text):
        cjk_runs = _CJK_RUN_RE.findall(segment)
        for run in cjk_runs:
            for size in _CJK_NGRAM_SIZES:
                for start in range(len(run) - size + 1):
                    term = run[start:start + size]
                    if any(ch in _STOPWORDS for ch in term):
                        continue
                    if term in _EXTRA_STOPWORDS:
                        continue
                    add(term, exact=(term == segment and len(segment) <= _EXACT_SEGMENT_MAX_LEN))
            # 整个短段本身也是候选（"注意力机制" 这类完整术语）
            if len(run) <= _EXACT_SEGMENT_MAX_LEN and run not in _EXTRA_STOPWORDS:
                add(run, exact=True)

        for match in _LATIN_RE.finditer(segment):
            term = match.group(0).lower()
            if len(term) >= 3 and term not in _STOPWORDS and term not in _EXTRA_STOPWORDS:
                add(term, latin=True)

    for match in _NUMBER_RE.finditer(text):
        term = match.group(0)
        if len(term) < 3 and "%" not in term:
            continue
        if term not in candidates:
            candidates[term] = {"count": 0, "exact": False, "latin": False}
        candidates[term]["count"] = max(candidates[term]["count"], lowered.count(term.lower()))
    return candidates


def extract_keywords(
    text: str,
    *,
    top_k: int = 8,
    max_chars: int = 20000,
    min_count: int = 1,
) -> List[Dict[str, Any]]:
    """抽取关键词，返回 ``[{keyword, score, count, length, position}]``。"""
    body = normalize_text(text or "")[:max_chars]
    if not body.strip() or top_k <= 0:
        return []

    candidates = _candidate_terms(body)
    if not candidates:
        return []

    max_count = max(entry["count"] for entry in candidates.values()) or 1
    first_positions: Dict[str, int] = {}
    length = max(len(body), 1)
    for term in candidates:
        position = body.lower().find(term)
        first_positions[term] = position if position >= 0 else length

    scored: List[Dict[str, Any]] = []
    for term, entry in candidates.items():
        count = entry["count"]
        if count < min_count:
            continue
        size = len(term)
        length_weight = 1.0 + 0.10 * max(size - 2, 0) if not term.isascii() else (
            1.0 + min(size, 12) / 20.0
        )
        if size == 1:
            length_weight = _SINGLE_CHAR_WEIGHT
        position_ratio = first_positions[term] / length
        position_weight = 1.10 if position_ratio <= 0.30 else 1.0
        edge_weight = _WEAK_EDGE_PENALTY if _WEAK_EDGE_RE.search(term) else 1.0
        exact_weight = _EXACT_SEGMENT_BONUS if entry.get("exact") else 1.0
        type_weight = _LATIN_BONUS if entry.get("latin") else 1.0
        score = (
            (count / max_count) * length_weight * position_weight
            * edge_weight * exact_weight * type_weight
        )
        scored.append(
            {
                "keyword": term,
                "score": round(score, 4),
                "count": count,
                "length": size,
                "position": first_positions[term],
                "exact_segment": bool(entry.get("exact")),
            }
        )

    scored.sort(key=lambda item: (-item["score"], -item["length"], item["keyword"]))

    # 去重分两种：
    # 1) 高度重叠的错位切分（"注意力机制" vs "意力机制"）：按二元组 Jaccard 判定；
    # 2) 同一段文字里互相覆盖的 n-gram（"一种基于注意" 与 "注意力机制" 在原文中
    #    位置重叠）：按"字符区间不重叠"贪心挑选 —— 这是中文无分词场景下最有效的
    #    一句去噪规则，否则 top_k 会被同一句的碎片占满。
    picked: List[Dict[str, Any]] = []
    spans: List[tuple] = []

    def bigrams(term: str) -> set:
        return {term[i:i + 2] for i in range(len(term) - 1)} if len(term) > 2 else {term}

    for item in scored:
        term = item["keyword"]
        start = item["position"]
        end = start + len(term)
        if any(start < span_end and end > span_start for span_start, span_end in spans):
            continue
        terms = bigrams(term)
        redundant = False
        for chosen in picked:
            other = chosen["keyword"]
            if term != other and term in other and item["count"] <= chosen["count"]:
                redundant = True
                break
            if term != other:
                other_terms = bigrams(other)
                union = terms | other_terms
                if union and len(terms & other_terms) / len(union) >= 0.6:
                    redundant = True
                    break
        if redundant:
            continue
        picked.append(item)
        spans.append((start, end))
        if len(picked) >= top_k:
            break
    return picked


class KeywordExtractTool(BaseTool):
    """从文本或问题中抽取核心关键词。"""

    name = "keyword_extract"
    description = (
        "从一段文本或用户问题中提取核心关键词（中英混排均可），返回按重要度排序的关键词表。"
        "适合在检索前拆解问题、或为论文生成主题标签。"
    )
    parameters = {
        "type": "object",
        "properties": {
            "text": {"type": "string", "description": "待提取的文本。"},
            "question": {"type": "string", "description": "待提取的问题（与 text 二选一）。"},
            "top_k": {"type": "integer", "description": "返回的关键词数量，默认 8。"},
        },
        "required": [],
    }
    aliases = {"query": "question", "input": "text", "content": "text", "k": "top_k"}
    primary_parameter = "question"

    def run(
        self,
        text: str = "",
        question: str = "",
        top_k: Any = 8,
        **kwargs: Any,
    ) -> ToolResult:
        source = (text or "").strip() or (question or "").strip()
        if not source:
            raise ToolError(
                "text 与 question 至少要给一个",
                suggestion="例如 keyword_extract(text=\"...\") 或 keyword_extract(question=\"ViT 的 patch 大小\")",
            )
        try:
            limit = int(top_k)
        except (TypeError, ValueError):
            limit = 8
        limit = max(1, min(limit, 50))

        keywords = extract_keywords(source, top_k=limit)
        if not keywords:
            return ToolResult(
                ok=False,
                content="未能从给定内容中提取出关键词（文本可能过短或全是停用词）。",
                error="没有可用的候选词",
                metadata={"source_length": len(source), "keywords": []},
            )

        lines = [f"关键词（{len(keywords)} 个，按重要度排序）："]
        for index, item in enumerate(keywords, start=1):
            lines.append(f"{index}. {item['keyword']}（score={item['score']}，出现 {item['count']} 次）")

        return ToolResult(
            ok=True,
            content="\n".join(lines),
            metadata={
                "keywords": keywords,
                "keyword_texts": [item["keyword"] for item in keywords],
                "source": "question" if (not text and question) else "text",
                "source_length": len(source),
                "algorithm": "tf×length×position（离线，无模型）",
            },
        )

    def extract_list(self, text: str, top_k: int = 8) -> List[str]:
        """便捷方法：只要关键词字符串列表（供 Agent/路由直接使用）。"""
        return [item["keyword"] for item in extract_keywords(text, top_k=top_k)]
