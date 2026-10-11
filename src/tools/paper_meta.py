"""论文元信息提取工具（方案 5.3.2 第 2 项）。

从已入库论文中抽取 **标题 / 作者 / 年份 / DOI / 摘要 / 关键词**。

实现策略（重要，决定结果可信度）
--------------------------------
走**启发式规则**而不是让模型"读一遍然后编"：PDF 首页排版千差万别，
小模型很容易把期刊名当标题、把引用年份当年份。所以：

1. 只在首页（前 2 页）范围内找，且每条结果都带 ``evidence``（命中的原文行）
   与 ``extracted_by="heuristic"`` 标记 —— **抽不到就如实留空**，不猜测；
2. 摘要 / 关键词按显式标签（"摘要""Abstract""关键词""Keywords"）截取，
   没有标签就不返回，避免把正文当摘要；
3. 命中不到时返回失败结果并列出知识库里有哪些论文，便于 Agent 换指称重试。

未命中的字段会在 ``metadata.missing`` 中列出，前端可直接显示"未提取到"。
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

from src.tools._corpus import PaperRef, list_papers, match_papers
from src.tools.base import BaseTool, ToolError, ToolResult

SUPPORTED_FIELDS = ("title", "authors", "year", "doi", "abstract", "keywords", "venue", "pages")

_ABSTRACT_LABEL_RE = re.compile(r"(?:摘\s*要|内容摘要|Abstract)\s*[:：]?", re.IGNORECASE)
_ABSTRACT_STOP_RE = re.compile(
    r"(?:关\s*键\s*词|关键词|Keywords?|1\s*[\.、]?\s*(?:引言|绪论|Introduction)|引\s*言|绪\s*论)",
    re.IGNORECASE,
)
_KEYWORDS_LABEL_RE = re.compile(r"(?:关\s*键\s*词|Keywords?)\s*[:：]?", re.IGNORECASE)
_DOI_RE = re.compile(r"10\.\d{4,9}/[-._;()/:A-Za-z0-9]+")
_YEAR_RE = re.compile(r"(?<!\d)((?:19|20)\d{2})(?!\d)")
_AUTHOR_LABEL_RE = re.compile(r"(?:作\s*者|作者姓名|Authors?)\s*[:：]?\s*([^\n]{2,120})", re.IGNORECASE)
_VENUE_RE = re.compile(
    r"([^\n]{0,40}(?:学报|期刊|杂志|会议|Proceedings|Conference|Journal|Transactions|Symposium)[^\n]{0,40})",
    re.IGNORECASE,
)
_TITLE_BAD_WORDS = re.compile(
    r"(?:摘要|Abstract|关键词|Keywords|目录|DOI|doi|http|www\.|第\s*\d+\s*页|作者|通讯作者|"
    r"收稿日期|基金项目|中图分类号|学校代码|学号|指导教师|本科毕业设计|学位论文)",
    re.IGNORECASE,
)
# 章节号（"1 引言" / "2.1 方法"）与章标题（"第一章 绪论"）都是正文，不是论文标题
_SECTION_NUMBER_RE = re.compile(r"^\d+(?:\.\d+)*[\s、\.]|^第\s*[一二三四五六七八九十百\d]+\s*[章节篇部分]")
# 段落切分：换行、句末标点，以及各类标签前的位置。
# 为什么要切句末标点：PDF 抽取出的中文常把整页并成一行（模块一 normalize_text 会
# 去掉中文之间的硬换行），只按 "\n" 分行会导致"标题"把整页正文都吞进去。
_SEGMENT_SPLIT_RE = re.compile(
    r"[\n。；;]+"
    r"|(?=(?:摘\s*要|关\s*键\s*词|Abstract|Keywords?|DOI|doi|收稿日期|作者|中图分类号|基金项目)"
    r"\s*[:：])"
)
_NAME_ITEM_RE = re.compile(r"^[\u4e00-\u9fff]{2,4}$")
_LATIN_NAME_RE = re.compile(r"^[A-Z][a-zA-Z.\-']+(?:\s+[A-Z][a-zA-Z.\-']+){1,3}$")

# 首页"署名行"的两种写法：中文姓名用顿号/逗号分隔，英文姓名用逗号分隔
_NAME_RUN_RE = re.compile(r"[\u4e00-\u9fff]{2,8}(?:\s*[、,，]\s*[\u4e00-\u9fff]{2,8})+")
_LATIN_NAME_RUN_RE = re.compile(
    r"[A-Z][a-zA-Z.\-']+(?:\s+[A-Z][a-zA-Z.\-']+){0,3}(?:\s*,\s*[A-Z][a-zA-Z.\-']+(?:\s+[A-Z][a-zA-Z.\-']+){0,3}){1,5}"
)
# 中文姓名没有空格分隔，又常与标题、期刊名连成一串，因此用"姓氏表 + 分隔符"
# 反向切出姓名：先按顿号/逗号切段，再把每段修剪成 姓+名（1~2 字），
# 这样 "研究张三、李四、王五南京农业大学学报" 能还原成 张三/李四/王五。
_SURNAMES = set(
    "王李张刘陈杨黄赵吴周徐孙马朱胡郭何高林罗郑梁谢宋唐许韩冯邓曹彭曾肖田董袁潘于蒋蔡余杜"
    "叶程苏魏吕丁任沈姚卢姜崔钟谭陆汪范金石廖贾夏韦付方白邹孟熊秦邱江尹薛闫段雷侯龙史陶黎"
    "贺顾毛郝龚邵万钱严覃武戴莫孔向汤温康施文庞樊兰殷颜倪牛章鲁葛伍申尤毕聂焦柳骆祝纪梅盛"
    "童裴翁欧安常乔连尚辛柯管柴蒙鲍华喻祁蒲房滕屈饶解牟艾阳时穆农司卓古吉缪简车项南盘"
)
_COMPOUND_SURNAMES = (
    "欧阳", "太史", "端木", "上官", "司马", "东方", "独孤", "南宫", "夏侯", "诸葛",
    "尉迟", "皇甫", "公孙", "慕容", "长孙", "宇文", "司徒", "司空", "令狐", "轩辕",
    "百里", "呼延", "东郭", "西门", "第五", "赫连", "澹台", "公冶", "拓跋", "闻人",
)
# 标题尾部常见的期刊/卷期信息（标题后紧跟这些就该切断）
_TRAILING_META_RE = re.compile(
    r"第\s*\d+\s*[卷期]|\d{4}\s*年|[\u4e00-\u9fff]{0,8}(?:学报|期刊|杂志|出版社|大学学报)"
)
_TITLE_BAD_WORDS = re.compile(
    r"(?:摘要|Abstract|关键词|Keywords|目录|DOI|doi|http|www\.|第\s*\d+\s*页|作者|通讯作者|"
    r"收稿日期|基金项目|中图分类号|学校代码|学号|指导教师|本科毕业设计|学位论文"
    r"|学报|期刊|杂志|出版社|University|Journal|Conference|Proceedings)",
    re.IGNORECASE,
)


def _clean_lines(text: str) -> List[str]:
    """把首页文本切成"行/短片段"，供标题、作者等规则匹配。"""
    lines: List[str] = []
    for raw in _SEGMENT_SPLIT_RE.split(text or ""):
        piece = (raw or "").strip()
        if piece:
            lines.append(piece)
    return lines


def _looks_like_title(line: str) -> bool:
    if not (6 <= len(line) <= 120):
        return False
    if _TITLE_BAD_WORDS.search(line):
        return False
    if _SECTION_NUMBER_RE.match(line):
        return False
    if "：" in line or ":" in line:
        return False
    if line.count("，") + line.count(",") > 2:
        return False
    if not re.search(r"[\u4e00-\u9fffA-Za-z]", line):
        return False
    return True


def _plausible_names(segment: str) -> List[tuple]:
    """列出一个片段里所有可能的"姓+名"切法，返回 ``[(起始位置, 姓名)]``（位置从右往左）。

    中文姓名没有空格，且姓氏表里的字（方、文、白、常…）本身也是常用字，
    因此在被合并的首页文本里"最左匹配"会切出「方法研」这种假姓名
    （"…分类方法研究张三…"）。这里改为**列出全部候选**，
    再由 :func:`_find_name_run` 用"署名长度一致"的约束挑最合理的一个。
    """
    text = (segment or "").strip()
    results: List[tuple] = []
    for start in range(len(text) - 2, -1, -1):          # 从右往左，优先靠右的切法
        rest = text[start:]
        for compound in _COMPOUND_SURNAMES:
            if rest.startswith(compound) and len(rest) >= len(compound) + 1:
                for extra in (2, 1):
                    if len(rest) >= len(compound) + extra:
                        results.append((start, rest[: len(compound) + extra]))
        if rest[0] in _SURNAMES and len(rest) >= 2:
            # 同时给出"姓+1字"和"姓+2字"两种候选：姓名长度一致约束下才能选对
            # （"王五南京农业大学" → 给出 王五 / 王五南，最终由长度投票选中 王五）
            for extra in (1, 2):
                if len(rest) >= 1 + extra:
                    results.append((start, rest[: 1 + extra]))
    # 去重并保持"靠右优先、短名优先"的顺序
    seen: set = set()
    ordered: List[tuple] = []
    for start, name in sorted(results, key=lambda item: (-item[0], len(item[1]))):
        if name in seen:
            continue
        seen.add(name)
        ordered.append((start, name))
    return ordered


def _parse_name_segment(segment: str, target_length: int = 0) -> tuple[str, int]:
    """切出一个中文姓名，返回 ``(姓名, 起始位置)``。

    取"整段恰好等于姓名"的候选；没有这样的候选时取最短候选（段尾通常是
    机构、期刊等噪声，如"王五南京农业大学" → 王五）。
    """
    text = (segment or "").strip()
    candidates = _plausible_names(text)
    if not candidates:
        return "", -1
    exact = [item for item in candidates if item[0] == 0 and len(item[1]) == len(text)]
    if exact:
        return exact[0][1], exact[0][0]
    at_zero = [item for item in candidates if item[0] == 0]
    pool = at_zero or candidates
    if target_length:
        matched = [item for item in pool if len(item[1]) == target_length]
        if matched:
            return matched[0][1], matched[0][0]
    shortest = min(pool, key=lambda item: len(item[1]))
    return shortest[1], shortest[0]


def _find_name_run(text: str) -> Optional[tuple]:
    """在文本中寻找"多个姓名用顿号/逗号连接"的署名串。

    分段规则：首个作者名片段的前面可能混入标题文字（"…分类方法研究张三、李四…"），
    因此**第一段取最靠右的姓名候选**，其余各段**取段首候选** ——
    这一条结构约束来自署名行的写法：分隔符之后紧跟着下一个姓名。

    Returns:
        ``(start, end, names)``：署名串中真实姓名的起止位置与姓名列表；
        找不到时返回 ``None``。
    """
    for match in _NAME_RUN_RE.finditer(text or ""):
        raw = match.group(0)
        segments = [item.strip() for item in re.split(r"[、,，]", raw) if item.strip()]
        if len(segments) < 2:
            continue
        if any(not _plausible_names(item) for item in segments):
            continue

        # 纯姓名段（候选恰好覆盖整段）的长度用于投票，得到该署名行的姓名长度
        votes: List[int] = []
        for item in segments:
            exact = [c for c in _plausible_names(item) if c[0] == 0 and len(c[1]) == len(item)]
            if exact:
                votes.append(len(exact[0][1]))
        target = 0
        if votes:
            counter: Dict[int, int] = {}
            for value in votes:
                counter[value] = counter.get(value, 0) + 1
            target = max(counter.items(), key=lambda kv: (kv[1], kv[0]))[0]

        parsed: List[tuple] = []
        for index, item in enumerate(segments):
            if index == 0:
                pool = _plausible_names(item)
                matched = [c for c in pool if target and len(c[1]) == target]
                parsed.append(matched[0] if matched else pool[0])
            else:
                name, start = _parse_name_segment(item, target)
                if not name:
                    break
                parsed.append((start, name))
        if len(parsed) != len(segments) or any(not name for _, name in parsed):
            continue

        start = match.start() + parsed[0][0]
        last_offset = len(raw) - len(segments[-1])
        last_start, last_name = parsed[-1]
        end = match.start() + last_offset + last_start + len(last_name)
        return start, end, [name for _, name in parsed]

    latin = _LATIN_NAME_RUN_RE.search(text or "")
    if latin:
        names = _split_names(latin.group(0))
        if len(names) >= 2:
            return latin.start(), latin.end(), names
    return None


def _split_names(payload: str) -> List[str]:
    cleaned = re.sub(r"(?:等|et\s+al\.?)", "", payload, flags=re.IGNORECASE)
    cleaned = re.sub(r"[\d\*†‡§¶]", "", cleaned)
    items = [part.strip(" ,，、;；") for part in re.split(r"[,，、;；/]| and ", cleaned)]
    return [item for item in items if item]


def _split_header(piece: str) -> tuple[str, str, str, str]:
    """从一段（可能被合并的）首页文本里切出「标题 / 作者 / 尾部信息 / 依据」。

    为什么需要它：模块一的 ``normalize_text`` 会去掉中文之间的硬换行
    （PDF 断行修复），于是首页的"标题 + 作者 + 期刊信息"经常被拼成一行。
    只在 "\n" 上分行无法还原标题，必须按"署名特征"反向切开：

    1. 找到由顿号/逗号连接的姓名串（张三、李四、王五）→ 它之前是标题、
       它本身是作者、它之后通常是期刊/卷期信息；
    2. 再从标题里切掉尾部的期刊/卷期信息作为兜底。
    """
    text = (piece or "").strip()
    title = text
    authors = ""
    tail = ""
    evidence = ""

    run = _find_name_run(text)
    if run is not None:
        start, end, names = run
        head = text[:start].strip(" ,，、:：")
        tail = text[end:].strip(" ,，、:：")
        if head:
            title = head
            authors = "、".join(names)
            evidence = f"按署名串切分（作者：{authors}）"
        else:
            # 整段就是署名（标题在上一段）
            authors = "、".join(names)
            evidence = f"整段即署名（作者：{authors}）"
    else:
        label = _AUTHOR_LABEL_RE.search(text)
        if label:
            head = text[: label.start()].strip(" ,，、:：")
            if head:
                title = head
            authors = "、".join(_split_names(label.group(1)))
            evidence = "按作者标签切分"

    if authors:
        meta = _TRAILING_META_RE.search(title)
        if meta and meta.start() > 0:
            title = title[: meta.start()].strip(" ,，、:：")
            evidence = (evidence + "；" if evidence else "") + f"切掉标题尾部「{meta.group(0)[:20]}」"

    return title.strip(), authors.strip(), tail, evidence


def _extract_title(lines: Sequence[str]) -> tuple[str, str]:
    for index, line in enumerate(lines[:15]):
        candidate, _, _, split_evidence = _split_header(line)
        if _looks_like_title(candidate):
            detail = split_evidence or "整行即标题"
            return candidate, f"第 {index + 1} 个片段：{candidate[:60]}（{detail}）"
        if _looks_like_title(line):
            return line, f"整行符合标题特征（第 {index + 1} 个片段）：{line[:60]}"
    return "", ""


def _extract_authors(lines: Sequence[str], title: str) -> tuple[str, str]:
    for index, line in enumerate(lines[:20]):
        match = _AUTHOR_LABEL_RE.search(line)
        if match:
            names = _split_names(match.group(1))
            if names:
                return "、".join(names), f"按作者标签命中（第 {index + 1} 个片段）"
    for index, line in enumerate(lines[:10]):
        _, authors, _, evidence = _split_header(line)
        if authors:
            return authors, f"按署名串命中（第 {index + 1} 个片段）：{evidence}"
    # 标题后 1–3 段内，若一段由多个短姓名组成，判为作者行
    if title:
        try:
            start = lines.index(title) + 1
        except ValueError:
            start = 0
        for offset in range(start, min(start + 3, len(lines))):
            line = lines[offset]
            names = _split_names(line)
            if len(names) < 2 or len(line) > 120:
                continue
            if all(_NAME_ITEM_RE.match(n) or _LATIN_NAME_RE.match(n) for n in names):
                return "、".join(names), f"标题后紧邻的署名片段（第 {offset + 1} 个）：{line[:60]}"
    return "", ""


def _extract_year(text: str) -> tuple[str, str]:
    candidates: Dict[str, int] = {}
    for match in _YEAR_RE.finditer(text[:4000]):
        year = match.group(1)
        candidates[year] = candidates.get(year, 0) + 1
    if not candidates:
        return "", ""
    # 取出现次数最多、同频取更大的年份（首页重复出现的多为定稿/出版年）
    best = sorted(candidates.items(), key=lambda item: (-item[1], -int(item[0])))[0]
    return best[0], f"首页出现 {best[1]} 次（候选：{sorted(candidates)}）"


def _extract_doi(text: str) -> tuple[str, str]:
    match = _DOI_RE.search(text[:6000])
    if match:
        return match.group(0).rstrip(".,;)"), f"命中 DOI 正则：{match.group(0)[:40]}"
    return "", ""


def _extract_labeled_block(
    text: str,
    start_re: re.Pattern,
    stop_re: re.Pattern,
    *,
    max_chars: int,
    min_chars: int = 15,
) -> tuple[str, str]:
    """按显式标签截取一段内容（摘要 / 关键词）。

    ``min_chars`` 用来挡住"只有标签没有内容"的情况：摘要通常较长（15 字起），
    而关键词列表常常很短（"注意力机制；图像分类"只有 10 字），因此两者阈值不同。
    """
    flat = re.sub(r"[ \t]+", " ", text)
    start = start_re.search(flat)
    if not start:
        return "", ""
    tail = flat[start.end():]
    stop = stop_re.search(tail)
    block = (tail[: stop.start()] if stop else tail).strip()
    block = re.sub(r"\s*\n\s*", " ", block).strip()
    block = block.lstrip("：: ").strip()
    if len(block) < min_chars:
        return "", ""
    return block[:max_chars], f"按「{start.group(0).strip()}」标签截取"


def extract_metadata(paper: PaperRef, fields: Sequence[str] = SUPPORTED_FIELDS) -> Dict[str, Any]:
    """对单篇论文做启发式元信息抽取，返回字段值 + 证据 + 缺失清单。"""
    head = paper.head_text(pages=2)
    lines = _clean_lines(head)
    wanted = [f for f in fields if f in SUPPORTED_FIELDS] or list(SUPPORTED_FIELDS)

    values: Dict[str, Any] = {}
    evidence: Dict[str, str] = {}

    title = ""
    if "title" in wanted or "authors" in wanted:
        title, title_evidence = _extract_title(lines)
        if "title" in wanted:
            values["title"] = title
            if title_evidence:
                evidence["title"] = title_evidence

    if "authors" in wanted:
        authors, author_evidence = _extract_authors(lines, title)
        values["authors"] = authors
        if author_evidence:
            evidence["authors"] = author_evidence

    if "year" in wanted:
        year, year_evidence = _extract_year(head)
        values["year"] = year
        if year_evidence:
            evidence["year"] = year_evidence

    if "doi" in wanted:
        doi, doi_evidence = _extract_doi(head)
        values["doi"] = doi
        if doi_evidence:
            evidence["doi"] = doi_evidence

    if "abstract" in wanted:
        abstract, abstract_evidence = _extract_labeled_block(
            head, _ABSTRACT_LABEL_RE, _ABSTRACT_STOP_RE, max_chars=800, min_chars=15
        )
        values["abstract"] = abstract
        if abstract_evidence:
            evidence["abstract"] = abstract_evidence

    if "keywords" in wanted:
        keywords_text, keyword_evidence = _extract_labeled_block(
            head, _KEYWORDS_LABEL_RE,
            re.compile(r"\n\s*\n|(?:1\s*[\.、]?\s*(?:引言|绪论|Introduction))|(?:中图分类号|文献标识码|文章编号|收稿日期|基金项目)"),
            max_chars=200, min_chars=4,
        )
        values["keywords"] = keywords_text
        if keyword_evidence:
            evidence["keywords"] = keyword_evidence

    if "venue" in wanted:
        match = _VENUE_RE.search(head)
        values["venue"] = match.group(1).strip() if match else ""
        if match:
            evidence["venue"] = f"命中期刊/会议关键词：{match.group(1).strip()[:60]}"

    if "pages" in wanted:
        values["pages"] = {"page_count": paper.page_count, "pages": paper.pages[:20]}

    missing = [
        key for key, value in values.items()
        if not value or (isinstance(value, str) and not value.strip())
    ]
    return {
        "paper": paper.to_dict(),
        "fields": values,
        "evidence": evidence,
        "missing": missing,
        "extracted_by": "heuristic（PDF 首页规则抽取，未使用模型）",
        "caveat": "元信息为规则抽取结果，抽不到即留空；如需更强抽取能力可接入 LLM。",
    }


def _mentioned(paper: PaperRef, text_value: str) -> bool:
    """判断文本里是否提到了这篇论文（兼顾全名、简称与实体名）。

    真实提问很少写出完整文件名，常见三种写法：
    1. 完整主干：``基于深度学习的水果多目标跟踪算法综述_涂淑琴``
    2. 主干前缀（≥10 字）：``基于深度学习的水果多目标跟踪…``
    3. 实体名 + 泛化后缀：``Pipe-YOLO 这篇论文``、``EFFNet 模型``

    因此这里除了子串匹配，还会从主干里提取"不是套话的长片段"
    （切掉 基于/的/研究/方法 等词）作为实体名候选。
    """
    stem = Path(paper.name).stem
    if len(stem) < 4:
        return False
    if stem in text_value:
        return True
    if len(stem) >= 10 and stem[:10] in text_value:
        return True
    # 反向：hint 是文件名的一段（≥6 字），例如「chap1-绪论」「attention」
    probe = text_value.strip()
    if 6 <= len(probe) <= len(stem) and probe in stem:
        return True
    # 实体名候选：去掉常见套话后的长片段
    cleaned = stem
    for word in ("基于", "的", "研究", "方法", "算法", "技术", "分析", "试验", "设计"):
        cleaned = cleaned.replace(word, " ")
    for piece in cleaned.split():
        if len(piece) >= 6 and piece in text_value:
            return True
    return False


def referenced_papers(papers: Sequence[PaperRef], hint: str) -> List[PaperRef]:
    """hint 里明确提到了哪几篇语料论文（`paper_meta` 的对象唯一性护栏用）。"""
    text_value = (hint or "").strip()
    if not text_value:
        return []
    return [paper for paper in papers if _mentioned(paper, text_value)]


def _render(paper: PaperRef, payload: Dict[str, Any]) -> str:
    fields = payload["fields"]
    lines = [f"论文：{paper.name}（{paper.page_count} 页，{paper.char_count} 字符）"]
    mapping = [
        ("title", "标题"), ("authors", "作者"), ("year", "年份"),
        ("venue", "期刊/会议"), ("doi", "DOI"), ("keywords", "关键词"),
    ]
    for key, label in mapping:
        if key not in fields:
            continue
        value = fields.get(key) or "未提取到"
        lines.append(f"{label}：{value}")
    if "abstract" in fields:
        abstract = fields.get("abstract") or "未提取到"
        lines.append(f"摘要：{abstract}")
    if "pages" in fields and fields["pages"]:
        lines.append(f"页数：{fields['pages'].get('page_count', 0)}（页码样本 {fields['pages'].get('pages', [])[:8]}）")
    if payload.get("missing"):
        lines.append(f"未能提取的字段：{payload['missing']}（原文首页可能缺少对应的显式标注）")
    return "\n".join(lines)


def _default_retriever_factory() -> Any:
    from src.config import settings
    from src.retrieval import build_retriever

    retriever = build_retriever(
        preset=settings.retrieval.preset,
        embedder_model=settings.model.embedding_model,
        store_directory=str(settings.vector_store_dir),
    )
    try:
        retriever.load(settings.vector_store_dir)
    except FileNotFoundError:
        pass
    return retriever


class PaperMetadataTool(BaseTool):
    """提取论文元信息（标题/作者/年份/DOI/摘要/关键词）。"""

    name = "paper_meta"
    description = (
        "提取已入库论文的元信息：标题、作者、年份、DOI、摘要、关键词、页数。"
        "paper 参数给论文文件名或其中片段；不给则列出知识库中的全部论文。"
        "注意：只能处理『问某篇论文本身』的首页标注信息；"
        "若要问作者是谁、正文结论是什么这类事实，请用 kb_search。"
    )
    #: 由 Agent 执行器在运行时注入（react_loop 会把当前问题放进 context）。
    #: 用途：模型误用本工具（漏传 paper）时，用它把请求转交 kb_search，避免空回答。
    context_parameters = ("question",)
    parameters = {
        "type": "object",
        "properties": {
            "paper": {"type": "string", "description": "论文文件名或其片段，例如 attention 或 chap1-绪论.pdf。"},
            "fields": {
                "type": "array",
                "items": {"type": "string", "enum": list(SUPPORTED_FIELDS)},
                "description": f"需要提取的字段，可选：{list(SUPPORTED_FIELDS)}；默认全部。",
            },
        },
        "required": [],
    }
    aliases = {"name": "paper", "file": "paper", "document": "paper", "doc": "paper", "filename": "paper"}
    primary_parameter = "paper"

    def __init__(
        self,
        retriever: Optional[Any] = None,
        *,
        retriever_factory: Optional[Callable[[], Any]] = None,
        search_tool: Optional[Any] = None,
    ) -> None:
        self._retriever = retriever
        self._factory = retriever_factory or _default_retriever_factory
        self._build_error = ""
        #: 误用时委托检索所用的 kb_search 实例（由构建器注入；None 时退化为自建）
        self.search_tool = search_tool

    # ------------------------------------------------------------------ #
    @property
    def retriever(self) -> Any:
        if self._retriever is None and not self._build_error:
            try:
                self._retriever = self._factory()
            except Exception as exc:                 # noqa: BLE001
                self._build_error = f"{type(exc).__name__}: {exc}"
        return self._retriever

    def attach_retriever(self, retriever: Any) -> "PaperMetadataTool":
        self._retriever = retriever
        self._build_error = ""
        return self

    def is_available(self) -> bool:
        return not self._build_error

    def unavailable_reason(self) -> str:
        return self._build_error

    def papers(self) -> List[PaperRef]:
        return list_papers(self.retriever)

    # ------------------------------------------------------------------ #
    def _delegate_to_search(self, question: str, why: str) -> Optional[ToolResult]:
        """对象不明确时**委托 kb_search**，保证用户仍拿到基于正文的答案。

        设计理由（实测踩坑）：模型会把"某篇论文的作者是谁"这类问题交给本工具，
        且经常**连 paper 参数都不传**。此时若只回一句"请指定一篇"（ok=True），
        模型会把它当成功并反复重调，最终触发 loop_detected、答案为空 ——
        一个"误用"就这样变成"硬失败"。因此这里主动降级到检索：
        行为上等价于"用对了工具"，同时把原因写进 metadata 便于追溯。
        """
        if not question:
            return None
        try:
            search = self.search_tool
            if search is None:
                # 兜底：没有注入 kb_search 时自建一个（kb_search 的首参数是数据源）
                from src.tools.kb_search import KnowledgeBaseSearchTool

                search = KnowledgeBaseSearchTool(self.retriever)
            result = search.run(query=question)
        except Exception:                                # noqa: BLE001
            return None
        if not result or not getattr(result, "ok", False):
            return None
        metadata = dict(getattr(result, "metadata", {}) or {})
        metadata["delegated_from"] = "paper_meta"
        metadata["delegation_reason"] = why
        content = (
            "（元信息工具的对象不明确，已自动改用知识库检索回答，答案依据论文正文）\n"
            + (result.content or "")
        )
        return ToolResult(ok=True, content=content, metadata=metadata)

    def run(self, paper: str = "", fields: Optional[Any] = None, **kwargs: Any) -> ToolResult:
        papers = self.papers()
        if not papers:
            raise ToolError(
                "知识库中没有论文，无法提取元信息",
                suggestion="请先把语料放入 data/raw/ 并建立索引（python scripts/build_index.py --rebuild）。",
            )

        hint = (paper or "").strip()
        if not hint:
            # 未给 paper 参数时列出论文清单（本身是有效信息，保持 ok=True 的旧语义）。
            # 注意：这是"工具用错了"的信号 —— 若调用方带了原始问题，说明模型在拿它
            # 回答内容类问题，此时交由下面的委托逻辑处理会更稳。
            question = str(kwargs.get("question") or kwargs.get("query") or "").strip()
            if len(question) >= 12:
                delegated = self._delegate_to_search(question, "调用 paper_meta 时未提供 paper 参数")
                if delegated is not None:
                    return delegated
            lines = [f"知识库中共有 {len(papers)} 篇论文："]
            for index, item in enumerate(papers, start=1):
                lines.append(f"{index}. {item.name}（{item.page_count} 页，{item.char_count} 字符）")
            lines.append("")
            lines.append("请用 paper 参数指定其中一篇，例如：paper_meta(paper=\"chap1-绪论\")")
            lines.append("若要问『某篇论文的作者 / 结论』这类正文事实，请改用 kb_search。")
            return ToolResult(
                ok=False,
                content="\n".join(lines),
                error="缺少 paper 参数（本工具需明确指定一篇论文）；内容类问题请改用 kb_search",
                metadata={"papers": [p.to_dict() for p in papers], "count": len(papers)},
            )

        # ---- 对象唯一性护栏（确定性，不依赖模型是否遵守提示）----
        #
        # 背景：7B 模型会把**整句问题**当 paper 参数传进来（"某篇论文的作者与期刊是什么"），
        # 原实现只做模糊匹配，命中一篇就返回元信息 —— 既答非所问，又掩盖了"该走检索"。
        # 因此这里先做一次确定性的对象判定：
        #   · 恰好指向一篇 → 正常抽取元信息
        #   · 指向多篇     → 要求指定一篇（并列出候选）
        #   · 没指向论文   → 若 hint 是长句（像在提问），引导改用 kb_search；
        #                    若只是短片段，则交给下面的 match_papers 逻辑（保留旧行为）
        referenced = referenced_papers(papers, hint)
        if len(referenced) > 1:
            lines = [f"「{hint[:40]}」同时提到了 {len(referenced)} 篇论文，元信息工具一次只能处理一篇："]
            for item in referenced[:5]:
                lines.append(f"- {item.name}")
            lines.append("请指定其中一篇，或改用 paper_compare 做对比、kb_search 查正文。")
            return ToolResult(
                ok=False,
                content="\n".join(lines),
                error=f"论文指称不唯一：同时提到 {len(referenced)} 篇，需指定一篇",
                metadata={"papers": [p.to_dict() for p in referenced[:5]]},
            )
        if not referenced and len(hint) >= 12:
            available = "、".join(p.name for p in papers[:6])
            delegated = self._delegate_to_search(hint, f"paper 参数「{hint[:30]}」未指向任何语料论文")
            if delegated is not None:
                return delegated
            raise ToolError(
                f"paper 参数「{hint[:40]}」没有匹配到知识库里的论文",
                suggestion=(
                    "本工具只用于『问某篇论文本身』的首页标注信息（标题 / DOI / 期刊名 / 年份），"
                    "且必须先明确是哪一篇。若要回答『某篇论文的作者是谁』『正文里的结论是什么』"
                    f"这类正文事实，请改用 kb_search。可用论文：{available}"
                ),
            )

        matches = match_papers(papers, hint, limit=3)
        if not matches:
            raise ToolError(
                f"没有匹配「{hint}」的论文",
                suggestion="可用论文：" + "、".join(p.name for p in papers[:10]),
            )
        if len(matches) > 1 and matches[0].score < 0.9:
            lines = [f"「{hint}」匹配到 {len(matches)} 篇论文，无法确定是哪一篇："]
            for item in matches:
                lines.append(f"- {item.name}（匹配度 {item.score:.2f}）")
            lines.append("请给出更完整的文件名。")
            return ToolResult(
                ok=False,
                content="\n".join(lines),
                error=f"论文指称不唯一（匹配到 {len(matches)} 篇）",
                metadata={"candidates": [m.to_dict() for m in matches]},
            )

        wanted = fields if isinstance(fields, (list, tuple)) and fields else SUPPORTED_FIELDS
        payload = extract_metadata(matches[0], [str(f) for f in wanted])
        return ToolResult(
            ok=True,
            content=_render(matches[0], payload),
            metadata=payload,
        )
