"""中英文混排文本处理工具。

科研文献常为中英混排（中文叙述 + 英文术语/公式/文献名），因此检索前需要
统一的分词与归一化策略。本模块不依赖 jieba 等外部分词库，改用
「英文单词 + 中文单字与二元组」的混合切分，既保证中文学术用语
（如"正则化策略""扩散模型"）的匹配能力，也保证英文术语
（如 BatchNormalization）的精确匹配。
"""

from __future__ import annotations

import re
import sys
import threading
import unicodedata
from pathlib import Path
from typing import Callable, Iterable, List, Sequence

# --------------------------------------------------------------------------- #
# 尽力而为的文件写入
# --------------------------------------------------------------------------- #
_WRITE_WARNED: set = set()
_WRITE_LOCK = threading.Lock()


def best_effort_write(
    path: "str | Path",
    content: str,
    *,
    mode: str = "w",
    label: str = "",
) -> bool:
    """写文件，**失败只警告一次、绝不上抛**。

    为什么需要（实测踩坑）：容器/生产环境常把数据目录挂成**只读**
    （`-v data:/app/data:ro`），或磁盘满、权限不足。此时日志、轨迹、语义缓存
    这些**非核心**落盘动作会抛 ``OSError: [Errno 30] Read-only file system``，
    并一路冒泡把整个 `kb_search` 检索链路打挂 —— 而"写不进日志"显然不该让问答失败。

    语义：能写就写，写不了就退化为**只保留内存中的记录**（调用方各自的环形缓冲/
    内存字典仍然有效），并在 stderr 提示一次，避免每次请求刷屏。

    Returns:
        True 表示已写入；False 表示不可写（已降级，调用方无需处理）。
    """
    try:
        target = Path(path)
        if mode in {"w", "a"}:
            target.parent.mkdir(parents=True, exist_ok=True)
        with target.open(mode, encoding="utf-8") as handle:
            handle.write(content)
        return True
    except OSError as exc:
        key = str(path)
        with _WRITE_LOCK:
            first_time = key not in _WRITE_WARNED
            _WRITE_WARNED.add(key)
        if first_time:
            what = label or "记录"
            print(
                f"[best_effort_write] {what}无法写入 {path}（{exc.strerror or exc}），"
                "已降级为仅保留内存记录；检索与问答功能不受影响。",
                file=sys.stderr,
            )
        return False


def best_effort_call(func: Callable[[], None], *, label: str = "") -> bool:
    """:func:`best_effort_write` 的函数版：执行一个可能失败的落盘动作。"""
    try:
        func()
        return True
    except OSError as exc:
        key = label or "call"
        with _WRITE_LOCK:
            first_time = key not in _WRITE_WARNED
            _WRITE_WARNED.add(key)
        if first_time:
            print(
                f"[best_effort_call] {label or '落盘动作'}失败（{exc.strerror or exc}），"
                "已降级为仅保留内存状态。",
                file=sys.stderr,
            )
        return False


def reset_write_warnings() -> None:
    """清空"已警告过"的路径集合（测试用）。"""
    with _WRITE_LOCK:
        _WRITE_WARNED.clear()

# 英文/数字/术语：允许词内出现 - _ . 用于 attention-based、ResNet-50、PyTorch 2.0
_LATIN_RE = re.compile(r"[A-Za-z][A-Za-z0-9]*(?:[._\-][A-Za-z0-9]+)*")
_CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]+")
_NUM_RE = re.compile(r"\d+(?:\.\d+)?")

# 归一化时需剔除的引用与排版噪声
_REFERENCE_PATTERNS = [
    re.compile(r"\[\d+(?:[,\-–]\s*\d+)*\]"),   # [1] [1,2] [1-3]
    re.compile(r"\(\s*[A-Z][a-zA-Z]+(?:\s+et\s+al\.?)?,?\s*\d{4}\s*\)"),  # (Lewis et al., 2020)
    re.compile(r"\bdoi:\s*\S+", re.IGNORECASE),
    re.compile(r"https?://\S+"),
    re.compile(r"\barXiv:\s*\d+\.\d+", re.IGNORECASE),
]

# 常见连字符与全角符号归一
_TRANSLATE = str.maketrans({
    "\u2010": "-", "\u2011": "-", "\u2012": "-", "\u2013": "-", "\u2014": "-",
    "\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"',
    "\uff01": "!", "\uff0c": ",", "\uff1a": ":", "\uff1b": ";",
    "\uff08": "(", "\uff09": ")", "\u3002": ".", "\u3001": ",",
})


def normalize_text(text: str) -> str:
    """归一化：统一 Unicode、连字符、全角标点，并压缩空白。"""
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", text)
    text = text.translate(_TRANSLATE)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # 断行连字符（PDF 常见）：word-\nbreak → wordbreak
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    # 中文之间的换行去掉（PDF 硬换行）
    text = re.sub(r"(?<=[\u4e00-\u9fff])\n(?=[\u4e00-\u9fff])", "", text)
    text = re.sub(r"[ \t\u00a0]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def strip_citation_noise(text: str) -> str:
    """剔除参考文献编号、DOI、URL 等噪声，仅用于检索匹配（不用于展示）。"""
    for pattern in _REFERENCE_PATTERNS:
        text = pattern.sub(" ", text)
    return text


def tokenize(text: str, *, keep_stopwords: bool = True) -> List[str]:
    """混合分词，返回小写 token 列表。

    - 英文术语整体成词，并额外产出小写形式
    - 中文按「单字 + 相邻二元组」切分，兼顾单字与词组匹配
    """
    if not text:
        return []
    text = normalize_text(text)
    tokens: List[str] = []

    lowered = text.lower()
    for match in _LATIN_RE.finditer(lowered):
        tokens.append(match.group(0))
    for match in _NUM_RE.finditer(lowered):
        tokens.append(match.group(0))

    for match in _CJK_RE.finditer(text):
        chars = match.group(0)
        tokens.extend(chars)                                     # 单字
        tokens.extend(chars[i:i + 2] for i in range(len(chars) - 1))  # 二元组

    if not keep_stopwords:
        tokens = [t for t in tokens if t not in _STOPWORDS]
    return tokens


_STOPWORDS = {
    "的", "了", "和", "是", "在", "有", "与", "及", "或", "对", "为", "被", "把",
    "这", "那", "其", "也", "都", "而", "但", "并", "等", "中", "上", "下",
    "a", "an", "the", "of", "is", "are", "was", "were", "to", "in", "on", "for",
    "and", "or", "with", "by", "as", "at", "be", "this", "that", "it", "we",
}


def char_ngrams(text: str, n: int = 3) -> List[str]:
    """字符 n-gram，用于离线 Embedding 的哈希特征。"""
    compact = re.sub(r"\s+", " ", normalize_text(text).lower())
    if len(compact) < n:
        return [compact] if compact else []
    return [compact[i:i + n] for i in range(len(compact) - n + 1)]


_HEADING_LINE_RE = re.compile(r"(?m)^[ \t]*#{1,6}[ \t]*.*$")


def split_sentences(text: str, *, min_length: int = 2) -> List[str]:
    """按中英文句末标点切句，用于语义分块与摘要。

    额外做三件事，保证句子干净可用：

    1. 在 Markdown 标题符（``##``）前补一个句末标点，避免标题与紧随其后的
       正文被拼成一句（PDF/Markdown 转换后常见）。
    2. 整行剔除 Markdown 标题 —— 标题（如 "## Results"）不是句子，混进
       分块或抽取结果里只会污染上下文。
    3. 句末标点后紧接 CJK 字符时也断开（中文常不加空格）。
    """
    if not text:
        return []
    normalized = normalize_text(text)
    # 标题符作为句子起点：在它前面补句末标点
    normalized = re.sub(r"(?<![。！？；.!?;])\s*\n(?=#{1,6}\s)", "。\n", normalized)
    # 列表项与引用块同样断开
    normalized = re.sub(r"(?<=[\u4e00-\u9fff])\s*\n(?=[|>\-*]\s)", "。\n", normalized)
    # 剔除标题行本身
    normalized = _HEADING_LINE_RE.sub("", normalized)
    # 句末标点：。！？；!?; 、后接空格的英文句点、以及后接 CJK 的英文句点
    parts = re.split(
        r"(?<=[。！？；!?;])\s*|(?<=\.)\s+(?=[A-Z\u4e00-\u9fff])|(?<=\.)(?=[\u4e00-\u9fff])",
        normalized,
    )
    cleaned = []
    for part in parts:
        # 去掉因剔除标题而残留的孤立句末标点
        piece = part.strip().strip("。.")
        if piece and len(piece) >= min_length:
            cleaned.append(piece)
    return cleaned


def split_paragraphs(text: str, *, min_length: int = 1) -> List[str]:
    """按空行/换行切段落。"""
    if not text:
        return []
    blocks = re.split(r"\n\s*\n|\n", normalize_text(text))
    return [b.strip() for b in blocks if b and len(b.strip()) >= min_length]


def estimate_tokens(text: str) -> int:
    """粗略估算 Token 数（用于离线环境下的成本统计）。

    经验规则：英文约 4 字符 / Token，中文约 1.5 字符 / Token。
    真实用量应优先使用模型返回的 usage 字段。
    """
    if not text:
        return 0
    cjk = sum(1 for ch in text if "\u3400" <= ch <= "\u4dbf" or "\u4e00" <= ch <= "\u9fff")
    other = max(len(text) - cjk, 0)
    return int(cjk / 1.5 + other / 4) + 1


def truncate_by_tokens(text: str, max_tokens: int) -> str:
    """按估算 Token 数截断文本，尽量落在句边界。"""
    if max_tokens <= 0 or not text:
        return ""
    if estimate_tokens(text) <= max_tokens:
        return text
    ratio = max_tokens / max(estimate_tokens(text), 1)
    cut = max(int(len(text) * ratio), 1)
    head = text[:cut]
    for sep in ("\n\n", "\n", "。", ". ", " "):
        pos = head.rfind(sep)
        if pos > cut * 0.6:
            return head[:pos + len(sep)].strip()
    return head.strip()


def jaccard(a: Iterable[str], b: Iterable[str]) -> float:
    """集合相似度，用于缓存与去重判定。

    内部先转成 set 再求交并，所以入参可以是 list / set / 生成器。签名写 Iterable
    是为了如实反映这一点；原先写 Sequence，调用方传 set 时类型检查会报错，
    但运行时一直是对的。
    """
    set_a, set_b = set(a), set(b)
    if not set_a or not set_b:
        return 0.0
    return len(set_a & set_b) / len(set_a | set_b)


def dedupe_preserve_order(items: Sequence[str]) -> List[str]:
    seen: set = set()
    result: List[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            result.append(item)
    return result
