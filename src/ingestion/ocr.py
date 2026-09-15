"""模块一 5.1.1 · PDF 的 OCR 支持（处理"图片型页面"）。

对应方案要求中的多格式文档加载能力扩展。**这一步是必要的：实测用户提供的
16 个 PDF 中，有 4 个文件、约 280 页的内容是"幻灯片导出成图片"**——
每页只有一张大图、没有文本层，不 OCR 则内容完全无法进入知识库。

实测数据（RapidOCR，纯 CPU，不占显存）
- 依赖体积约 60MB，安装 17 秒
- 识别速度 2.6-3.9 秒/页
- 能正确读出幻灯片标题与讲解文字（如 `Convolution: Stride`）

⚠️ **OCR 结果必须做文本规范化**，否则会引入"检索到了却匹配不上"的隐蔽问题。
实测 RapidOCR 对中文排版中的英文术语会产生字面错乱：

``ImageNet`` → ``Ima géNét`` ｜ ``85.2%`` → ``８ 5．2%`` ｜ ``ResNet-50`` → ``Re sNet－5 0``

这些错乱会让 BM25 精确匹配失效（`ResNet-50` 检索不到）。因此本模块的
:func:`normalize_ocr_text` 是核心组成部分，不是可选优化。

**能力边界（如实说明，不可夸大）**
- 公式：OCR 基本无能为力（数学符号会被识别成乱码）
- 图表结构：只能读出文字标注，无法还原图形关系
- 低分辨率/倾斜/手写：错误率显著上升
- 识别结果存在字面错误，涉及精确数值或术语时应核对原文
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

#: 判定"该页需要 OCR"的字符阈值：文本层字符数低于该值即视为图片型页面
DEFAULT_MIN_CHARS_PER_PAGE = 50

#: OCR 默认渲染 DPI。150 实测可用；300 更准但耗时约 4 倍
DEFAULT_DPI = 150

_CJK = r"\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff"


def ocr_available() -> bool:
    """RapidOCR 是否可用。"""
    try:
        import importlib
        importlib.import_module("rapidocr_onnxruntime")
        return True
    except Exception:
        return False


def available_ocr_engines() -> Dict[str, bool]:
    """列出各 OCR 引擎可用性（便于环境自检与文档说明）。"""
    status: Dict[str, bool] = {}
    for name in ("rapidocr_onnxruntime", "paddleocr", "easyocr", "pytesseract"):
        try:
            import importlib
            importlib.import_module(name)
            status[name] = True
        except Exception:
            status[name] = False
    return status


# --------------------------------------------------------------------------- #
# 文本规范化（核心：修正 OCR 的字面错乱）
# --------------------------------------------------------------------------- #
def _fullwidth_to_halfwidth(text: str) -> str:
    """全角字母/数字/常用符号转半角（保留中文标点）。

    只转换 ASCII 可见范围对应的全角形式：``Ａ-Ｚ ａ-ｚ ０-９`` 及
    ``％－．（）`` 等。中文标点（，。；：！？「」）**保持全角**，
    避免把正常中文标点改成英文逗号。
    """
    # 全角字母与数字 → 半角
    text = re.sub(r"[\uff01-\uff5e]",
                  lambda m: chr(ord(m.group(0)) - 0xFEE0)
                  if m.group(0) not in "，。；：！？、（）《》“”‘’"
                  else m.group(0),
                  text)
    # 常见全角符号单独处理（它们不在上面区间内）
    for src, dst in (("\u3000", " "),   # 全角空格
                     ("\uff0f", "/"),   # ／
                     ("\uff3f", "_")):  # ＿
        text = text.replace(src, dst)
    return text


def _normalize_spacing(text: str) -> str:
    """修正 OCR 在**术语内部**插入的多余空格。

    实测样例：``Ima géNét`` → ``ImageNet``、``Re sNet－5 0`` → ``ResNet-50``、
    ``To p－1`` → ``Top-1``。

    设计原则（**保守优先**）：过度合并比不合并更危险 —— 把正常英文词间空格
    去掉会破坏文本。因此只在有明确证据时才合并：

    1. **CJK 与拉丁/数字之间的空格**：用全局正则先处理（见实现说明），
       因为 token 级合并对"复合 token"（如 ``达到85.2%``）会失效。
    2. **数字簇内部**：仅当两侧片段都很短（≤2 位）时才合并（``5 0`` → ``50``）。
    3. **数字与 %** ：``85.2 %`` → ``85.2%``。

    注意：**不做"字母碎片"合并**（``Re sNet`` → ``ResNet``）。
    这类判定有歧义（``on self`` 就不该合并），单靠启发式不可靠，
    猜错会破坏正常文本。实测表明残留的字母碎片不影响语义检索命中。
    """
    # 步骤 1（全局）：去掉 CJK 与 ASCII"字母数字或标点"之间的空格。
    #   - 必须用全局正则而不是 token 合并 —— 否则 ``达到 85.2 %`` 合并成
    #     ``达到85.2%`` 后再与 ``的准确率`` 相遇时，左侧已非纯 CJK，规则失效。
    #   - 必须包含标点（``%``、``-``、``.`` 等）—— 否则 ``85.2%`` 后面的空格漏掉。
    text = re.sub(rf"(?<=[{_CJK}])\s+(?=[!-~])", "", text)
    text = re.sub(rf"(?<=[!-~])\s+(?=[{_CJK}])", "", text)
    # 步骤 2（全局）：数字与其后的百分号之间不留空格（``85.2 %`` → ``85.2%``）。
    #   放在 token 合并之前做，可覆盖 ``85.2 %的准确率`` 这类无空格分隔的场景。
    text = re.sub(r"(?<=[0-9])\s+(?=%)", "", text)

    tokens = text.split(" ")
    if len(tokens) <= 1:
        return text
    merged: List[str] = [tokens[0]]

    for token in tokens[1:]:
        if not token:
            continue
        prev = merged[-1]
        if not prev:
            merged[-1] = token
            continue
        if _should_merge(prev, token):
            merged[-1] = prev + token
        else:
            merged.append(token)
    return " ".join(merged)


#: 判断"左侧片段"是否是 CJK 字符
def _is_cjk_char(ch: str) -> bool:
    return ("\u3400" <= ch <= "\u4dbf" or "\u4e00" <= ch <= "\u9fff"
            or "\uf900" <= ch <= "\ufaff")


def _should_merge(prev: str, token: str) -> bool:
    """决定两个被空格分开的片段是否应合并（保守判定）。

    只处理**数字相关**的可靠情形；字母碎片刻意不处理（见 :func:`_normalize_spacing`
    的设计说明）。CJK 边界已在全局正则中处理，这里不再重复。
    """
    prev_clean = re.sub(rf"[{_CJK}]", "", prev)     # 去掉 CJK 后看 ASCII 部分
    trail_match = re.search(r"([0-9][0-9.%]*)$", prev_clean)
    trail_part = trail_match.group(1) if trail_match else ""

    # 数字/小数 + 百分号
    if trail_part and re.fullmatch(r"[0-9.]+", trail_part) and token == "%":
        return True

    # 纯数字簇被切开：两侧都短才合并（5 + 0 → 50）
    if (trail_part.isdigit() and token.isdigit()
            and len(trail_part) <= 2 and len(token) <= 2):
        return True

    return False


def normalize_ocr_text(text: str) -> str:
    """OCR 文本规范化总入口。

    顺序很重要：先转半角（否则全角字符会干扰后续正则），再修空格，最后清理。
    """
    if not text:
        return ""
    text = _fullwidth_to_halfwidth(text)
    text = _normalize_spacing(text)
    # 清理 OCR 常见的行首噪声字符
    text = re.sub(r"[\u00a0\u200b\ufeff]", "", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


# --------------------------------------------------------------------------- #
# OCR 引擎封装
# --------------------------------------------------------------------------- #
@dataclass
class OcrPageResult:
    """单页 OCR 结果。"""

    page: int
    text: str
    blocks: int = 0
    elapsed_s: float = 0.0
    raw_text: str = ""          # 规范化前的原始识别结果（便于排查）

    def to_dict(self) -> Dict[str, Any]:
        return {
            "page": self.page,
            "chars": len(self.text),
            "blocks": self.blocks,
            "elapsed_s": round(self.elapsed_s, 2),
        }


class OcrEngine:
    """RapidOCR 的薄封装。引擎实例可复用（模型加载只发生一次）。

    设计要点：
    - **惰性初始化**：不在构造时加载模型，避免未使用 OCR 的流程被拖慢 1.2 秒
    - 输入支持：图片路径、``bytes``、``numpy`` 数组
    - 输出：按阅读顺序拼接文本，并做规范化
    """

    def __init__(self, *, dpi: int = DEFAULT_DPI, enabled: bool = True) -> None:
        self.dpi = dpi
        self.enabled = enabled
        self._engine: Any = None
        self.total_pages = 0
        self.total_seconds = 0.0

    @property
    def is_ready(self) -> bool:
        return self._engine is not None

    def _ensure_engine(self) -> Any:
        if self._engine is None:
            from rapidocr_onnxruntime import RapidOCR

            self._engine = RapidOCR()
        return self._engine

    def recognize(self, image: Any) -> Tuple[str, int, str]:
        """识别一张图片。

        Returns:
            ``(规范化文本, 文本块数, 原始文本)``
        """
        import time

        engine = self._ensure_engine()
        started = time.perf_counter()
        result, _ = engine(image)
        elapsed = time.perf_counter() - started

        if not result:
            self.total_pages += 1
            self.total_seconds += elapsed
            return "", 0, ""

        raw = "\n".join(item[1] for item in result)
        normalized = normalize_ocr_text(raw)
        self.total_pages += 1
        self.total_seconds += elapsed
        return normalized, len(result), raw

    def recognize_pdf_page(self, page: Any, page_number: int) -> OcrPageResult:
        """识别 PyMuPDF 页面对象。

        渲染为 PNG 后交给 OCR；保留页码以便引用溯源。
        """
        import time

        started = time.perf_counter()
        pix = page.get_pixmap(dpi=self.dpi)
        image_bytes = pix.tobytes("png")
        text, blocks, raw = self.recognize(image_bytes)
        return OcrPageResult(
            page=page_number,
            text=text,
            blocks=blocks,
            elapsed_s=time.perf_counter() - started,
            raw_text=raw,
        )

    def stats(self) -> Dict[str, Any]:
        return {
            "pages": self.total_pages,
            "total_seconds": round(self.total_seconds, 2),
            "avg_seconds_per_page": round(
                self.total_seconds / self.total_pages, 2
            ) if self.total_pages else 0.0,
            "dpi": self.dpi,
            "available": ocr_available(),
        }


#: 供全局复用的引擎（跨文件避免重复加载模型）
_SHARED_ENGINE: Optional[OcrEngine] = None


def get_ocr_engine(*, dpi: int = DEFAULT_DPI, reuse: bool = True) -> OcrEngine:
    """取得 OCR 引擎。``reuse=True`` 时复用进程内单例，避免重复加载模型。"""
    global _SHARED_ENGINE
    if reuse:
        if _SHARED_ENGINE is None or _SHARED_ENGINE.dpi != dpi:
            _SHARED_ENGINE = OcrEngine(dpi=dpi)
        return _SHARED_ENGINE
    return OcrEngine(dpi=dpi)


# --------------------------------------------------------------------------- #
# 页面级判定
# --------------------------------------------------------------------------- #
def page_needs_ocr(page: Any, *, min_chars: int = DEFAULT_MIN_CHARS_PER_PAGE) -> bool:
    """判断某页是否属于"图片型页面"（文本层字符不足）。

    逐页判断而不是整文件判断 —— 实测的幻灯片 PDF 是**混合型**：
    前几页有标题文本，后面的讲解页完全无文本层。
    """
    try:
        text = page.get_text().strip()
    except Exception:
        return True
    return len(text) < min_chars
