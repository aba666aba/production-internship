"""把交付文档从 Markdown 转成 Word（.docx），图片**内嵌**进文档。

为什么用 docx 而不是 PDF：docx 把图片以二进制嵌进包内（zip 里的 word/media/），
一张图都不依赖外部文件，拷到哪都不会断链，同时保留 Word 的批注/修订能力。

排版基线（中文技术文档常见口径）：
- A4，页边距 2.5cm；正文宋体小四（12pt），行距 1.5
- 一~三级标题黑体，字号递减；标题样式用 Word 内置 Heading N（便于生成目录）
- 代码块：等宽字体 9pt + 浅灰底纹 + 方框，保留原样不折行
- 表格：Table Grid 边框 + 表头灰底 + 首行重复
- 图片：按页面可用宽度等比缩放（架构图铺满，截图略小），居中 + 图注
- 文首插入 TOC 域：Word 打开后 Ctrl+A → F9 即可生成/更新目录

用法：
    python scripts/md_to_docx.py <input.md> [-o output.docx]
    python scripts/md_to_docx.py --all      # 批量转换交付单元里的 4 份文档
"""

from __future__ import annotations

import argparse
import base64
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

# ---------------------------------------------------------------- 常量

BODY_FONT = "宋体"
HEAD_FONT = "黑体"
CODE_FONT = "Consolas"

#: 图片最大显示宽度（cm）。A4 宽 21cm - 左右各 2.5cm 边距 = 16cm
MAX_IMAGE_WIDTH_CM = 15.5
#: 截图类图片另设上限，避免小截图被放大到失真
SCREENSHOT_MAX_WIDTH_CM = 13.0

#: 正文默认字号 / 行距
BODY_SIZE = Pt(12)
LINE_SPACING = 1.5

HEADING_SIZES = {1: Pt(18), 2: Pt(15), 3: Pt(13.5), 4: Pt(12), 5: Pt(12), 6: Pt(12)}


# ---------------------------------------------------------------- 工具


def set_cn_font(run: Any, font: str, *, size: Pt | None = None, bold: bool | None = None,
                color: str | None = None) -> None:
    """设置字体，并补上 `w:eastAsia` —— 否则 Word 里中文会退回默认字体。"""
    run.font.name = font
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    rfonts.set(qn("w:eastAsia"), font)
    rfonts.set(qn("w:ascii"), font)
    rfonts.set(qn("w:hAnsi"), font)
    if size is not None:
        run.font.size = size
    if bold is not None:
        run.font.bold = bold
    if color is not None:
        run.font.color.rgb = RGBColor.from_string(color)


def shade(element: Any, fill: str) -> None:
    """给段落或单元格加底纹（`w:shd`）。"""
    pr = element.get_or_add_pPr() if hasattr(element, "get_or_add_pPr") else element
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    pr.append(shd)


def cell_shade(cell: Any, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    tc_pr.append(shd)


def para_border(paragraph: Any, color: str = "D0D0D0") -> None:
    """给段落加细边框（代码块用）。"""
    p_pr = paragraph._p.get_or_add_pPr()
    borders = OxmlElement("w:pBdr")
    for edge in ("top", "left", "bottom", "right"):
        el = OxmlElement(f"w:{edge}")
        el.set(qn("w:val"), "single")
        el.set(qn("w:sz"), "4")
        el.set(qn("w:space"), "4")
        el.set(qn("w:color"), color)
        borders.append(el)
    p_pr.append(borders)


def add_toc(document: Any, levels: str = "1-3") -> None:
    """插入 Word 目录域（打开后按 F9 或"更新域"即可生成页码）。"""
    paragraph = document.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT
    run = paragraph.add_run()
    begin = OxmlElement("w:fldChar")
    begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = f'TOC \\o "{levels}" \\h \\z \\u'
    separate = OxmlElement("w:fldChar")
    separate.set(qn("w:fldCharType"), "separate")
    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    for el in (begin, instr, separate, end):
        run._element.append(el)
    hint = document.add_paragraph()
    hint_run = hint.add_run("（目录：在 Word 中按 Ctrl+A 后按 F9 自动生成/更新页码）")
    set_cn_font(hint_run, BODY_FONT, size=Pt(9), color="808080")


def add_page_numbers(section: Any) -> None:
    """页脚居中页码。"""
    footer = section.footer
    paragraph = footer.paragraphs[0] if footer.paragraphs else footer.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = paragraph.add_run()
    for kind, text in (("begin", None), (None, "PAGE"), ("end", None)):
        if kind:
            el = OxmlElement("w:fldChar")
            el.set(qn("w:fldCharType"), kind)
        else:
            el = OxmlElement("w:instrText")
            el.set(qn("xml:space"), "preserve")
            el.text = text
        run._element.append(el)
    set_cn_font(run, BODY_FONT, size=Pt(9))


# ---------------------------------------------------------------- Markdown 解析


@dataclass
class Inline:
    kind: str          # text | code | link | image | strong | em
    text: str = ""
    target: str = ""
    children: list["Inline"] = field(default_factory=list)


INLINE_RE = re.compile(
    r"(?P<image>!\[(?P<alt>[^\]]*)\]\((?P<isrc>[^)\s]+)(?:\s+\"[^\"]*\")?\))"
    r"|(?P<link>\[(?P<ltext>[^\]]*)\]\((?P<lhref>[^)\s]+)\))"
    r"|(?P<code>`(?P<ctext>[^`]+)`)"
    r"|(?P<strong>\*\*(?P<stext>[^*]+)\*\*)"
    r"|(?P<em>\*(?P<etext>[^*]+)\*)"
)


def parse_inline(text: str) -> list[Inline]:
    """把一行文本拆成内联片段（加粗/斜体/行内代码/链接/图片）。"""
    result: list[Inline] = []
    pos = 0
    for match in INLINE_RE.finditer(text):
        if match.start() > pos:
            result.append(Inline("text", text[pos:match.start()]))
        if match.group("image"):
            result.append(Inline("image", match.group("alt") or "", match.group("isrc") or ""))
        elif match.group("link"):
            result.append(Inline("link", match.group("ltext") or "",
                                 match.group("lhref") or ""))
        elif match.group("code"):
            result.append(Inline("code", match.group("ctext") or ""))
        elif match.group("strong"):
            result.append(Inline("strong", match.group("stext") or ""))
        elif match.group("em"):
            result.append(Inline("em", match.group("etext") or ""))
        pos = match.end()
    if pos < len(text):
        result.append(Inline("text", text[pos:]))
    return result


TABLE_ROW_RE = re.compile(r"^\s*\|.*\|\s*$")
TABLE_SEP_RE = re.compile(r"^\s*\|(?:\s*:?-{2,}:?\s*\|)+\s*$")
#: 无首尾竖线的"网格表"（Pandoc 支持、Typora 等也认）。实测坑：技术设计文档的
#: 参数表就是这种写法（`参数  默认值  说明` + `---  ---  ---`），只认带首尾 `|` 的
#: 写法会导致整张表被当成普通段落 —— 转换后表格数变 0，参数说明全糊成一坨。
GRID_ROW_RE = re.compile(r"^\s*\S[^|]*?(?:\s{2,}|\s*\|\s*)\S.*$")
GRID_SEP_RE = re.compile(r"^\s*:?-{2,}:?(?:\s*(?:\||\s{2,})\s*:?-{2,}:?)+\s*$")
HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$")
FENCE_RE = re.compile(r"^(\s*)```(\w*)\s*$")
UL_RE = re.compile(r"^(\s*)[-*+]\s+(.*)$")
OL_RE = re.compile(r"^(\s*)(\d+)[.)]\s+(.*)$")
HR_RE = re.compile(r"^\s*(?:-{3,}|\*{3,}|_{3,})\s*$")
QUOTE_RE = re.compile(r"^>\s?(.*)$")


def split_table_row(line: str) -> list[str]:
    body = line.strip()
    if body.startswith("|"):
        body = body[1:]
    if body.endswith("|"):
        body = body[:-1]
    return [cell.strip() for cell in body.split("|")]


def split_grid_row(line: str, columns: int | None = None) -> list[str]:
    """拆"网格表"行。

    分隔行形如 `  ---   ---   ---   ---  `，**横线长度并不等于列宽**（实测：列标题
    是 4~8 个汉字，横线只有 3 个），所以不能用横线位置切列；要按"3 个以上空格"切
    —— 网格表正是靠对齐的空格划分列的。`columns` 给出期望列数时，再退回 2 个空格
    并校验列数，避免"内容里恰好有 2 个空格"被误切。
    """
    text = line.strip()
    if text.startswith("|") or text.endswith("|"):
        return split_table_row(text)
    if "|" in text:
        return [c.strip() for c in text.split("|")]

    cells = [c.strip() for c in re.split(r"\s{3,}", text)]
    if columns is not None and len(cells) != columns:
        alt = [c.strip() for c in re.split(r"\s{2,}", text)]
        if len(alt) == columns:
            return alt
    return [c for c in cells if c != ""] or [text]


def count_grid_columns(separator: str) -> int:
    """网格表分隔行的列数 = 其中连续横线的段数。"""
    return len(re.findall(r"-{2,}", separator))


def looks_like_table(lines: Sequence[str], index: int) -> bool:
    """判断 index 起的行是否构成表格：下一行必须是分隔行。"""
    if index + 1 >= len(lines):
        return False
    header, separator = lines[index], lines[index + 1]
    if not header.strip() or header.strip().startswith("#"):
        return False

    if TABLE_ROW_RE.match(header) and TABLE_SEP_RE.match(separator):
        return True
    if GRID_SEP_RE.match(separator):
        columns = count_grid_columns(separator)
        return columns >= 2 and len(split_grid_row(header, columns)) == columns
    return False


# ---------------------------------------------------------------- 转换器


class DocxWriter:
    def __init__(self, base_dir: Path, *, title: str = "",
                 image_base: Path | None = None) -> None:
        self.document = Document()
        self.base_dir = base_dir
        self.image_base = image_base
        self.missing_images: list[str] = []
        self.embedded_images = 0
        self._setup_page()
        self._setup_styles()
        if title:
            self._add_title(title)

    # ---- 页面与样式 ----
    def _setup_page(self) -> None:
        section = self.document.sections[0]
        section.page_width = Cm(21)
        section.page_height = Cm(29.7)
        section.left_margin = section.right_margin = Cm(2.5)
        section.top_margin = section.bottom_margin = Cm(2.5)
        add_page_numbers(section)

    def _setup_styles(self) -> None:
        styles = self.document.styles
        normal = styles["Normal"]
        normal.font.name = BODY_FONT
        normal.font.size = BODY_SIZE
        normal.element.rPr.rFonts.set(qn("w:eastAsia"), BODY_FONT)
        normal.paragraph_format.line_spacing = LINE_SPACING

        for level, size in HEADING_SIZES.items():
            style = styles[f"Heading {level}"]
            style.font.name = HEAD_FONT
            style.font.size = size
            style.font.bold = True
            style.font.color.rgb = RGBColor.from_string("1F3864" if level <= 2 else "2F5496")
            style.element.rPr.rFonts.set(qn("w:eastAsia"), HEAD_FONT)
            style.paragraph_format.space_before = Pt(12 if level <= 2 else 8)
            style.paragraph_format.space_after = Pt(6)

        for name, font, size in (("Quote", BODY_FONT, Pt(10.5)),):
            style = styles[name]
            style.font.name = font
            style.font.size = size
            style.font.color.rgb = RGBColor.from_string("595959")
            style.element.rPr.rFonts.set(qn("w:eastAsia"), font)

    def _add_title(self, title: str) -> None:
        paragraph = self.document.add_paragraph()
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = paragraph.add_run(title)
        set_cn_font(run, HEAD_FONT, size=Pt(22), bold=True, color="1F3864")
        paragraph.paragraph_format.space_after = Pt(4)

    # ---- 行内 ----
    def _write_inline(self, paragraph: Any, parts: Iterable[Inline], *,
                      base_font: str = BODY_FONT, base_size: Pt = BODY_SIZE) -> None:
        for part in parts:
            if part.kind == "image":
                self._add_image(paragraph, part.target, part.text)
            elif part.kind == "code":
                run = paragraph.add_run(part.text)
                set_cn_font(run, CODE_FONT, size=Pt(base_size.pt - 1))
                shade(run._element.get_or_add_rPr(), "F2F2F2")
            elif part.kind == "link":
                run = paragraph.add_run(part.text or part.target)
                set_cn_font(run, base_font, size=base_size)
                run.font.color.rgb = RGBColor.from_string("0563C1")
                run.font.underline = True
            elif part.kind == "strong":
                run = paragraph.add_run(part.text)
                set_cn_font(run, base_font, size=base_size, bold=True)
            elif part.kind == "em":
                run = paragraph.add_run(part.text)
                set_cn_font(run, base_font, size=base_size)
                run.font.italic = True
            else:
                run = paragraph.add_run(part.text)
                set_cn_font(run, base_font, size=base_size)

    # ---- 图片（内嵌） ----
    def _resolve_image(self, src: str) -> Path | None:
        """定位图片：md 同级 → `--image-base` 指定目录 → 向上各级。

        为什么要多级兜底：文档 md 与图片素材常被分开放（例如 md 归档到
        `other/交付文档源文件与素材/`，而图表在 `code/eval/results/`）。
        只认"md 同级"会让图全部丢失 —— 实测踩过：报告 Word 版从 261 KB
        掉到 73 KB，4 张图表变成"图片缺失"提示。
        """
        if src.startswith(("http://", "https://", "data:")):
            return None
        raw = Path(src)
        candidates: list[Path] = []
        for base in (self.base_dir, self.image_base):
            if base is not None:
                candidates.append((base / raw).resolve())
                # 去掉前缀里的 code/ 再试一次（"包根视角"与"仓库视角"混写的常见情况）
                if raw.parts and raw.parts[0] == "code":
                    candidates.append((base / Path(*raw.parts[1:])).resolve())
        for base in (self.base_dir, *self.base_dir.parents):
            candidates.append((base / raw).resolve())
            if raw.parts and raw.parts[0] == "code":
                candidates.append((base / Path(*raw.parts[1:])).resolve())
        for candidate in candidates:
            if candidate.is_file():
                return candidate
        return None

    def _add_image(self, paragraph: Any, src: str, alt: str) -> None:
        path = self._resolve_image(src)
        if path is None:
            self.missing_images.append(src)
            run = paragraph.add_run(f"［图片缺失：{src}］")
            set_cn_font(run, BODY_FONT, size=Pt(10), color="C00000")
            return

        try:
            from PIL import Image

            with Image.open(path) as img:
                px_w, px_h = img.size
        except Exception:
            px_w, px_h = 1600, 1200

        max_cm = SCREENSHOT_MAX_WIDTH_CM if "chart" not in path.name else MAX_IMAGE_WIDTH_CM
        width_cm = MAX_IMAGE_WIDTH_CM
        # 像素宽度小（截图类）就别放大
        if px_w < 1600:
            width_cm = min(max_cm, SCREENSHOT_MAX_WIDTH_CM)
        ratio = px_h / px_w if px_w else 0.75
        if width_cm * ratio > 20:            # 太高会顶掉整页，限高
            width_cm = 20 / ratio if ratio else width_cm

        run = paragraph.add_run()
        run.add_picture(str(path), width=Cm(width_cm))
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        self.embedded_images += 1
        if alt:
            caption = self.document.add_paragraph()
            caption.alignment = WD_ALIGN_PARAGRAPH.CENTER
            cap_run = caption.add_run(f"图：{alt}")
            set_cn_font(cap_run, BODY_FONT, size=Pt(9), color="595959")
            caption.paragraph_format.space_after = Pt(10)

    # ---- 块级 ----
    def add_heading(self, level: int, text: str) -> None:
        paragraph = self.document.add_heading(level=min(level, 4))
        self._write_inline(paragraph, parse_inline(text), base_font=HEAD_FONT,
                           base_size=HEADING_SIZES.get(level, Pt(12)))
        for run in paragraph.runs:
            run.font.bold = True
            set_cn_font(run, HEAD_FONT, size=HEADING_SIZES.get(level, Pt(12)), bold=True,
                        color="1F3864" if level <= 2 else "2F5496")

    def add_paragraph(self, text: str) -> None:
        paragraph = self.document.add_paragraph()
        paragraph.paragraph_format.first_line_indent = Cm(0)
        self._write_inline(paragraph, parse_inline(text))

    def add_list_item(self, text: str, ordered: bool, indent: int) -> None:
        style = "List Number" if ordered else "List Bullet"
        try:
            paragraph = self.document.add_paragraph(style=style)
        except KeyError:
            paragraph = self.document.add_paragraph(style="List Paragraph")
            text = ("• " if not ordered else "") + text
        paragraph.paragraph_format.left_indent = Cm(0.75 + 0.6 * indent)
        self._write_inline(paragraph, parse_inline(text))

    def add_quote(self, text: str) -> None:
        paragraph = self.document.add_paragraph(style="Quote")
        self._write_inline(paragraph, parse_inline(text), base_size=Pt(10.5))

    def add_code_block(self, lines: Sequence[str], language: str = "") -> None:
        if language:
            label = self.document.add_paragraph()
            label_run = label.add_run(f"〔{language}〕")
            set_cn_font(label_run, BODY_FONT, size=Pt(8.5), color="808080")
            label.paragraph_format.space_after = Pt(0)
        for line in lines:
            paragraph = self.document.add_paragraph()
            paragraph.paragraph_format.space_before = Pt(0)
            paragraph.paragraph_format.space_after = Pt(0)
            paragraph.paragraph_format.line_spacing = 1.05
            paragraph.paragraph_format.left_indent = Cm(0.4)
            run = paragraph.add_run(line if line.strip() else " ")
            set_cn_font(run, CODE_FONT, size=Pt(9))
            shade(paragraph._p.get_or_add_pPr(), "F7F7F7")
            para_border(paragraph)

    def add_table(self, rows: Sequence[Sequence[str]]) -> None:
        if not rows:
            return
        width = max(len(row) for row in rows)
        table = self.document.add_table(rows=0, cols=width)
        table.style = "Table Grid"
        table.alignment = WD_TABLE_ALIGNMENT.CENTER
        for index, row in enumerate(rows):
            cells = table.add_row().cells
            for col in range(width):
                cell = cells[col]
                cell.text = ""
                paragraph = cell.paragraphs[0]
                paragraph.paragraph_format.line_spacing = 1.15
                text = row[col] if col < len(row) else ""
                self._write_inline(paragraph, parse_inline(text), base_size=Pt(10))
                if index == 0:
                    cell_shade(cell, "E7EEF7")
                    for run in paragraph.runs:
                        run.font.bold = True
        # 表头跨页重复
        header = table.rows[0]
        tr_pr = header._tr.get_or_add_trPr()
        repeat = OxmlElement("w:tblHeader")
        repeat.set(qn("w:val"), "true")
        tr_pr.append(repeat)
        self.document.add_paragraph()

    def add_toc(self) -> None:
        add_toc(self.document)

    def add_page_break(self) -> None:
        self.document.add_paragraph().add_run().add_break(WD_BREAK.PAGE)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.document.save(str(path))


# ---------------------------------------------------------------- Markdown → docx


def convert(markdown_path: Path, output_path: Path, *,
            image_base: Path | None = None) -> dict[str, Any]:
    lines = markdown_path.read_text(encoding="utf-8").splitlines()
    title = ""
    for line in lines:
        if line.startswith("# "):
            title = line[2:].strip()
            break

    writer = DocxWriter(markdown_path.parent, title=title, image_base=image_base)
    writer.add_toc()

    #: 标题层级整体下移一级：文档用 `# ` 只写文首标题（已作封面标题），
    #: 正文主章节是 `## `、子章节是 `### `。若直接照搬，Word 里"一级标题"永远为空，
    #: 目录域（TOC \o "1-3"）也抓不到主章节 —— 实测踩过。
    #: 注意 `# ` 在 bash 代码块里是**注释**，本函数内代码块先于标题分支处理，不受影响。
    LEVEL_SHIFT = -1

    index = 0
    first_heading_skipped = False
    while index < len(lines):
        line = lines[index]

        # 代码块
        fence = FENCE_RE.match(line)
        if fence:
            language = fence.group(2)
            body: list[str] = []
            index += 1
            while index < len(lines) and not FENCE_RE.match(lines[index]):
                body.append(lines[index])
                index += 1
            writer.add_code_block(body, language)
            index += 1
            continue

        if not line.strip():
            index += 1
            continue

        if HR_RE.match(line):
            paragraph = writer.document.add_paragraph()
            p_pr = paragraph._p.get_or_add_pPr()
            borders = OxmlElement("w:pBdr")
            bottom = OxmlElement("w:bottom")
            bottom.set(qn("w:val"), "single")
            bottom.set(qn("w:sz"), "6")
            bottom.set(qn("w:color"), "BFBFBF")
            borders.append(bottom)
            p_pr.append(borders)
            index += 1
            continue

        heading = HEADING_RE.match(line)
        if heading:
            level = len(heading.group(1))
            text = heading.group(2).strip()
            if level == 1 and not first_heading_skipped:
                first_heading_skipped = True      # 文首一级标题已作为封面标题写过
            else:
                writer.add_heading(max(1, level + LEVEL_SHIFT), text)
            index += 1
            continue

        # 表格（带首尾竖线的标准表 / 不带首尾竖线的网格表）
        if looks_like_table(lines, index):
            is_grid = not TABLE_ROW_RE.match(line)
            columns = count_grid_columns(lines[index + 1]) if is_grid else 0
            rows = [
                split_grid_row(line, columns) if is_grid else split_table_row(line)
            ]
            index += 2
            while index < len(lines) and lines[index].strip():
                candidate = lines[index]
                if is_grid:
                    if HEADING_RE.match(candidate) or FENCE_RE.match(candidate):
                        break
                    cells = split_grid_row(candidate, columns)
                    if len(cells) != columns:
                        break
                    rows.append(cells)
                else:
                    if not TABLE_ROW_RE.match(candidate):
                        break
                    rows.append(split_table_row(candidate))
                index += 1
            writer.add_table(rows)
            continue

        # 引用块
        if QUOTE_RE.match(line):
            block = []
            while index < len(lines) and QUOTE_RE.match(lines[index]):
                block.append(QUOTE_RE.match(lines[index]).group(1))  # type: ignore[union-attr]
                index += 1
            writer.add_quote("\n".join(block))
            continue

        # 列表
        ordered = OL_RE.match(line)
        unordered = UL_RE.match(line)
        if ordered or unordered:
            match = ordered or unordered
            indent = len(match.group(1)) // 2
            text = match.group(3) if ordered else match.group(2)
            writer.add_list_item(text, bool(ordered), indent)
            index += 1
            continue

        # 普通段落（合并连续行）
        block = [line.strip()]
        index += 1
        while index < len(lines) and lines[index].strip() and not any(
            rx.match(lines[index])
            for rx in (FENCE_RE, HEADING_RE, TABLE_ROW_RE, UL_RE, OL_RE, HR_RE, QUOTE_RE)
        ):
            block.append(lines[index].strip())
            index += 1
        writer.add_paragraph(" ".join(block))

    writer.save(output_path)
    return {
        "output": output_path,
        "embedded_images": writer.embedded_images,
        "missing_images": writer.missing_images,
        "paragraphs": len(writer.document.paragraphs),
        "tables": len(writer.document.tables),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Markdown → Word（图片内嵌）")
    parser.add_argument("source", nargs="?", help="输入的 .md 文件")
    parser.add_argument("-o", "--output", help="输出的 .docx（默认同名同目录）")
    parser.add_argument("--all", action="store_true", help="批量转换交付单元里的文档")
    parser.add_argument("--image-base",
                        help="图片所在目录（md 与图片分开放时必须给出，例如归档的 md 配 code/ 下的图表）")
    args = parser.parse_args(argv)

    #: 交付单元（与 code/ 同级）里的四份文档
    bundle = Path(__file__).resolve().parent.parent.parent

    if args.all:
        targets = [
            bundle / "系统评测报告.md",
            bundle / "技术设计文档.md",
            bundle / "用户使用手册.md",
            bundle / "交付物与提交清单.md",
        ]
    elif args.source:
        targets = [Path(args.source)]
    else:
        parser.error("需要给出输入文件，或使用 --all")
        return 2

    failures = 0
    for md in targets:
        if not md.is_file():
            print(f"[SKIP] 找不到 {md}")
            failures += 1
            continue
        out = Path(args.output) if (args.output and len(targets) == 1) else md.with_suffix(".docx")
        info = convert(md, out,
                       image_base=Path(args.image_base).resolve() if args.image_base else None)
        size = out.stat().st_size / 1024
        print(f"[OK] {md.name} → {out.name}（{size:.0f} KB ｜ 内嵌图片 {info['embedded_images']} 张"
              f" ｜ 段落 {info['paragraphs']} ｜ 表格 {info['tables']}）")
        if info["missing_images"]:
            print(f"     ⚠ 缺失图片 {len(info['missing_images'])} 张：{info['missing_images']}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
