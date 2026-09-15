"""生成 PDF 解析测试用的样本文件（供 verify_pdf_backends.py 与 probe_* 使用）。

这些样本由脚本**现场生成**，不依赖仓库中的二进制文件 —— 否则新克隆的仓库
（``eval/_work/`` 被 gitignore）无法复现测试。

覆盖场景：中文正文、英文+公式、空格对齐伪表格、双栏排版、多页、
图片型（需 OCR）、跨页表格、带边框表格、三线表、无文本层。
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

#: 中文字体候选（Windows 常见）。找不到时不写中文，避免生成乱码 PDF
_FONT_CANDIDATES = [
    r"C:\Windows\Fonts\msyh.ttc",
    r"C:\Windows\Fonts\simsun.ttc",
    r"C:\Windows\Fonts\simhei.ttf",
    r"C:\Windows\Fonts\Deng.ttf",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/System/Library/Fonts/PingFang.ttc",
]


def find_cjk_font() -> Optional[str]:
    for candidate in _FONT_CANDIDATES:
        if Path(candidate).exists():
            return candidate
    return None


ZH_TEXT = """基于注意力机制的图像分类方法研究

摘要
本文提出一种基于注意力机制的图像分类方法，在 ImageNet 数据集上达到 85.2% 的 Top-1 准确率。
我们使用 ResNet-50 作为主干网络，并在每个残差块后引入 BatchNormalization 以加速收敛。

1 引言
近年来，深度学习在计算机视觉领域取得了显著进展。卷积神经网络通过局部感受野和权值共享
有效降低了参数量。

2 方法
我们采用多头自注意力机制替代部分卷积层。输入特征图被划分为固定大小的 patch。

3 实验
实验表明，正则化策略可以有效缓解过拟合现象。

4 结论
消融实验验证了注意力模块与正则化策略各自的有效性。"""

EN_TEXT = """Attention-based Image Classification

Abstract
We propose an attention-based method for image classification, achieving 85.2% top-1
accuracy on ImageNet. We use ResNet-50 as the backbone.

Method
The input image is split into fixed-size patches.

Formula
Attention(Q, K, V) = softmax(QK^T / sqrt(d_k)) V

Conclusion
Ablation studies validate the effectiveness of the attention module."""


def _insert(page, rect, text: str, font: Optional[str], size: int = 10) -> None:
    """插入文本，有中文字体时用 CJK 字体。"""
    if font:
        page.insert_textbox(rect, text, fontsize=size, fontname="china-s", fontfile=font)
    else:
        page.insert_textbox(rect, text, fontsize=size)


def build_samples(out_dir: Path) -> Dict[str, Path]:
    """生成全部测试 PDF，返回 ``{文件名: 路径}``。"""
    import pymupdf

    out_dir.mkdir(parents=True, exist_ok=True)
    font = find_cjk_font()
    made: Dict[str, Path] = {}

    def _save(name: str, doc) -> Path:
        path = out_dir / name
        doc.save(str(path))
        doc.close()
        made[name] = path
        return path

    # 01 纯中文（2 页）
    doc = pymupdf.open()
    for piece in (ZH_TEXT, ZH_TEXT[:400]):
        _insert(doc.new_page(), pymupdf.Rect(50, 60, 545, 780), piece, font)
    _save("01_chinese.pdf", doc)

    # 02 纯英文 + 公式
    doc = pymupdf.open()
    for piece in (EN_TEXT, EN_TEXT[:300]):
        _insert(doc.new_page(), pymupdf.Rect(50, 60, 545, 780), piece, None)
    _save("02_mixed_en.pdf", doc)

    # 03 空格对齐伪表格
    doc = pymupdf.open()
    rows = ["Model            Top-1    Top-5    Params", "-" * 46] + [
        f"ResNet-{n:<9}{70 + i * 2:<9}{89 + i:<9}{25.6 + i:<8.1f}"
        for i, n in enumerate([18, 34, 50, 101, 152])
    ]
    _insert(doc.new_page(), pymupdf.Rect(50, 60, 545, 700),
            "Table 1: Comparison\n\n" + "\n".join(rows), None)
    _save("03_table.pdf", doc)

    # 04 双栏排版
    doc = pymupdf.open()
    page = doc.new_page()
    _insert(page, pymupdf.Rect(50, 60, 290, 760), ZH_TEXT[:600], font)
    _insert(page, pymupdf.Rect(310, 60, 550, 760), ZH_TEXT[:600], font)
    _save("04_two_column.pdf", doc)

    # 05 多页（8 页）
    doc = pymupdf.open()
    chunk = len(ZH_TEXT) // 8 + 1
    for i in range(8):
        _insert(doc.new_page(), pymupdf.Rect(50, 60, 545, 780),
                ZH_TEXT[i * chunk:(i + 1) * chunk], font)
    _save("05_multipage.pdf", doc)

    # 06 多页长文（6 页）
    doc = pymupdf.open()
    long_text = ZH_TEXT * 3
    chunk = len(long_text) // 6 + 1
    for i in range(6):
        _insert(doc.new_page(), pymupdf.Rect(50, 60, 545, 780),
                long_text[i * chunk:(i + 1) * chunk], font)
    _save("06_long.pdf", doc)

    # 07 图片型（渲染文本为图片再包成 PDF）—— 需 OCR
    doc = pymupdf.open()
    page = doc.new_page()
    _insert(page, pymupdf.Rect(60, 60, 535, 700),
            "Scanned Document Simulation\n\nThis page is an IMAGE, not text.", None)
    png = page.get_pixmap(dpi=150).tobytes("png")
    doc.close()
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    page.insert_image(pymupdf.Rect(0, 0, 595, 842), stream=png)
    _save("07_scanned.pdf", doc)

    # 08 跨页表格
    doc = pymupdf.open()
    lines = ["Table 2: Full comparison"]
    lines += [f"ResNet-{i:<4} {70 + i % 20:<6} {89 + i % 9:<6} {25.0 + i:<7.1f}"
              for i in range(60)]
    for start in range(0, len(lines), 55):
        _insert(doc.new_page(), pymupdf.Rect(50, 60, 545, 780),
                "\n".join(lines[start:start + 55]), None, size=9)
    _save("08_crosspage_table.pdf", doc)

    # 09 无文本层（只有图形）
    doc = pymupdf.open()
    page = doc.new_page()
    for i in range(6):
        page.draw_rect(pymupdf.Rect(60, 80 + i * 40, 500, 108 + i * 40))
    _save("09_no_text_layer.pdf", doc)

    # 10 带边框表格
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((60, 60), "Table 3: Ruled table", fontsize=11)
    cols, rows_y = [60, 180, 280, 380, 480], [90, 120, 150, 180, 210, 240]
    for y in rows_y:
        page.draw_line(pymupdf.Point(cols[0], y), pymupdf.Point(cols[-1], y))
    for x in cols:
        page.draw_line(pymupdf.Point(x, rows_y[0]), pymupdf.Point(x, rows_y[-1]))
    data = [["Model", "Top-1", "Top-5", "Params"],
            ["ResNet-18", "70.1", "89.2", "11.7M"],
            ["ResNet-50", "76.1", "92.9", "25.6M"],
            ["ViT-B/16", "81.2", "95.5", "86.6M"]]
    for r, row in enumerate(data):
        for c, cell in enumerate(row):
            page.insert_text((cols[c] + 6, rows_y[r] + 20), cell, fontsize=10)
    _save("10_ruled_table.pdf", doc)

    # 11 三线表
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((60, 60), "Table 4: Booktabs style", fontsize=11)
    for y in (90, 115, 200):
        page.draw_line(pymupdf.Point(60, y), pymupdf.Point(500, y))
    cols = [60, 180, 280, 380]
    data = [["Method", "Acc", "F1", "AUC"]] + [
        [f"Method-{i}", f"{80 + i}.1", f"{78 + i}.5", f"0.9{i}"] for i in range(5)
    ]
    for r, row in enumerate(data):
        for c, cell in enumerate(row):
            page.insert_text((cols[c] + 6, 90 + r * 18 + 14), cell, fontsize=10)
    _save("11_booktabs_table.pdf", doc)

    # 12 中文图片型（需 OCR，用于验证中文识别与规范化）
    doc = pymupdf.open()
    page = doc.new_page()
    _insert(page, pymupdf.Rect(60, 60, 535, 700), ZH_TEXT[:300], font, size=13)
    png = page.get_pixmap(dpi=150).tobytes("png")
    doc.close()
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    page.insert_image(pymupdf.Rect(0, 0, 595, 842), stream=png)
    _save("12_chinese_scanned.pdf", doc)

    return made


SCENARIO_LABELS: List[tuple] = [
    ("01_chinese.pdf", "纯中文文本（2 页）"),
    ("02_mixed_en.pdf", "纯英文 + 公式（2 页）"),
    ("03_table.pdf", "空格对齐伪表格（1 页）"),
    ("04_two_column.pdf", "双栏排版（1 页）"),
    ("05_multipage.pdf", "多页（8 页）"),
    ("06_long.pdf", "多页长文（6 页）"),
    ("07_scanned.pdf", "图片型（英文，需 OCR）"),
    ("08_crosspage_table.pdf", "跨页表格（2 页）"),
    ("10_ruled_table.pdf", "带边框表格"),
    ("11_booktabs_table.pdf", "三线表"),
    ("09_no_text_layer.pdf", "无文本层"),
    ("12_chinese_scanned.pdf", "图片型（中文，需 OCR）"),
]
