"""PDF 解析能力完整实测报告生成（输出 Markdown 表格到 eval/results/）。

自包含：测试样本由 ``scripts/_pdf_samples.py`` **现场生成**，
不依赖仓库中任何二进制文件（``eval/_work/`` 被 gitignore，否则新克隆无法复现）。
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, ".")
sys.path.insert(0, str(Path(__file__).resolve().parent))

from _pdf_samples import SCENARIO_LABELS, build_samples  # noqa: E402
from src.ingestion.loaders.base import (  # noqa: E402
    SUPPORTED_SUFFIXES,
    available_pdf_backends,
    load_pdf,
)

PDF_DIR = Path("eval/_work/pdf_probe")
BACKENDS = ("pymupdf", "pdfplumber", "pypdf")

# 现场生成测试样本（已存在则覆盖）
print(f"生成测试样本到 {PDF_DIR} …")
made = build_samples(PDF_DIR)
print(f"已生成 {len(made)} 个 PDF\n")

SCENARIOS = SCENARIO_LABELS

lines: list[str] = []
A = lines.append

A("# PDF 解析能力实测报告")
A("")
A("> 由 `scripts/verify_pdf_backends.py` 自动生成。测试文件由脚本用 PyMuPDF 现场生成，")
A("> 内容包含中文正文、英文公式、表格、双栏排版、图片型扫描件等真实场景。")
A("")
A("## 一、三后端总览")
A("")
A(f"| 文件 | 场景 | {' | '.join(BACKENDS)} |")
A(f"| --- | --- | {' | '.join(['---'] * len(BACKENDS))} |")

detail: list[tuple] = []
for name, desc in SCENARIOS:
    path = PDF_DIR / name
    if not path.exists():
        continue
    cells = []
    for backend in BACKENDS:
        r = load_pdf(path, backend=backend)
        if r.ok:
            cells.append(f"✓ {r.elapsed_ms:.1f}ms / {r.char_count}字符")
        else:
            cells.append("✗ 失败")
        detail.append((name, desc, backend, r))
    A(f"| `{name}` | {desc} | {' | '.join(cells)} |")

A("")
A("## 二、中文保真度（决定后端选型的关键指标）")
A("")
A("| 文件 | pymupdf 中文字符 | pdfplumber 中文字符 | pypdf 中文字符 |")
A("| --- | --- | --- | --- |")
for name, desc in SCENARIOS:
    path = PDF_DIR / name
    if not path.exists():
        continue
    counts = []
    for backend in BACKENDS:
        r = load_pdf(path, backend=backend)
        t = r.document.text if r.document else ""
        counts.append(sum(1 for ch in t if "\u4e00" <= ch <= "\u9fff"))
    if any(counts):
        A(f"| `{name}` | {counts[0]} | {counts[1]} | **{counts[2]}** ⚠️ |" if counts[2] < counts[0] * 0.5
          else f"| `{name}` | {counts[0]} | {counts[1]} | {counts[2]} |")

A("")
A("## 三、速度对比（同一文件的解析耗时，毫秒）")
A("")
A("| 文件 | pymupdf | pdfplumber | pypdf |")
A("| --- | --- | --- | --- |")
for name, desc in SCENARIOS:
    path = PDF_DIR / name
    if not path.exists():
        continue
    times = []
    for backend in BACKENDS:
        r = load_pdf(path, backend=backend)
        times.append(f"{r.elapsed_ms:.1f}" if r.ok else "失败")
    A(f"| `{name}` | {times[0]} | {times[1]} | {times[2]} |")

A("")
A("## 四、结构化能力")
A("")
A("| 能力 | pymupdf | pdfplumber | pypdf |")
A("| --- | --- | --- | --- |")
A("| 按块提取（保留段落结构） | ✅ `get_text(\"blocks\")` | ✅ 自动 | ❌ 仅纯文本 |")
A("| 双栏排版按列排序 | ✅ 已实现 | ❌ 左右栏交错 | ❌ 左右栏交错 |")
A("| 表格结构提取 | ❌ | ✅ `extract_tables()` | ❌ |")
A("| 需要边框才识别表格 | — | ⚠️ 是 | — |")
A("| 中文 CID 字体解码 | ✅ | ✅ | ❌ 乱码 |")
A("| 速度 | 最快 | 最慢 | 中等 |")

A("")
A("## 五、支持的文件格式")
A("")
A("| 格式 | 扩展名 | 状态 | 说明 |")
A("| --- | --- | --- | --- |")
A("| PDF | `.pdf` | ✅ 三后端可选 | 文本型可用；扫描件需 OCR（见第六节） |")
A("| Word | `.docx` | ✅ | python-docx，含表格提取 |")
A("| Word 旧版 | `.doc` | ❌ 明确拒绝 | 提示「请先另存为 .docx」 |")
A("| Markdown | `.md` `.markdown` | ✅ | 按纯文本读入（标记由后续切分处理） |")
A("| 纯文本 | `.txt` `.text` | ✅ | 自动尝试 utf-8/utf-8-sig/gb18030/gbk/latin-1 |")
A("| 其他 | 任意 | ❌ 明确拒绝 | 返回「不支持的文件类型」而非崩溃 |")

A("")
A(f"注册的扩展名集合：`{sorted(SUPPORTED_SUFFIXES)}`")
A("")

out = Path("eval/results/pdf_capability.md")
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text("\n".join(lines), encoding="utf-8")
print("\n".join(lines))
print(f"\n报告已写入: {out}")

# ---- 严格核验：是否真的存在"失败"场景 ----
print("\n" + "=" * 78)
print("核验：图片型 PDF 与无文本层 PDF 是否真的全部失败")
print("=" * 78)
for name in ("07_scanned.pdf", "09_no_text_layer.pdf"):
    path = PDF_DIR / name
    if not path.exists():
        continue
    results = [load_pdf(path, backend=b) for b in BACKENDS]
    ok = [r for r in results if r.ok]
    print(f"  {name}: {len(ok)}/3 后端成功"
          f"{'（全部失败 → 需要 OCR）' if not ok else ''}")
    for r in results:
        if not r.ok:
            print(f"     {r.backend:<12} {r.error[:60]}")
