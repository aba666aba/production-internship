"""对用户放入 data/raw/ 的真实 PDF 批量解析测试。

关注点：
1. 哪些能解析、哪些是扫描件（需 OCR）
2. 中文提取质量（对 pymupdf / pdfplumber / pypdf 三后端对比）
3. 中文文件名的兼容性（之前列为风险点）
4. 解析速度
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, ".")
from src.ingestion.loaders.base import discover_files, load_pdf  # noqa: E402

RAW = Path("data/raw")
pdfs = discover_files([RAW], suffixes={".pdf"})
print("=" * 100)
print(f"发现 {len(pdfs)} 个 PDF")
print("=" * 100)

# ---- 单文件详情（用默认 auto 后端）----
print(f"\n{'文件名':<52}{'MB':>7}{'后端':>11}{'页':>5}{'字符':>9}{'中文':>8}{'耗时s':>8}")
print("-" * 100)

rows = []
for path in sorted(pdfs, key=lambda p: p.name):
    name = path.name
    display = name if len(name) <= 50 else name[:47] + "..."
    size_mb = path.stat().st_size / 1024 / 1024
    t0 = time.perf_counter()
    r = load_pdf(path)
    cost = time.perf_counter() - t0
    text = r.document.text if r.document else ""
    zh = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
    print(f"{display:<52}{size_mb:>7.1f}{(r.backend or '—'):>11}"
          f"{r.pages:>5}{r.char_count:>9}{zh:>8}{cost:>8.2f}")
    rows.append({"name": name, "size_mb": size_mb, "ok": r.ok, "backend": r.backend,
                 "pages": r.pages, "chars": r.char_count, "zh": zh, "cost": cost,
                 "error": r.error})

print("-" * 100)

# ---- 汇总 ----
ok = [r for r in rows if r["ok"]]
failed = [r for r in rows if not r["ok"]]
total_pages = sum(r["pages"] for r in ok)
total_chars = sum(r["chars"] for r in ok)
total_zh = sum(r["zh"] for r in ok)

print(f"\n解析成功: {len(ok)}/{len(rows)}")
print(f"总页数:   {total_pages} 页")
print(f"总字符:   {total_chars:,} 字符（其中中文 {total_zh:,}）")
print(f"平均:     {total_chars // max(total_pages,1):,} 字符/页")
if failed:
    print(f"\n❌ 失败文件:")
    for r in failed:
        print(f"   {r['name']}  →  {r['error'][:70]}")

# ---- 可疑：每页字符过少 = 可能是扫描件 ----
print("\n" + "=" * 100)
print("可疑文件（每页字符 < 100，可能是扫描件或图片型）")
print("=" * 100)
suspicious = [r for r in ok if r["pages"] > 0 and r["chars"] / r["pages"] < 100]
if suspicious:
    for r in suspicious:
        print(f"  {r['name'][:56]:<58} {r['chars']} 字符 / {r['pages']} 页 "
              f"= {r['chars']/r['pages']:.0f} 字符/页")
else:
    print("  无（所有文件都有正常文本层）")

# ---- 中文文件名兼容性 ----
print("\n" + "=" * 100)
print("中文文件名兼容性")
print("=" * 100)
cn_files = [r for r in rows if any("\u4e00" <= ch <= "\u9fff" for ch in r["name"])]
print(f"  中文文件名: {len(cn_files)} 个")
print(f"  其中解析成功: {len([r for r in cn_files if r['ok']])} 个")
print("  → 文件名编码未影响加载 ✓" if len([r for r in cn_files if r["ok"]]) == len(cn_files)
      else "  → 有文件因文件名问题失败 ✗")

# ---- 三后端对比（挑 2 个代表性文件）----
print("\n" + "=" * 100)
print("三后端对比（挑一个教材章节 + 一个行政文件）")
print("=" * 100)
samples = [p for p in sorted(pdfs) if "chap5" in p.name or "第二课堂" in p.name][:2]
print(f"\n{'文件':<40}{'后端':<12}{'状态':<7}{'耗时s':>8}{'字符':>9}{'中文':>8}")
print("-" * 88)
for path in samples:
    display = path.name if len(path.name) <= 38 else path.name[:35] + "..."
    for backend in ("pymupdf", "pdfplumber", "pypdf"):
        t0 = time.perf_counter()
        r = load_pdf(path, backend=backend)
        cost = time.perf_counter() - t0
        text = r.document.text if r.document else ""
        zh = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
        print(f"{display:<40}{backend:<12}{'成功' if r.ok else '失败':<7}"
              f"{cost:>8.2f}{r.char_count:>9}{zh:>8}")
    print()
