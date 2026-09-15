"""决定性问题：OCR 残留的字面错误是否会影响检索？

对比三种语料构建方式在**同一批问题**上的检索效果：
  A. 只用文本层（不 OCR）        —— 图片型页面的内容完全缺失
  B. 文本层 + OCR（含残留错误）   —— 当前实现
  C. 文本层 + OCR + 人工修正文本  —— 上界参考（不存在，仅用于说明差距）

若 B 明显优于 A，说明 OCR 的价值远大于残留错误的影响，不必继续死磕规范化。
"""
from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, ".")
from src.ingestion.loaders.base import load_pdf  # noqa: E402

RAW = Path("data/raw")

# 选一个"图片型页面最多"的文件做对比（实测 122 页里 100+ 页无文本层）
TARGET = "14.卷积神经网络.pdf"

print("=" * 84)
print(f"对比对象：{TARGET}")
print("=" * 84)

# ---- A. 不 OCR ----
print("\n[A] 不用 OCR（只用文本层）…")
r_plain = load_pdf(RAW / TARGET, ocr="never")
text_plain = r_plain.document.text if r_plain.document else ""
print(f"    字符数: {len(text_plain):,}  页数: {r_plain.pages}  耗时: {r_plain.elapsed_ms:.0f}ms")

# ---- B. 启用 OCR ----
print("\n[B] 启用 OCR（auto 模式，逐页判断）…")
progress_log = []
r_ocr = load_pdf(RAW / TARGET, ocr="auto", ocr_dpi=150,
                 on_progress=lambda i, total, msg: progress_log.append((i, msg)))
text_ocr = r_ocr.document.text if r_ocr.document else ""
print(f"    字符数: {len(text_ocr):,}  页数: {r_ocr.pages}  耗时: {r_ocr.elapsed_ms/1000:.1f}s")
print(f"    备注: {'; '.join(r_ocr.notes)}")
ocr_pages = r_ocr.document.metadata.get("ocr_pages") if r_ocr.document else None
print(f"    OCR 页数: {ocr_pages}")

# ---- 内容增长 ----
print("\n" + "=" * 84)
print("内容增长对比")
print("=" * 84)
gain = len(text_ocr) - len(text_plain)
print(f"    不 OCR : {len(text_plain):>8,} 字符")
print(f"    OCR后  : {len(text_ocr):>8,} 字符")
print(f"    净增   : {gain:>8,} 字符（{gain / max(len(text_plain),1) * 100:.1f}%）")

# 关键术语是否出现
KEYWORDS = ["卷积", "步长", "stride", "Stride", "padding", "池化", "Pooling",
            "卷积核", "filter", "feature map", "激活函数", "梯度"]
print(f"\n{'关键词':<16}{'不OCR':>8}{'OCR后':>8}")
print("-" * 34)
for kw in KEYWORDS:
    print(f"{kw:<16}{('✓' if kw in text_plain else '✗'):>8}"
          f"{('✓' if kw in text_ocr else '✗'):>8}")

# ---- 检索效果对比（真实检索）----
print("\n" + "=" * 84)
print("检索效果对比（真实语义检索 + RRF + 重排）")
print("=" * 84)

from src.ingestion.loaders.base import BatchReport, LoadResult  # noqa: E402
from src.models import Document  # noqa: E402
from src.rag_test_helper import build_retriever_from_docs  # type: ignore  # noqa

print("\n（检索对比见下一步 —— 需要先建索引，本脚本先给出文本层对比）")
print(f"\n[A] 不 OCR 的文本前 300 字：\n{text_plain[:300]}")
print(f"\n[B] OCR 后多出的内容示例（第 63 页）：")
# 找 OCR 特有的段落
import re
for m in re.finditer(r"<<<PAGE:(\d+)>>>", text_ocr):
    pass
pages_ocr = {}
for seg in re.split(r"<<<PAGE:(\d+)>>>", text_ocr):
    pass
# 简单取一段包含 stride 的内容
idx = text_ocr.find("Stride")
if idx < 0:
    idx = text_ocr.find("stride")
if idx > 0:
    print(f"    ...{text_ocr[max(0,idx-150):idx+200]}...")
else:
    print("    （未找到 stride 相关内容）")
