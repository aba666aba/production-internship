"""模块一 5.1.1 · PDF 后端对比实验脚本。

对应方案产出要求：对比 PyPDF2、pdfplumber、pymupdf 三种方案并选出最优。

用法::

    python -m src.ingestion.loaders.pdf_compare data/raw/paper.pdf
    python -m src.ingestion.loaders.pdf_compare data/raw          # 目录内所有 PDF
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence

from src.ingestion.loaders.base import (
    DEFAULT_PDF_BACKEND_ORDER,
    available_pdf_backends,
    compare_pdf_backends,
    discover_files,
)


def summarize(results: Sequence[Any]) -> Dict[str, Any]:
    """把各后端结果整理成可对比的指标表。"""
    table: Dict[str, Any] = {}
    for result in results:
        table[result.backend or "unavailable"] = {
            "可用": result.ok,
            "耗时(ms)": round(result.elapsed_ms, 1),
            "页数": result.pages,
            "字符数": result.char_count,
            "字符/秒": round(result.char_count / (result.elapsed_ms / 1000), 0)
            if result.ok and result.elapsed_ms > 0 else 0,
            "备注": "; ".join(result.notes) or "",
            "错误": result.error,
        }
    return table


def _print_table(table: Dict[str, Any]) -> None:
    headers = ["后端", "可用", "耗时(ms)", "页数", "字符数", "字符/秒"]
    rows = []
    for backend, info in table.items():
        rows.append([
            backend,
            "是" if info["可用"] else "否",
            str(info["耗时(ms)"]),
            str(info["页数"]),
            str(info["字符数"]),
            str(int(info["字符/秒"])),
        ])

    widths = [max(len(str(r[i])) for r in [headers] + rows) for i in range(len(headers))]
    line = "  ".join(str(h).ljust(widths[i]) for i, h in enumerate(headers))
    print(line)
    print("-" * len(line))
    for row in rows:
        print("  ".join(str(c).ljust(widths[i]) for i, c in enumerate(row)))


def main(argv: List[str]) -> int:
    targets = argv[1:] or ["data/raw"]
    status = available_pdf_backends()
    print("PDF 后端可用性：", json.dumps(status, ensure_ascii=False))

    pdfs: List[Path] = []
    for target in targets:
        path = Path(target)
        if path.is_dir():
            pdfs.extend(discover_files([path], suffixes={".pdf"}))
        elif path.suffix.lower() == ".pdf":
            pdfs.append(path)

    if not pdfs:
        print(f"未找到 PDF 文件：{targets}")
        print(f"提示：把待测论文放入 data/raw/ 后重试。")
        print(f"当前可用的对比后端：{list(DEFAULT_PDF_BACKEND_ORDER)}")
        return 1

    for pdf in pdfs:
        print(f"\n=== {pdf.name} ===")
        start = time.perf_counter()
        results = compare_pdf_backends(pdf)
        table = summarize(results)
        _print_table(table)
        best = max(
            (r for r in results if r.ok),
            key=lambda r: r.char_count / max(r.elapsed_ms, 1e-6),
            default=None,
        )
        if best:
            print(
                f"→ 综合最优：{best.backend}（{best.char_count} 字符 / "
                f"{best.elapsed_ms:.0f} ms），总耗时 {(time.perf_counter() - start):.2f}s"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
