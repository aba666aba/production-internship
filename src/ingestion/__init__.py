"""模块一 · 文档处理与检索层的对外导出入口。

用法::

    from src.ingestion import load_batch, split_documents

    report = load_batch(["data/raw"])
    print(report.summary())
    chunks, stats = split_documents(report.documents, strategy="recursive", chunk_size=512)
"""

from src.ingestion.loaders.base import (
    DEFAULT_PDF_BACKEND_ORDER,
    PAGE_MARKER,
    SUPPORTED_SUFFIXES,
    BatchReport,
    LoadResult,
    available_pdf_backends,
    compare_pdf_backends,
    discover_files,
    load_batch,
    load_docx,
    load_file,
    load_pdf,
    load_text,
    split_page_markers,
    strip_page_markers,
)
from src.ingestion.splitters.strategies import (
    RECURSIVE_SEPARATORS,
    SPLITTERS,
    SplitStats,
    compare_strategies,
    split_document,
    split_documents,
    split_fixed,
    split_recursive,
    split_semantic,
)

__all__ = [
    # 加载器
    "load_file", "load_pdf", "load_docx", "load_text", "load_batch",
    "discover_files", "compare_pdf_backends", "available_pdf_backends",
    "split_page_markers", "strip_page_markers",
    "LoadResult", "BatchReport", "PAGE_MARKER",
    "SUPPORTED_SUFFIXES", "DEFAULT_PDF_BACKEND_ORDER",
    # 切分器
    "split_document", "split_documents", "compare_strategies",
    "split_fixed", "split_recursive", "split_semantic",
    "SplitStats", "SPLITTERS", "RECURSIVE_SEPARATORS",
]
