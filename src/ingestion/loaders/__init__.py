"""模块一 5.1.1 · 多格式文档加载器。"""

from src.ingestion.loaders.base import (
    DEFAULT_PDF_BACKEND_ORDER,
    PAGE_MARKER,
    PDF_BACKENDS,
    SUPPORTED_SUFFIXES,
    BatchReport,
    LoadResult,
    PdfPage,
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

__all__ = [
    "load_file", "load_pdf", "load_docx", "load_text", "load_batch",
    "discover_files", "compare_pdf_backends", "available_pdf_backends",
    "split_page_markers", "strip_page_markers",
    "LoadResult", "BatchReport", "PdfPage",
    "PAGE_MARKER", "PDF_BACKENDS", "SUPPORTED_SUFFIXES", "DEFAULT_PDF_BACKEND_ORDER",
]
