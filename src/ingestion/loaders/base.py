"""模块一 5.1.1 · 多格式文档加载器。

对应方案要求：
- 实现 PDF 加载器，对比 PyPDF2、pdfplumber、pymupdf 三种方案，选最优
- 实现 Word 文档加载器（python-docx）
- 实现 TXT / Markdown 等纯文本加载器
- 实现批量文档导入与状态追踪（进度显示、失败重试机制）

设计要点：
- 三种 PDF 后端实现同一接口，通过 ``PDF_BACKENDS`` 注册表统一对比
- 每个后端均为惰性导入，未安装时不影响其他后端（返回明确的不可用原因）
- 加载结果统一为 ``LoadResult``，携带成功/失败状态与诊断信息，便于批量导入追踪
"""

from __future__ import annotations

import importlib
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from src.models import Document
from src.text_utils import normalize_text

SUPPORTED_SUFFIXES = {".pdf", ".docx", ".doc", ".txt", ".md", ".markdown", ".text"}


# --------------------------------------------------------------------------- #
# 加载结果
# --------------------------------------------------------------------------- #
@dataclass
class LoadResult:
    """单个文件的加载结果，成功与失败都返回该结构（不抛异常）。"""

    source: str
    ok: bool
    document: Optional[Document] = None
    backend: str = ""
    error: str = ""
    elapsed_ms: float = 0.0
    pages: int = 0
    notes: List[str] = field(default_factory=list)

    @property
    def char_count(self) -> int:
        return self.document.char_count if self.document else 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "source": self.source,
            "ok": self.ok,
            "backend": self.backend,
            "error": self.error,
            "elapsed_ms": round(self.elapsed_ms, 2),
            "pages": self.pages,
            "char_count": self.char_count,
            "notes": list(self.notes),
        }


@dataclass
class BatchReport:
    """批量导入的状态追踪报告（对应"进度显示、失败重试机制"）。"""

    total: int = 0
    succeeded: int = 0
    failed: int = 0
    skipped: int = 0
    results: List[LoadResult] = field(default_factory=list)
    elapsed_ms: float = 0.0

    @property
    def documents(self) -> List[Document]:
        return [r.document for r in self.results if r.ok and r.document is not None]

    @property
    def failures(self) -> List[LoadResult]:
        return [r for r in self.results if not r.ok]

    def summary(self) -> str:
        return (
            f"共 {self.total} 个文件：成功 {self.succeeded}，失败 {self.failed}，"
            f"跳过 {self.skipped}，耗时 {self.elapsed_ms / 1000:.2f}s"
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "total": self.total,
            "succeeded": self.succeeded,
            "failed": self.failed,
            "skipped": self.skipped,
            "elapsed_ms": round(self.elapsed_ms, 2),
            "files": [r.to_dict() for r in self.results],
        }


# --------------------------------------------------------------------------- #
# PDF 三种后端（用于对比实验）
# --------------------------------------------------------------------------- #
@dataclass
class PdfPage:
    page: int
    text: str


def _module_available(name: str) -> bool:
    try:
        importlib.import_module(name)
        return True
    except Exception:
        return False


def _extract_pdf_pypdf(path: Path) -> Tuple[List[PdfPage], List[str]]:
    """PyPDF2 后端。纯 Python，无需额外系统依赖，速度中等。"""
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    pages = []
    for i, page in enumerate(reader.pages, start=1):
        try:
            pages.append(PdfPage(page=i, text=page.extract_text() or ""))
        except Exception as exc:                       # 单页失败不放弃整个文档
            pages.append(PdfPage(page=i, text=f"[第 {i} 页解析失败: {exc}]"))
    return pages, []


def _extract_pdf_pdfplumber(path: Path) -> Tuple[List[PdfPage], List[str]]:
    """pdfplumber 后端。表格与排版还原最好，速度最慢。"""
    import pdfplumber

    pages: List[PdfPage] = []
    with pdfplumber.open(str(path)) as pdf:
        for i, page in enumerate(pdf.pages, start=1):
            text = page.extract_text() or ""
            tables = page.extract_tables() or []
            if tables:
                rows = ["\t".join(str(c or "") for c in row) for table in tables for row in table]
                text = text + "\n[表格]\n" + "\n".join(rows)
            pages.append(PdfPage(page=i, text=text))
    return pages, [f"检测到 {sum(1 for p in pages if '[表格]' in p.text)} 页含表格"]


def _extract_pdf_pymupdf(path: Path) -> Tuple[List[PdfPage], List[str]]:
    """PyMuPDF 后端。速度最快，公式与双栏还原较好。

    注意包名：PyMuPDF ≥1.24 推荐 ``import pymupdf``，旧的 ``import fitz``
    已弃用并会打印弃用警告（实测 PyMuPDF 1.28.2 仍可用但会告警）。
    这里优先新包名，失败则回退旧名以兼容老版本。
    """
    try:
        import pymupdf as fitz          # PyMuPDF ≥1.24 正式包名
    except ImportError:                  # pragma: no cover - 兼容旧版本
        import fitz  # type: ignore

    notes: List[str] = []
    pages: List[PdfPage] = []
    with fitz.open(str(path)) as doc:
        for i, page in enumerate(doc, start=1):
            # 双栏排版：按列顺序提取，避免左右栏文字交错
            blocks = page.get_text("blocks") or []
            if blocks:
                two_column = len(blocks) > 8 and _looks_two_column(blocks, page.rect.width)
                if two_column:
                    notes.append("检测到疑似双栏排版，已按列排序")
                    mid = page.rect.width / 2
                    blocks = sorted(
                        blocks,
                        key=lambda b: (0 if (b[0] + b[2]) / 2 <= mid else 1, b[1]),
                    )
                text = "\n".join(str(b[4]) for b in blocks)
            else:
                text = page.get_text() or ""
            pages.append(PdfPage(page=i, text=text))
    return pages, sorted(set(notes))


def _looks_two_column(blocks: Sequence[Sequence[Any]], page_width: float) -> bool:
    """粗略判断是否双栏：多数文本块的中心集中在中线两侧。"""
    if page_width <= 0:
        return False
    mid = page_width / 2
    left = right = 0
    for b in blocks:
        center = (b[0] + b[2]) / 2
        if abs(center - mid) < page_width * 0.08:
            continue
        if center < mid:
            left += 1
        else:
            right += 1
    return left >= 3 and right >= 3


PDF_BACKENDS: Dict[str, Dict[str, Any]] = {
    "pymupdf": {
        # 包名注意：PyMuPDF ≥1.24 的正式包名是 ``pymupdf``；
        # 旧的 ``fitz`` 只是兼容别名，导入它会打印弃用警告。
        # 这里写 ``pymupdf``，旧版本由 ``available_pdf_backends`` 回退识别。
        "module": "pymupdf",
        "legacy_module": "fitz",
        "extract": _extract_pdf_pymupdf,
        "desc": "PyMuPDF：速度最快，双栏与公式还原较好",
    },
    "pdfplumber": {
        "module": "pdfplumber",
        "extract": _extract_pdf_pdfplumber,
        "desc": "pdfplumber：表格提取最好，速度最慢",
    },
    "pypdf": {
        "module": "pypdf",
        "extract": _extract_pdf_pypdf,
        "desc": "PyPDF2/pypdf：纯 Python，依赖最少，速度中等",
    },
}

#: 默认后端优先级（对比实验可用 compare_pdf_backends 得到实际最优）
DEFAULT_PDF_BACKEND_ORDER = ("pymupdf", "pdfplumber", "pypdf")


def available_pdf_backends() -> Dict[str, bool]:
    """返回每个 PDF 后端当前是否可用（供环境自检与实验报告使用）。

    兼容处理：
    - PyMuPDF ≥1.24 用 ``pymupdf`` 包名，旧版本只有 ``fitz``
    - pypdf 缺失时可回退到 PyPDF2

    注意：判断 PyMuPDF 可用性时**优先查 ``pymupdf``** —— 直接导入 ``fitz``
    会触发 PyMuPDF 的弃用警告（实测每次调用都打印）。
    """
    status: Dict[str, bool] = {}
    for name, cfg in PDF_BACKENDS.items():
        primary = cfg["module"]
        legacy = cfg.get("legacy_module")
        if name == "pypdf":
            primary = "pypdf" if _module_available("pypdf") else "PyPDF2"
        ok = _module_available(primary)
        if not ok and legacy:
            ok = _module_available(legacy)
        status[name] = ok
    return status


def _resolve_pypdf_extract() -> Callable[[Path], Tuple[List[PdfPage], List[str]]]:
    """pypdf 缺失时回退到 PyPDF2（二者 API 兼容）。"""
    if _module_available("pypdf"):
        return _extract_pdf_pypdf

    def _via_pypdf2(path: Path) -> Tuple[List[PdfPage], List[str]]:
        from PyPDF2 import PdfReader

        reader = PdfReader(str(path))
        pages = [
            PdfPage(page=i, text=page.extract_text() or "")
            for i, page in enumerate(reader.pages, start=1)
        ]
        return pages, ["使用 PyPDF2 兼容后端"]

    return _via_pypdf2


# --------------------------------------------------------------------------- #
# 图片型页面的 OCR 补全
# --------------------------------------------------------------------------- #
#: OCR 模式
#: - ``auto``：逐页判断，只对"文本层字符不足"的页面做 OCR（推荐）
#: - ``always``：所有页面都做 OCR（对已有文本层的页面通常无收益，较慢）
#: - ``never``：完全不使用 OCR（默认，保持原有行为不变）
OCR_MODES = ("auto", "always", "never")


def _ocr_pdf_pages(
    path: Path,
    page_texts: List[Tuple[int, str]],
    *,
    mode: str = "auto",
    dpi: int = 150,
    min_chars_per_page: int = 50,
    on_progress: Optional[Callable[[int, int, str], None]] = None,
) -> Tuple[List[Tuple[int, str]], List[str], Dict[str, Any]]:
    """对"图片型页面"补充 OCR 文本。

    设计要点：
    1. **逐页判断**（不是整文件判断）—— 实测的幻灯片 PDF 是混合型：
       前几页有标题文本层，后面的讲解页完全无文本。整文件判断会漏掉大部分内容。
    2. **保留页码** —— OCR 结果同样按 ``<<<PAGE:n>>>`` 标记拼回，
       否则引用溯源会丢失页码。
    3. **单页失败不影响整体** —— OCR 异常时保留该页原有（可能为空的）文本。

    Returns:
        ``(更新后的 (页码, 文本) 列表, 备注, OCR 统计)``
    """
    stats: Dict[str, Any] = {"engine": None, "pages_ocr": 0, "pages_skipped": 0,
                             "seconds": 0.0, "blocks": 0}
    if mode == "never":
        return page_texts, [], stats

    try:
        import pymupdf
    except ImportError:
        return page_texts, ["OCR 跳过：需要 PyMuPDF 渲染页面（pip install pymupdf）"], stats

    from src.ingestion.ocr import get_ocr_engine, ocr_available, page_needs_ocr

    if not ocr_available():
        return page_texts, ["OCR 跳过：未安装 rapidocr-onnxruntime"], stats

    engine = get_ocr_engine(dpi=dpi)
    stats["engine"] = f"rapidocr-onnxruntime (dpi={dpi}, mode={mode})"
    notes: List[str] = []

    original = {page: text for page, text in page_texts}
    updated: List[Tuple[int, str]] = []
    ocr_failures = 0

    with pymupdf.open(str(path)) as doc:
        total = doc.page_count
        for i, page in enumerate(doc, start=1):
            existing = original.get(i, "")
            need = mode == "always" or (
                mode == "auto" and page_needs_ocr(page, min_chars=min_chars_per_page)
            )
            if not need:
                stats["pages_skipped"] += 1
                updated.append((i, existing))
                if on_progress:
                    on_progress(i, total, f"第 {i} 页：已有文本层，跳过 OCR")
                continue

            try:
                result = engine.recognize_pdf_page(page, i)
                stats["pages_ocr"] += 1
                stats["blocks"] += result.blocks
                stats["seconds"] += result.elapsed_s
                # OCR 文本与原有文本合并（原有文本可能含标题等）
                merged = "\n".join(p for p in (existing.strip(), result.text.strip()) if p)
                updated.append((i, merged))
                if on_progress:
                    on_progress(i, total,
                                f"第 {i} 页：OCR 识别 {result.blocks} 块 / "
                                f"{len(result.text)} 字符（{result.elapsed_s:.1f}s）")
            except Exception as exc:
                ocr_failures += 1
                updated.append((i, existing))
                if on_progress:
                    on_progress(i, total, f"第 {i} 页：OCR 失败 {type(exc).__name__}")

    if stats["pages_ocr"]:
        notes.append(
            f"OCR 识别 {stats['pages_ocr']} 页（跳过 {stats['pages_skipped']} 页），"
            f"耗时 {stats['seconds']:.1f}s"
        )
    if ocr_failures:
        notes.append(f"{ocr_failures} 页 OCR 失败，保留原文")
    return updated, notes, stats


def _detect_needs_ocr(path: Path, min_chars_per_page: int = 50) -> bool:
    """快速判断文件是否含"图片型页面"（用于决定是否值得启动 OCR）。"""
    try:
        import pymupdf
    except ImportError:
        return False
    try:
        with pymupdf.open(str(path)) as doc:
            for page in doc:
                if len(page.get_text().strip()) < min_chars_per_page:
                    return True
    except Exception:
        return False
    return False


# --------------------------------------------------------------------------- #
# 单文件加载
# --------------------------------------------------------------------------- #
def load_pdf(
    path: Path,
    backend: str = "auto",
    *,
    ocr: str = "never",
    ocr_dpi: int = 150,
    on_progress: Optional[Callable[[int, int, str], None]] = None,
) -> LoadResult:
    """加载 PDF。backend="auto" 时按优先级选用第一个可用后端。

    Args:
        ocr: OCR 模式，取 ``never``（默认，行为不变）/ ``auto``（逐页判断，
            只对图片型页面做 OCR）/ ``always``（全部页面）。
        ocr_dpi: OCR 渲染 DPI。150 实测可用；提高到 300 更准但耗时约 4 倍。
        on_progress: 进度回调 ``(已完成页, 总页数, 说明)``，用于前端进度条。
    """
    start = time.perf_counter()
    order = DEFAULT_PDF_BACKEND_ORDER if backend == "auto" else (backend,)
    errors: List[str] = []

    for name in order:
        cfg = PDF_BACKENDS.get(name)
        if cfg is None:
            errors.append(f"{name}: 未知后端")
            continue
        module = cfg["module"]
        if name == "pypdf" and not (_module_available("pypdf") or _module_available("PyPDF2")):
            errors.append("pypdf/PyPDF2: 未安装")
            continue
        if name != "pypdf" and not _module_available(module):
            errors.append(f"{name}: 未安装（pip install {module}）")
            continue
        try:
            extract = _resolve_pypdf_extract() if name == "pypdf" else cfg["extract"]
            pages, notes = extract(path)
            page_pairs = [(p.page, p.text) for p in pages]
            ocr_stats: Dict[str, Any] = {}

            # ---- 图片型页面补 OCR ----
            # 注意：仅当"文本为空"或"启用 auto 且检测到图片型页面"时才启动 OCR，
            # 避免对正常 PDF 做多余的逐页渲染（3 秒/页）。
            if ocr != "never":
                has_text = any(t.strip() for _, t in page_pairs)
                should_ocr = ocr == "always" or not has_text or _detect_needs_ocr(path)
                if should_ocr:
                    page_pairs, ocr_notes, ocr_stats = _ocr_pdf_pages(
                        path, page_pairs, mode=ocr, dpi=ocr_dpi,
                        on_progress=on_progress,
                    )
                    notes = list(notes) + ocr_notes
                    # 按页码排序，保证拼接顺序与阅读顺序一致
                    page_pairs.sort(key=lambda item: item[0])

            text = "\n\n".join(
                _with_page_marker(t, page) for page, t in page_pairs if t.strip()
            )
            text = normalize_text(text)
            if not text.strip():
                errors.append(f"{name}: 解析结果为空"
                              + ("（如需处理扫描件/图片型 PDF，请启用 ocr='auto'）"
                                 if ocr == "never" else "（OCR 也未识别出文本）"))
                continue
            metadata: Dict[str, Any] = {
                "title": path.stem, "pages": len(pages), "backend": name,
            }
            if ocr_stats.get("pages_ocr"):
                metadata["ocr_pages"] = ocr_stats["pages_ocr"]
                metadata["ocr_engine"] = ocr_stats.get("engine")
            document = Document.create(text=text, source=str(path), **metadata)
            return LoadResult(
                source=str(path),
                ok=True,
                document=document,
                backend=name,
                elapsed_ms=(time.perf_counter() - start) * 1000,
                pages=len(pages),
                notes=notes,
            )
        except Exception as exc:
            errors.append(f"{name}: {type(exc).__name__}: {exc}")

    return LoadResult(
        source=str(path),
        ok=False,
        error=" | ".join(errors) or "无可用 PDF 后端",
        elapsed_ms=(time.perf_counter() - start) * 1000,
    )


#: 页码标记：为引用溯源保留页码信息，切分时会被解析回 page 字段
PAGE_MARKER = "\n<<<PAGE:{page}>>>\n"
_PAGE_MARKER_RE = re.compile(r"<<<PAGE:(\d+)>>>")


def _with_page_marker(text: str, page: int) -> str:
    return f"{PAGE_MARKER.format(page=page).strip()}\n{text.strip()}"


def split_page_markers(text: str) -> List[Tuple[int, str]]:
    """把带页码标记的全文拆成 (页码, 文本) 列表。"""
    parts = _PAGE_MARKER_RE.split(text)
    # re.split 带捕获组：['前言', '1', '正文1', '2', '正文2', ...]
    if len(parts) == 1:
        return [(0, text)]
    result: List[Tuple[int, str]] = []
    head = parts[0].strip()
    if head:
        result.append((0, head))
    for i in range(1, len(parts) - 1, 2):
        page = int(parts[i])
        body = parts[i + 1].strip()
        if body:
            result.append((page, body))
    return result


def strip_page_markers(text: str) -> str:
    return _PAGE_MARKER_RE.sub("\n", text)


def load_docx(path: Path) -> LoadResult:
    """加载 Word 文档（python-docx），同时提取表格内容。"""
    start = time.perf_counter()
    if not _module_available("docx"):
        return LoadResult(source=str(path), ok=False, error="python-docx 未安装")
    try:
        import docx

        document = docx.Document(str(path))
        blocks: List[str] = [p.text for p in document.paragraphs if p.text.strip()]
        table_count = 0
        for table in document.tables:
            table_count += 1
            rows = ["\t".join(cell.text.strip() for cell in row.cells) for row in table.rows]
            blocks.append("[表格]\n" + "\n".join(rows))
        text = normalize_text("\n\n".join(blocks))
        notes = [f"提取 {table_count} 个表格"] if table_count else []
        return LoadResult(
            source=str(path),
            ok=True,
            document=Document.create(text=text, source=str(path), title=path.stem,
                                     backend="python-docx"),
            backend="python-docx",
            elapsed_ms=(time.perf_counter() - start) * 1000,
            notes=notes,
        )
    except Exception as exc:
        return LoadResult(source=str(path), ok=False, error=f"{type(exc).__name__}: {exc}",
                          elapsed_ms=(time.perf_counter() - start) * 1000)


def load_text(path: Path) -> LoadResult:
    """加载 TXT / Markdown 等纯文本（自动尝试多种编码）。"""
    start = time.perf_counter()
    for encoding in ("utf-8", "utf-8-sig", "gb18030", "gbk", "latin-1"):
        try:
            text = path.read_text(encoding=encoding)
            break
        except UnicodeDecodeError:
            continue
        except Exception as exc:
            return LoadResult(source=str(path), ok=False, error=f"{type(exc).__name__}: {exc}",
                              elapsed_ms=(time.perf_counter() - start) * 1000)
    else:
        return LoadResult(source=str(path), ok=False, error="无法识别文件编码",
                          elapsed_ms=(time.perf_counter() - start) * 1000)

    is_markdown = path.suffix.lower() in {".md", ".markdown"}
    text = normalize_text(text)
    notes = ["按 Markdown 处理"] if is_markdown else [f"编码 {encoding}"]
    return LoadResult(
        source=str(path),
        ok=True,
        document=Document.create(text=text, source=str(path), title=path.stem,
                                 backend="markdown" if is_markdown else "text"),
        backend="markdown" if is_markdown else "text",
        elapsed_ms=(time.perf_counter() - start) * 1000,
        notes=notes,
    )


def load_file(
    path: str | Path,
    *,
    pdf_backend: str = "auto",
    ocr: str = "never",
    ocr_dpi: int = 150,
    on_progress: Optional[Callable[[int, int, str], None]] = None,
) -> LoadResult:
    """按扩展名分派到对应加载器。未知类型返回失败结果而非抛异常。

    Args:
        ocr: 仅对 PDF 生效，取 ``never``（默认）/ ``auto`` / ``always``。
    """
    p = Path(path)
    if not p.exists():
        return LoadResult(source=str(p), ok=False, error="文件不存在")
    if not p.is_file():
        return LoadResult(source=str(p), ok=False, error="不是文件")

    suffix = p.suffix.lower()
    if suffix == ".pdf":
        return load_pdf(p, backend=pdf_backend, ocr=ocr, ocr_dpi=ocr_dpi,
                        on_progress=on_progress)
    if suffix in {".docx", ".doc"}:
        if suffix == ".doc":
            return LoadResult(source=str(p), ok=False,
                              error="旧版 .doc 不受支持，请先另存为 .docx")
        return load_docx(p)
    if suffix in {".txt", ".md", ".markdown", ".text"}:
        return load_text(p)
    return LoadResult(source=str(p), ok=False, error=f"不支持的文件类型 {suffix}")


# --------------------------------------------------------------------------- #
# 批量导入与状态追踪
# --------------------------------------------------------------------------- #
def discover_files(
    paths: Iterable[str | Path],
    *,
    recursive: bool = True,
    suffixes: Optional[set] = None,
) -> List[Path]:
    """展开目录，收集待导入文件（自动去重、按路径排序）。"""
    allowed = suffixes or SUPPORTED_SUFFIXES
    found: List[Path] = []
    for raw in paths:
        p = Path(raw)
        if p.is_dir():
            it = p.rglob("*") if recursive else p.glob("*")
            found.extend(f for f in it if f.is_file() and f.suffix.lower() in allowed)
        elif p.is_file():
            found.append(p)
    return sorted(set(found))


def load_batch(
    paths: Iterable[str | Path],
    *,
    pdf_backend: str = "auto",
    ocr: str = "never",
    ocr_dpi: int = 150,
    max_retries: int = 1,
    on_progress: Optional[Callable[[int, int, LoadResult], None]] = None,
    on_page_progress: Optional[Callable[[int, int, str], None]] = None,
    skip_duplicates: bool = True,
) -> BatchReport:
    """批量加载目录/文件，带失败重试与进度回调。

    Args:
        paths: 文件或目录列表。
        pdf_backend: PDF 解析后端（对比实验时指定）。
        ocr: PDF 的 OCR 模式：``never``（默认）/ ``auto``（逐页判断，推荐）/
            ``always``。对图片型 PDF（幻灯片导出、扫描件）必须启用才能提取内容。
        ocr_dpi: OCR 渲染 DPI，默认 150。
        max_retries: 单个文件失败后的重试次数（对应"失败重试机制"）。
        on_progress: 回调 (已完成文件数, 总文件数, 本次结果)，供前端渲染进度条。
        on_page_progress: 回调 (已完成页, 总页数, 说明)，OCR 逐页进度。
        skip_duplicates: 相同来源路径只加载一次。
    """
    start = time.perf_counter()
    files = discover_files(paths)
    report = BatchReport(total=len(files))
    seen_sources: set = set()

    for i, path in enumerate(files, start=1):
        key = str(path).lower()
        if skip_duplicates and key in seen_sources:
            report.skipped += 1
            result = LoadResult(source=str(path), ok=False, error="重复文件，已跳过")
            report.results.append(result)
            if on_progress:
                on_progress(i, len(files), result)
            continue
        seen_sources.add(key)

        result = load_file(path, pdf_backend=pdf_backend, ocr=ocr, ocr_dpi=ocr_dpi,
                           on_progress=on_page_progress)
        attempt = 0
        while not result.ok and attempt < max_retries:
            attempt += 1
            time.sleep(0.2 * attempt)                      # 轻微退避
            result = load_file(path, pdf_backend=pdf_backend, ocr=ocr, ocr_dpi=ocr_dpi,
                               on_progress=on_page_progress)
            if result.ok:
                result.notes.append(f"第 {attempt} 次重试成功")

        if result.ok:
            report.succeeded += 1
        else:
            report.failed += 1
        report.results.append(result)
        if on_progress:
            on_progress(i, len(files), result)

    report.elapsed_ms = (time.perf_counter() - start) * 1000
    return report


def compare_pdf_backends(path: str | Path, backends: Optional[Sequence[str]] = None) -> List[LoadResult]:
    """同一 PDF 用各后端解析，供 5.1.1 的"对比三种方案"实验。

    返回每个后端的结果（含耗时、字符数、备注），可直接生成对比表格。
    """
    names = list(backends or DEFAULT_PDF_BACKEND_ORDER)
    results: List[LoadResult] = []
    for name in names:
        results.append(load_pdf(Path(path), backend=name))
    return results
