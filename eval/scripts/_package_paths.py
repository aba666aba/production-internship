"""提交包路径定位（本文件由工作区工具统一生成，勿手改）。"""

from __future__ import annotations

from pathlib import Path

__all__ = ["code_root", "package_root", "relative_candidates", "find_existing"]


def _candidates(start: Path) -> list[Path]:
    """从 start 逐级向上，收集所有可能是"含 src/ 的目录"的路径。"""
    found: list[Path] = []
    for base in (start, *start.parents):
        found.extend((base, base / "code", base / "新建文件夹" / "code"))
    return found


def code_root(start: "Path | None" = None) -> "Path | None":
    """返回含 ``src/__init__.py`` 的目录；找不到返回 None。"""
    start = (start or Path(__file__).resolve().parent)
    for candidate in _candidates(start):
        if (candidate / "src" / "__init__.py").exists():
            return candidate
    for candidate in _candidates(start):
        if (candidate / ".git").is_dir():
            return candidate
    return None


def package_root(start: "Path | None" = None) -> "Path | None":
    """返回包根（含 ``pytest.ini`` 或 ``tests/`` 的那一级）。"""
    start = (start or Path(__file__).resolve().parent)
    for base in (start, *start.parents):
        if (base / "pytest.ini").exists() or (base / "tests").is_dir():
            return base
    root = code_root(start)
    return root.parent if root else None


def relative_candidates(*parts: str, start: "Path | None" = None) -> list[Path]:
    """返回 ``parts`` 在各候选基目录下的全部可能位置，按可能性排序。"""
    start = (start or Path(__file__).resolve().parent)
    bases = []
    for base in (package_root(start), code_root(start)):
        if base is not None:
            bases.append(base)
    for base in (start, *start.parents):
        bases.extend((base, base / "新建文件夹", base / "code", base / "新建文件夹" / "code"))
    seen: list[Path] = []
    for base in bases:
        candidate = base.joinpath(*parts)
        if candidate not in seen:
            seen.append(candidate)
    seen.append(start.joinpath(*parts))
    return seen


def find_existing(path: "Path | str") -> "Path | None":
    """把一个**未见得相对哪个基点**的路径解析成真实存在的路径。

    交付文档之间用包内相对路径互相引用（如 `eval/results/chart_x.png`），
    但文档与图可能不在同一层（报告在交付单元、图在代码仓库里）。这里依次尝试
    相对路径自身、包根、代码根，返回第一个存在的候选。
    """
    raw = Path(path)
    if raw.is_absolute():
        return raw if raw.exists() else None
    for candidate in relative_candidates(*raw.parts):
        if candidate.exists():
            return candidate
    return None
