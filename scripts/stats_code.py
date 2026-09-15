"""统计项目代码量（按目录分类，区分代码/测试/文档/脚本）。"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(".")

CATEGORIES = [
    ("核心代码 src/", ["src/**/*.py"]),
    ("测试 tests/", ["tests/**/*.py"]),
    ("脚本 scripts/", ["scripts/**/*.py"]),
    ("评测 eval/", ["eval/**/*.py"]),
    ("文档 docs/", ["docs/**/*.md"]),
    ("模块说明 README", ["README.md", "src/**/README.md", "tests/README.md",
                      "eval/README.md", "deploy/README.md", "data/**/README.md"]),
    ("评测报告", ["eval/results/*.md"]),
    ("配置", ["*.ini", "*.txt", "*.yml", "*.yaml", "*.toml", "deploy/*",
            ".gitignore", ".gitattributes", ".env.example"]),
]


def count_lines(path: Path) -> tuple[int, int]:
    """返回 (总行数, 非空行数)。"""
    try:
        text = path.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return 0, 0
    lines = text.splitlines()
    nonblank = [ln for ln in lines if ln.strip()]
    return len(lines), len(nonblank)


print("=" * 78)
print("项目代码量统计")
print("=" * 78)
print(f"\n{'类别':<22}{'文件数':>8}{'总行数':>10}{'非空行':>10}")
print("-" * 78)

grand_total = 0
grand_files = 0
grand_nonblank = 0
detail: dict[str, list] = {}

for label, patterns in CATEGORIES:
    files: set[Path] = set()
    for pattern in patterns:
        if "*" in pattern or "?" in pattern:
            files.update(p for p in ROOT.glob(pattern) if p.is_file())
        else:
            p = ROOT / pattern
            if p.is_file():
                files.add(p)
    files = {f for f in files if ".git" not in f.parts and "_work" not in f.parts
             and "__pycache__" not in f.parts and ".pytest_tmp" not in f.parts}

    total = nonblank = 0
    for f in sorted(files):
        t, n = count_lines(f)
        total += t
        nonblank += n
    detail[label] = sorted(files)
    grand_total += total
    grand_files += len(files)
    grand_nonblank += nonblank
    print(f"{label:<22}{len(files):>8}{total:>10}{nonblank:>10}")

print("-" * 78)
print(f"{'合计':<22}{grand_files:>8}{grand_total:>10}{grand_nonblank:>10}")

# ---- 核心代码细分 ----
print("\n" + "=" * 78)
print("核心代码 src/ 细分")
print("=" * 78)
print(f"\n{'文件':<44}{'行数':>8}{'非空':>8}")
print("-" * 62)
src_files = sorted((ROOT / "src").rglob("*.py"))
src_total = 0
for f in src_files:
    t, n = count_lines(f)
    src_total += t
    print(f"{str(f.relative_to(ROOT)):<44}{t:>8}{n:>8}")
print("-" * 62)
print(f"{'src/ 合计':<44}{src_total:>8}")

# ---- 按模块汇总 ----
print("\n" + "=" * 78)
print("按模块汇总（含测试与说明文档）")
print("=" * 78)
MODULES = {
    "模块一 检索层": ["src/ingestion/", "src/retrieval/"],
    "模块二 生成层": ["src/generation/"],
    "模块三 Agent层": ["src/agent/", "src/tools/"],
    "模块四 前端层": ["src/frontend/", "src/observability/"],
    "模块五 评测": ["eval/", "tests/"],
    "公共（模型/配置/工具）": ["src/models.py", "src/config.py", "src/text_utils.py", "src/__init__.py"],
}
print(f"\n{'模块':<26}{'文件':>6}{'行数':>9}  说明")
print("-" * 78)
for label, prefixes in MODULES.items():
    files = []
    for prefix in prefixes:
        p = ROOT / prefix
        if p.is_dir():
            files.extend(f for f in p.rglob("*") if f.is_file()
                         and f.suffix in (".py", ".md")
                         and "__pycache__" not in f.parts)
        elif p.is_file():
            files.append(p)
    total = sum(count_lines(f)[0] for f in files)
    print(f"{label:<26}{len(files):>6}{total:>9}")

# 统计 TODO 数量（体现完成度）
print("\n" + "=" * 78)
print("完成度指标")
print("=" * 78)
todo = 0
todo_files = []
for pattern in ("src/**/*.py", "scripts/**/*.py", "eval/**/*.py", "tests/**/*.py"):
    for f in ROOT.glob(pattern):
        if "__pycache__" in f.parts:
            continue
        text = f.read_text(encoding="utf-8", errors="ignore")
        n = text.count("TODO") + text.count("FIXME") + text.count("待实现")
        if n:
            todo += n
            todo_files.append((f, n))
print(f"  TODO/FIXME/待实现 标记: {todo} 处")
for f, n in sorted(todo_files, key=lambda x: -x[1])[:8]:
    print(f"    {f} ({n})")

# 函数与类的数量
import re
funcs = classes = 0
for f in src_files:
    text = f.read_text(encoding="utf-8", errors="ignore")
    funcs += len(re.findall(r"^\s*def \w+", text, re.M))
    classes += len(re.findall(r"^class \w+", text, re.M))
print(f"\n  src/ 中函数定义: {funcs} 个")
print(f"  src/ 中类定义:   {classes} 个")
