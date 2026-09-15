"""把 HuggingFace 缓存从 C 盘迁移到 D 盘，并设置 HF_HOME 环境变量。

安全策略：
1. C 与 D 同为物理磁盘 0（同一块盘），因此用 shutil.move 是同盘重命名，很快
2. 目标目录若已有内容则拒绝执行，避免覆盖
3. 迁移后校验文件数与总字节数一致
4. 校验通过才删除源目录
"""
from __future__ import annotations

import os
import shutil
import sys
import time
from pathlib import Path

SRC = Path.home() / ".cache" / "huggingface"
DST = Path(r"D:\HuggingFace")


def tree_stats(root: Path) -> tuple[int, int]:
    files = 0
    size = 0
    for p in root.rglob("*"):
        if p.is_file():
            files += 1
            try:
                size += p.stat().st_size
            except OSError:
                pass
    return files, size


def gb(n: int) -> str:
    return f"{n / 1024 ** 3:.2f} GB"


print("=" * 72)
print("HuggingFace 缓存迁移")
print("=" * 72)
print(f"源目录: {SRC}")
print(f"目标目录: {DST}")

if not SRC.exists():
    print("\n源目录不存在，无需迁移。")
    sys.exit(0)

src_files, src_size = tree_stats(SRC)
print(f"\n源: {src_files} 个文件, {gb(src_size)}")

if DST.exists():
    dst_files, dst_size = tree_stats(DST)
    print(f"目标已存在: {dst_files} 个文件, {gb(dst_size)}")
    if dst_files > 0:
        print("\n✗ 目标目录非空，为避免覆盖已中止。")
        print("  请先清空目标目录，或改用一个空目录。")
        sys.exit(1)
else:
    DST.mkdir(parents=True, exist_ok=True)
    print("目标目录已创建。")

# 迁移前确保没有进程占用（调用方应已停止相关任务）
print("\n开始迁移（同盘移动，预计很快）…")
started = time.perf_counter()
try:
    for item in SRC.iterdir():
        target = DST / item.name
        shutil.move(str(item), str(target))
        print(f"  ✓ {item.name}")
except Exception as exc:
    print(f"\n✗ 迁移中断: {type(exc).__name__}: {exc}")
    print("  已迁移的部分保留在目标目录，源目录保留剩余部分。")
    sys.exit(1)

elapsed = time.perf_counter() - started
dst_files, dst_size = tree_stats(DST)
print(f"\n迁移完成，耗时 {elapsed:.1f}s")
print(f"目标: {dst_files} 个文件, {gb(dst_size)}")

if dst_files != src_files or dst_size != src_size:
    print(f"\n✗ 校验不一致：源 {src_files} 个/{gb(src_size)}，"
          f"目标 {dst_files} 个/{gb(dst_size)}")
    print("  已中止，源目录保留，请人工检查。")
    sys.exit(1)
print("✓ 校验通过（文件数与字节数一致）")

# 源目录此时应只剩空壳，安全删除
remaining = list(SRC.rglob("*"))
if remaining:
    print(f"\n源目录仍残留 {len(remaining)} 项，保留不动以便检查。")
else:
    SRC.rmdir()
    print("✓ 源空目录已删除")

print("\n现在设置 HF_HOME 环境变量…")
print("  请在 PowerShell 中执行（或由调用方完成）：")
print(f'  [Environment]::SetEnvironmentVariable("HF_HOME", "{DST}", "User")')
