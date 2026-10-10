"""校验文档完整性：内部链接是否有效、是否有残留占位符、文档间引用是否一致。"""
import re
import sys
from pathlib import Path

# 本脚本会打印 ✓ 等非 GBK 字符。Windows 下若通过管道被父进程捕获，
# 子进程 stdout 编码会退化为控制台代码页（cp936），这些字符无法编码会直接
# 抛 UnicodeEncodeError 让脚本"成功跑到最后却以非 0 退出"（verify_all 里
# 表现为一项莫名其妙失败）。这里显式切到 UTF-8，无法编码的字符降级为替代符。
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")   # type: ignore[union-attr]
    except (AttributeError, OSError):
        pass

ROOT = Path(__file__).resolve().parent.parent
DOCS = [
    ROOT / "README.md",
    ROOT / "docs" / "开发交接指南.md",
    ROOT / "docs" / "项目方案.md",
    ROOT / "docs" / "技术设计文档.md",
    ROOT / "docs" / "系统评测报告.md",
    ROOT / "docs" / "用户使用手册.md",
    ROOT / "docs" / "演示PPT" / "README.md",
    ROOT / "tests" / "README.md",
    ROOT / "eval" / "README.md",
    ROOT / "src" / "README.md",
    ROOT / "src" / "agent" / "README.md",
    ROOT / "src" / "tools" / "README.md",
    ROOT / "src" / "frontend" / "README.md",
    ROOT / "src" / "observability" / "README.md",
    ROOT / "src" / "ingestion" / "README.md",
    ROOT / "src" / "retrieval" / "README.md",
    ROOT / "src" / "generation" / "README.md",
    ROOT / "deploy" / "README.md",
    ROOT / "data" / "README.md",
]

LINK_RE = re.compile(r"\[([^\]]+)\]\(([^)#]+?)(?:#[^)]*)?\)")
PLACEHOLDERS = ["待填写", "TODO", "FIXME", "待补充", "XXX", "……待"]

print("=" * 78)
print("文档完整性校验")
print("=" * 78)

broken = []
placeholders = []
missing_files = []

for doc in DOCS:
    if not doc.exists():
        missing_files.append(doc)
        continue
    text = doc.read_text(encoding="utf-8")

    # 1) 内部链接
    for label, target in LINK_RE.findall(text):
        if target.startswith(("http://", "https://", "mailto:")):
            continue
        resolved = (doc.parent / target).resolve()
        if not resolved.exists():
            broken.append((doc.relative_to(ROOT), label, target))

    # 2) 占位符（只看未完成标记，不看正常说明）
    for i, line in enumerate(text.splitlines(), 1):
        stripped = line.strip()
        for ph in PLACEHOLDERS:
            if ph in stripped:
                # "待补填数据"这类正常说明排除在外
                if "待补充：" in stripped and "说明" in stripped:
                    continue
                placeholders.append((doc.relative_to(ROOT), i, stripped[:80]))
                break

print(f"\n检查了 {len(DOCS) - len(missing_files)} 个文档\n")

if missing_files:
    print(f"❌ 缺失的文档（{len(missing_files)} 个）:")
    for f in missing_files:
        print(f"   {f.relative_to(ROOT)}")
else:
    print("✓ 所有预期文档都存在")

print()
if broken:
    print(f"❌ 失效的内部链接（{len(broken)} 处）:")
    for doc, label, target in broken:
        print(f"   {doc}: [{label}]({target})")
else:
    print("✓ 所有内部链接有效")

print()
if placeholders:
    print(f"⚠️  残留占位符（{len(placeholders)} 处）:")
    for doc, line, content in placeholders:
        print(f"   {doc}:{line}  {content}")
else:
    print("✓ 无残留占位符")

# 3) 角色一致性
print()
print("=" * 78)
print("角色一致性")
print("=" * 78)
NAMES = {"李俊贤": "Backend", "王子璇": "Agent Dev", "刘丁夺": "Frontend"}
for doc in DOCS:
    if not doc.exists():
        continue
    text = doc.read_text(encoding="utf-8")
    hits = {n: text.count(n) for n in NAMES if n in text}
    if hits:
        print(f"  {doc.relative_to(ROOT)!s:<42} {hits}")

# 4) 关键数字一致性
print()
print("=" * 78)
print("关键数字抽查（测试数量 / 角色人数）")
print("=" * 78)
for doc in DOCS:
    if not doc.exists():
        continue
    text = doc.read_text(encoding="utf-8")
    for pattern, label in [(r"(\d+) 项通过", "测试通过数"),
                           (r"(\d+) 项测试", "测试项数"),
                           (r"(\d+) 人小组", "小组人数"),
                           (r"(\d+) 人一组", "小组人数")]:
        for m in re.finditer(pattern, text):
            print(f"  {doc.relative_to(ROOT)!s:<42} {label}: {m.group(0)}")

print()
print("=" * 78)
ok = not broken and not missing_files
print("结论：" + ("文档完整性校验通过 ✓" if ok else "存在问题，见上"))
print("=" * 78)
sys.exit(0 if ok else 1)
