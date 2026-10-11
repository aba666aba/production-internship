"""生成 data/raw/MANIFEST.md：语料清单 + SHA256 指纹 + 入库策略说明。

语料 PDF 不入库（公开仓库避免托管第三方版权材料），但必须能校验"同一批语料"，
所以把文件名、大小、SHA256 写进仓库，团队从共享盘取回后按指纹自查即可。
"""
from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# 提交包根 / 仓库根定位（提交包内源码在 code/ 下，脚本与测试在包根同级）
_HERE = Path(__file__).resolve().parent
PACKAGE, ROOT = _HERE.parent, None
for _candidate in (_HERE, *_HERE.parents):
    for _repo in (_candidate / 'code', _candidate):
        if (_repo / 'src' / '__init__.py').exists():
            PACKAGE, ROOT = _candidate, _repo
            break
    if ROOT is not None:
        break
if ROOT is None:                       # 兜底：避免把盘符根当成仓库
    PACKAGE, ROOT = _HERE.parent, _HERE.parent / 'code'
sys.path.insert(0, str(ROOT))
# 语料目录：提交包里 data/ 与 code/ 同级；旧布局下在仓库内
RAW = PACKAGE / "data" / "raw"
if not RAW.is_dir():
    RAW = ROOT / "data" / "raw"

# 与 eval/dataset/papers.md 的编号/来源一致，便于交叉对照
META = {
    "chap1-绪论.pdf": ("1", "绪论（人工智能、机器学习、深度学习）", "翟肇裕（南农大课件）", "课件"),
    "chap2-机器学习概述.pdf": ("2", "机器学习概述（线性回归、经验/结构风险、MLE/MAP）", "翟肇裕", "课件"),
    "chap3-线性模型.pdf": ("3", "线性模型（Logistic/Softmax/Perceptron/SVM）", "翟肇裕", "课件"),
    "chap4-前馈神经网络.pdf": ("4", "前馈神经网络（神经元、计算图、自动微分）", "翟肇裕", "课件"),
    "chap5-卷积神经网络.pdf": ("5", "卷积神经网络（感受野、局部连接、权重共享、汇聚）", "翟肇裕", "课件"),
    "chap6-循环神经网络-MIT.pdf": ("6", "循环神经网络（参考 MIT 6.S191）", "翟肇裕", "课件"),
    "chap7-网络优化与正则化_.pdf": ("7", "网络优化与正则化（经验/期望/结构风险）", "翟肇裕", "课件"),
    "chap8-注意力机制与外部记忆.pdf": ("8", "注意力机制与外部记忆（软/硬注意力、记忆网络）", "翟肇裕", "课件"),
    "13.神经网络.pdf": ("9", "Introduction to neural networks（Perceptron/BP/SGD）", "黄君贤（CV Lecture 13）", "讲义"),
    "14.卷积神经网络.pdf": ("10", "Convolutional neural networks（ConvNet 训练）", "黄君贤（CV Lecture 14）", "讲义"),
    "神经网络和深度学习_教材.pdf": ("11", "神经网络与深度学习（全书）", "邱锡鹏（复旦大学）", "教材"),
    "深度学习在答案选择句意表示上的应用研究_张世西.pdf": (
        "12", "深度学习在答案选择句意表示上的应用研究", "张世西、丁祝祥（四川大学）", "论文"),
    "2023年发（修订）《南京农业大学关于本科生培养计划中社会实践学分认定及成绩评定实施细则 》的通知.pdf": (
        "13", "社会实践学分认定通知（课程管理类，无关文档）", "南京农业大学", "通知"),
    "南京农业大学2024年12月第二课堂学时申请操作说明及注意事项 (1).pdf": (
        "14", "第二课堂学时申请操作说明（课程管理类，无关文档）", "南京农业大学", "通知"),
    "南农大校报模板.pdf": ("15", "南农大校报模板（课程管理类，无关文档）", "南京农业大学", "模板"),
    "【正点原子】I.MX6U 虚拟机使用参考手册V1.3.pdf": (
        "16", "I.MX6U 虚拟机使用参考手册（无关文档）", "正点原子", "手册"),
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    pdfs = sorted(RAW.glob("*.pdf"))
    if not pdfs:
        print("data/raw 下没有 PDF，无法生成清单")
        return 1

    rows = []
    total = 0
    for p in pdfs:
        size = p.stat().st_size
        total += size
        num, title, source, kind = META.get(p.name, ("—", p.stem, "—", "—"))
        rows.append((int(num) if num.isdigit() else 99, num, title, source, kind,
                     p.name, size, sha256(p)))
    rows.sort()

    lines = [
        "# 语料清单与指纹（data/raw）",
        "",
        "> **本目录的 PDF 不入版本库** —— 它们是教材章节、课程课件与他人论文，属第三方版权材料，",
        "> 放在公开仓库有合规风险（此前曾入库 88.7 MB，已移除）。",
        "> 本文件替代它们入库，用于**校验语料同一性**：从团队共享盘取回语料后按 SHA256 自查。",
        "",
        "## 怎么用",
        "",
        "```powershell",
        "# 1. 从团队共享盘 / Gitee 全量镜像取回 16 个 PDF，放入 data/raw/",
        "# 2. 校验指纹（应全部一致）",
        "python -c \"from pathlib import Path; import hashlib; \\",
        "  print(hashlib.sha256(Path('data/raw/chap1-绪论.pdf').read_bytes()).hexdigest())\"",
        "# 3. 重建索引",
        "python scripts/build_index.py --rebuild",
        "```",
        "",
        "## 清单（16 篇，与 `eval/dataset/papers.md` 编号一一对应）",
        "",
        "| # | 标题 | 作者 / 来源 | 类型 | 本地文件名 | 大小 | SHA256 |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for _, num, title, source, kind, name, size, digest in rows:
        lines.append(f"| {num} | {title} | {source} | {kind} | `{name}` | "
                     f"{size / 1048576:.2f} MB | `{digest[:16]}…` |")

    lines += [
        "",
        f"**合计：{len(rows)} 篇，{total / 1048576:.1f} MB。**",
        "",
        "## 完整 SHA256（复制校验用）",
        "",
        "```text",
    ]
    for _, num, _, _, _, name, size, digest in rows:
        lines.append(f"{digest}  {size:>10d}  {name}")
    lines += [
        "```",
        "",
        "## 为什么这 4 篇无关文档也要保留",
        "",
        "全部 15 篇均为「深度学习在图像目标检测与识别中的应用」方向的 CNKI 期刊论文，",
        "研究方向统一；语料换版后本清单与 `eval/dataset/papers.md` 一一对应，",
        "按上面的 SHA256 校验即可确认取回的是同一批语料。",
        "",
    ]

    out = RAW / "MANIFEST.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"已写入 {out}")
    print(f"语料 {len(rows)} 篇，合计 {total / 1048576:.1f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
