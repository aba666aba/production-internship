"""生成 data/raw/MANIFEST.md：语料清单 + SHA256 指纹 + 入库策略说明。

语料 PDF 不入库（公开仓库避免托管第三方版权材料），但必须能校验"同一批语料"，
所以把文件名、大小、SHA256 写进仓库，团队从共享盘取回后按指纹自查即可。

用法::

    python scripts/make_corpus_manifest.py      # 扫描 data/raw 并写入 MANIFEST.md

说明：条目按 `data/raw/` 下实际存在的 PDF 生成，因此**换语料后重跑即可**；
`CORPUS` 只是给这 15 篇补上标题/作者/类型，让清单可读 —— 未登记的 PDF 会以
文件名兜底（不会漏项，也不会静默生成错表）。
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

#: 仓库根定位：向上找到含 src/ 的目录（code/ 可以放包根，也可以放在包内子目录）
_HERE = Path(__file__).resolve().parent
ROOT = next(
    (candidate for base in (_HERE, *_HERE.parents)
     for candidate in (base, base / "code", base / "新建文件夹" / "code")
     if (candidate / "src" / "__init__.py").exists()),
    _HERE.parent,
)
sys.path.insert(0, str(ROOT))

#: 语料目录：优先仓库内的 data/raw，其次仓库同级的 data/raw
RAW = ROOT / "data" / "raw"
if not RAW.is_dir():
    RAW = ROOT.parent / "data" / "raw"

#: 语料元信息（编号、标题、作者、类型）——与 eval/dataset/papers.md 的清单一一对应。
#: 键是 data/raw 下的实际文件名。
CORPUS: dict[str, tuple[str, str, str, str]] = {
    "基于深度学习的水果多目标跟踪算法综述_涂淑琴.pdf": (
        "1", "基于深度学习的水果多目标跟踪算法综述", "涂淑琴,张琦,毛亮,郭云峰", "综述"),
    "融合可见光与热红外图像的无人机早期森林火灾深度学习检测_杨靛青.pdf": (
        "2", "融合可见光与热红外图像的无人机早期森林火灾深度学习检测", "杨靛青,吴俊杰", "研究论文"),
    "基于RGB图像和深度学习的小麦三种叶部病害检测_陈俊楠.pdf": (
        "3", "基于RGB图像和深度学习的小麦三种叶部病害检测", "陈俊楠,王海光", "研究论文"),
    "红外热成像无损检测的深度学习方法：综述与展望_魏家钊.pdf": (
        "4", "红外热成像无损检测的深度学习方法：综述与展望", "魏家钊,张凯,江海军,沈中华", "综述"),
    "基于双目相机和深度学习的电驱动自走悬臂式仿形采茶机设计与试验_张硕.pdf": (
        "5", "基于双目相机和深度学习的电驱动自走悬臂式仿形采茶机设计与试验",
        "张硕,王述杰,周星野,秦名扬,陈雨,靳红玲", "研究论文"),
    "Pipe-YOLO：基于深度学习的管道缺陷检测方法研究0F_王芳.pdf": (
        "6", "Pipe-YOLO：基于深度学习的管道缺陷检测方法研究", "王芳,卫亦扬", "研究论文"),
    "基于深度学习的番茄目标识别技术研究进展_谭荣英.pdf": (
        "7", "基于深度学习的番茄目标识别技术研究进展", "谭荣英,陈科,刁维芹", "综述"),
    "基于深度学习的暗弱光场遥感目标检测研究_张熠.pdf": (
        "8", "基于深度学习的暗弱光场遥感目标检测研究", "张熠,安美荣,霍奕伽,魏嘉豪,陈鹏云", "研究论文"),
    "基于深度学习的水工结构位移亚毫米级监测模型_朱涛.pdf": (
        "9", "基于深度学习的水工结构位移亚毫米级监测模型", "朱涛,陈波,孙浩文,何梦佳", "研究论文"),
    "基于改进YOLO的坚果计数方法_陈川羽.pdf": (
        "10", "基于改进YOLO的坚果计数方法", "陈川羽,马善农,周显恩,方江雄,卞泉辉", "研究论文"),
    "基于双频识别声呐和深度学习模型的鄱阳湖姑塘水域鱼类资源调查_沈蔚.pdf": (
        "11", "基于双频识别声呐和深度学习模型的鄱阳湖姑塘水域鱼类资源调查",
        "沈蔚,殷兆炜,孔赤平,许群,文嗣鑫,金浩天,龚小玲", "研究论文"),
    "基于深度学习的排水管道功能性缺陷量化研究_张金萍.pdf": (
        "12", "基于深度学习的排水管道功能性缺陷量化研究", "张金萍,倪睿,王尧,王斌,郑晨阳", "研究论文"),
    "基于深度学习的精细化车型分类与速度检测研究_徐慧智.pdf": (
        "13", "基于深度学习的精细化车型分类与速度检测研究", "徐慧智,李雁平", "研究论文"),
    "深度学习的坦克目标毁伤效果评估方法研究_陈稳超.pdf": (
        "14", "深度学习的坦克目标毁伤效果评估方法研究", "陈稳超,谢文", "研究论文"),
    "基于深度学习的声呐回波图像识别算法研究_张娜.pdf": (
        "15", "基于深度学习的声呐回波图像识别算法研究", "张娜,张佰顺,孙小飞", "研究论文"),
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if any(arg in {"-h", "--help"} for arg in argv):
        print(__doc__)
        return 0

    pdfs = sorted(RAW.glob("*.pdf"))
    if not pdfs:
        print(f"{RAW} 下没有 PDF，无法生成清单")
        return 1

    rows = []
    total = 0
    unregistered = []
    for path in pdfs:
        size = path.stat().st_size
        total += size
        number, title, author, kind = CORPUS.get(path.name, ("—", path.stem, "—", "—"))
        if path.name not in CORPUS:
            unregistered.append(path.name)
        rows.append((int(number) if number.isdigit() else 99, number, title, author, kind,
                     path.name, size, sha256(path)))
    rows.sort()

    lines = [
        "# 语料清单与指纹（data/raw）",
        "",
        "> **本目录的 PDF 不入版本库** —— 它们均为 CNKI 公开出版的期刊论文，属第三方版权材料，",
        "> 放在公开仓库有合规风险（此前曾入库 88.7 MB，已移除）。",
        "> 本文件替代它们入库，用于**校验语料同一性**：从团队共享盘取回语料后按 SHA256 自查。",
        "",
        "## 怎么用",
        "",
        "```powershell",
        f"# 1. 从团队共享盘取回 {len(rows)} 个 PDF，放入 data/raw/",
        "# 2. 校验指纹（应全部一致）",
        "python -c \"from pathlib import Path; import hashlib; \\",
        '  print(hashlib.sha256(Path(\'data/raw/基于改进YOLO的坚果计数方法_陈川羽.pdf\').read_bytes()).hexdigest())"',
        "# 3. 重建索引",
        "python scripts/build_index.py --rebuild",
        "```",
        "",
        f"## 清单（{len(rows)} 篇，与 `eval/dataset/papers.md` 编号一一对应）",
        "",
        "| # | 标题 | 作者 | 类型 | 本地文件名 | 大小 | SHA256 |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for _, number, title, author, kind, name, size, digest in rows:
        lines.append(f"| {number} | {title} | {author} | {kind} | `{name}` | "
                     f"{size / 1048576:.2f} MB | `{digest[:16]}…` |")

    lines += [
        "",
        f"**合计：{len(rows)} 篇，{total / 1048576:.1f} MB。**",
        "",
        "## 完整 SHA256（复制校验用）",
        "",
        "```text",
    ]
    for _, _, _, _, _, name, size, digest in rows:
        lines.append(f"{digest}  {size:>10d}  {name}")
    lines += [
        "```",
        "",
        "## 语料与评测集的关系",
        "",
        f"全部 {len(rows)} 篇均为「深度学习在图像目标检测与识别中的应用」方向的期刊论文，"
        "研究方向统一；",
        "清单与 `eval/dataset/papers.md` 逐一对应，评测集 `eval/dataset/qa_pairs.jsonl` 的",
        "每条问答都以这里的文件名标注来源。按上面的 SHA256 校验即可确认取回的是同一批语料。",
        "",
    ]
    if unregistered:
        lines += [
            "> ⚠️ 以下文件未登记在 `CORPUS` 中，标题/作者/类型以文件名兜底，"
            "请在脚本里补充元信息：",
            "",
        ]
        lines += [f"> - `{name}`" for name in unregistered]
        lines.append("")

    out = RAW / "MANIFEST.md"
    out.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    print(f"已写入 {out}")
    print(f"语料 {len(rows)} 篇，合计 {total / 1048576:.1f} MB")
    if unregistered:
        print(f"⚠ 未登记元信息的文件 {len(unregistered)} 个：{unregistered}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
