# -*- coding: utf-8 -*-
"""交付包整理：把"交付物之外"的东西统一移入 other/。

分类原则（交付给老师只看根目录）：
- **交付物本体（留在根目录）**：5 项交付物 + 其直接引用物
  （架构图、3 张界面截图、交付物与提交清单、代码仓库目录、脚本/测试/评测/部署/数据）
- **other/（交付物之外）**：环境工具与临时脚本、老师给的任务书与模板、
  临时过程文档、各类缓存目录、过程记录

用法：python scripts/tidy_package.py [--write]
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

PKG = Path(__file__).resolve().parent.parent
OTHER = PKG / "other"

#: 保留在根目录的条目（交付物本体与直接引用物）
KEEP_ROOT = {
    "code", "data", "deploy", "eval", "scripts", "tests",          # 代码、评测、部署、数据
    "文档", "系统评测报告.md", "技术设计文档.md", "用户使用手册.md", "演示PPT.pptx",
    "交付物与提交清单.md", "架构图.png", "架构图.svg",             # 交付物本体
    "01-主界面三栏.png", "02-文档管理与系统状态.png", "03-对话与推理轨迹树.png",
    "pytest.ini", "requirements.txt", "other", "README.md",
}

#: 归入 other/ 的分类
GROUPS = {
    "环境工具与临时脚本": [],      # _tmp_*、云端同步与 SSH 工具
    "教师任务书与模板": [],        # 老师给的 docx/pdf 模板
    "临时过程文档": [],            # 过程记录、待填表
    "缓存与运行产物": [],          # pytest 缓存、临时目录
}


def classify(name: str) -> str | None:
    """返回该条目应归入的 other/ 子目录；None 表示留在根目录。"""
    if name in KEEP_ROOT or name.startswith("."):
        return None
    if name.startswith("_tmp_") or name.startswith("_ssh_") or name.startswith("_实际完成情况"):
        if name.endswith((".docx", ".pdf")):
            return None
        if "实际完成情况" in name:
            return "临时过程文档"
        return "环境工具与临时脚本"
    if name.startswith("~$"):
        return "缓存与运行产物"
    if name.startswith(".pytest_") or name in {".pytest_cache"}:
        return "缓存与运行产物"
    if "课程实践" in name or "交付模板" in name:
        return "教师任务书与模板"
    if name.endswith((".txt", ".jsonl", ".log")):
        return "临时过程文档"
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description="整理交付包：非交付物移入 other/")
    parser.add_argument("--write", action="store_true", help="真正执行移动")
    args = parser.parse_args()

    plan: dict[str, list[Path]] = {group: [] for group in GROUPS}
    keep: list[str] = []
    for entry in sorted(PKG.iterdir()):
        group = classify(entry.name)
        if group is None:
            keep.append(entry.name + ("/" if entry.is_dir() else ""))
        else:
            plan[group].append(entry)

    print("=== 保留在根目录（交付物本体与直接引用物）===")
    for name in keep:
        print(f"  {name}")
    print()
    total = 0
    for group, entries in plan.items():
        if not entries:
            continue
        print(f"=== other/{group}（{len(entries)} 项）===")
        for entry in entries:
            print(f"  {entry.name}")
            total += 1
        print()
    print(f"共 {total} 项将移入 other/")

    if not args.write:
        print("\n（预览模式；加 --write 执行）")
        return 0

    for group, entries in plan.items():
        target = OTHER / group
        target.mkdir(parents=True, exist_ok=True)
        for entry in entries:
            shutil.move(str(entry), str(target / entry.name))
    print(f"\n已整理完成：{OTHER}")

    # 写一份 other 的说明文件
    readme = OTHER / "说明.md"
    readme.write_text(
        "# other/ —— 交付物之外的文件\n\n"
        "本目录收集**不属于交付物本体**的文件，便于老师只关注根目录的交付物。\n\n"
        "| 子目录 | 内容 | 说明 |\n| --- | --- | --- |\n"
        "| `环境工具与临时脚本/` | `_tmp_*.py` / `_tmp_*.sh`、云端 SSH 与同步工具 | "
        "开发与云端实验期间使用的临时脚本，**不参与交付验收**，保留仅供复现云端实验流程 |\n"
        "| `教师任务书与模板/` | 课程任务书、项目交付模板 | 老师提供的原始材料，非我方产出 |\n"
        "| `临时过程文档/` | 过程记录（如实际完成情况一览、填写草稿） | "
        "团队内部使用的过程性材料，**不随交付包提交** |\n"
        "| `缓存与运行产物/` | pytest 缓存、Word 临时文件等 | 运行副产物，可随时删除 |\n\n"
        "> 交付物本体（5 项）与其直接引用物（架构图、界面截图）保留在包根目录，\n"
        "> 清单见根目录的 `交付物与提交清单.md`。\n",
        encoding="utf-8",
    )
    print(f"已生成说明：{readme}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
