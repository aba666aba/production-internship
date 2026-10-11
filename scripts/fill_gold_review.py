# -*- coding: utf-8 -*-
"""把 gold_review.md 里标 ★ 的候选块编号回填进 gold_review.jsonl 的 pick 字段。

背景：`scripts/make_gold_review.py` 生成复核工作表时，★ 标记的是"关键词命中块"
（比随机对照/纯检索命中更可能是答案）。人工只复核了这些标星块、确认可用，
因此本脚本把每题的标星编号直接写入 pick，供 `scripts/apply_gold_review.py` 写回评测集。

用法::

    python scripts/fill_gold_review.py            # 预览
    python scripts/fill_gold_review.py --write    # 写回 gold_review.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path

_HERE = Path(__file__).resolve().parent
PACKAGE = _HERE.parent
for _candidate in (_HERE, *_HERE.parents):
    if (_candidate / "code" / "src" / "__init__.py").exists() or \
       (_candidate / "src" / "__init__.py").exists():
        PACKAGE = _candidate
        break

MD = PACKAGE / "eval" / "results" / "gold_review.md"
JSONL = PACKAGE / "eval" / "results" / "gold_review.jsonl"

#: 题目标题行，如 "## Q001 · [factual] …"
QUESTION_RE = re.compile(r"^##\s+(Q\d+)\s")
#: 候选块行，如 "★ **1.** `chunkid` ｜ 文件名 第 2 页"
CANDIDATE_RE = re.compile(r"^(★?)\s*\*\*(\d+)\.\*\*\s*`([0-9a-f]{8,})`")


def parse_markdown(path: Path) -> dict[str, list[int]]:
    """解析工作表，返回 {题号: [标星候选编号]}。"""
    starred: dict[str, list[int]] = {}
    current: str | None = None
    for line in path.read_text(encoding="utf-8").splitlines():
        head = QUESTION_RE.match(line.strip())
        if head:
            current = head.group(1)
            starred.setdefault(current, [])
            continue
        if current is None:
            continue
        if line.strip().startswith("## "):      # 进入下一题区块
            continue
        candidate = CANDIDATE_RE.match(line.strip())
        if candidate and candidate.group(1) == "★":
            starred[current].append(int(candidate.group(2)))
    return starred


def main() -> int:
    parser = argparse.ArgumentParser(description="回填 gold_review.jsonl 的 pick（标星块）")
    parser.add_argument("--write", action="store_true", help="真正写回 jsonl")
    args = parser.parse_args()

    if not MD.is_file() or not JSONL.is_file():
        print(f"缺少输入：{MD} / {JSONL}")
        return 1

    starred = parse_markdown(MD)
    rows = [json.loads(line) for line in JSONL.read_text(encoding="utf-8").splitlines()
            if line.strip()]

    filled = empty = 0
    no_star: list[str] = []
    for row in rows:
        picks = [n for n in starred.get(row["id"], []) if 1 <= n <= len(row.get("candidates") or [])]
        row["pick"] = picks
        if picks:
            filled += 1
            row["note"] = "标星块经人工复核确认包含答案" if not row.get("note") else row["note"]
        else:
            empty += 1
            no_star.append(row["id"])
            row["note"] = row.get("note") or "候选中无标星块，需人工从其余候选里补选"

    print(f"复核表题目 {len(starred)} 条 ｜ jsonl 题目 {len(rows)} 条")
    print(f"写入 pick：{filled} 条 ｜ 无标星块：{empty} 条"
          + (f"（{'、'.join(no_star)}）" if no_star else ""))

    per_question = {row["id"]: len(row["pick"]) for row in rows}
    distribution: dict[int, int] = {}
    for count in per_question.values():
        distribution[count] = distribution.get(count, 0) + 1
    print("每题标星块数分布：" + " ｜ ".join(f"{k} 个 → {v} 题" for k, v in sorted(distribution.items())))
    over = [qid for qid, n in per_question.items() if n > 3]
    if over:
        print(f"  ⚠ 标星块超过 3 个的题有 {len(over)} 条：{'、'.join(over[:8])}"
              "（金标准含 4 个以上块时 Recall@5 仍可解读，但已接近上限）")

    if not args.write:
        print("\n（预览模式，未写文件。加 --write 写回）")
        return 0

    backup = JSONL.with_suffix(".jsonl.bak")
    if not backup.exists():
        shutil.copy2(JSONL, backup)
        print(f"已备份：{backup}")
    JSONL.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
                     encoding="utf-8")
    print(f"已写回：{JSONL}")
    print("\n下一步：python scripts/apply_gold_review.py --write")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
