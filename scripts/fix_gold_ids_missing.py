# -*- coding: utf-8 -*-
"""把两道"候选中无标星块"的题按语料定位结果收敛到 1~3 块金标准。

- Q013（事实性）：答案的三个数值在 4 个块里都能查到（中英文摘要各一块、试验结果两块）。
  取**摘要中英文各 1 块**：摘要按论文规范集中陈述全部指标，是"答对即可得分"的最小充分集。
- Q046（归纳性）：答案的四个共同做法分散在 6 篇论文的 11 个块里。
  取**分别支撑 labelImg 标注 / 8:2 划分 / 合成图像扩充**的 3 块，覆盖答案要点且不撑大分母。

用法::

    python scripts/fix_gold_ids_missing.py            # 预览
    python scripts/fix_gold_ids_missing.py --write    # 写回 qa_pairs.jsonl
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

_HERE = Path(__file__).resolve().parent
PACKAGE = _HERE.parent
for _candidate in (_HERE, *_HERE.parents):
    if (_candidate / "code" / "src" / "__init__.py").exists() or \
       (_candidate / "src" / "__init__.py").exists():
        PACKAGE = _candidate
        break

QA = PACKAGE / "eval" / "dataset" / "qa_pairs.jsonl"

#: 定位结果：题号 → (chunk_ids, 依据)
FIXES: dict[str, tuple[list[str], str]] = {
    "Q013": (
        ["c68f3690df175b9b", "5809758c34f2f7e6"],
        "答案三个数值（83.9% / 0.74% / 0.95%）在中英文摘要各一块中完整出现",
    ),
    "Q046": (
        ["40beb10cd826e700", "e38b567be4b56b87", "eb2cfb48e5213dca"],
        "答案四个共同做法分散在 6 篇论文；取分别支撑 labelImg 标注 / 8:2 划分 / 合成图像扩充的 3 块",
    ),
}


def main() -> int:
    parser = argparse.ArgumentParser(description="补齐无标星块题目的 gold_ids")
    parser.add_argument("--write", action="store_true", help="真正写回")
    args = parser.parse_args()

    items = [json.loads(line) for line in QA.read_text(encoding="utf-8").splitlines()
             if line.strip()]
    by_id = {item["id"]: item for item in items}

    for qid, (ids, reason) in FIXES.items():
        item = by_id.get(qid)
        if item is None:
            print(f"  ⚠ 评测集里没有 {qid}，跳过")
            continue
        print(f"{qid} [{item['type']}] {len(ids)} 块")
        print(f"  依据：{reason}")
        for cid in ids:
            print(f"    · {cid}")
        item["gold_ids"] = ids
        item["gold_source"] = "人工按语料定位"

    if not args.write:
        print("\n（预览模式，未写文件。加 --write 写回）")
        return 0

    backup = QA.with_suffix(".jsonl.bak2")
    if not backup.exists():
        shutil.copy2(QA, backup)
        print(f"已备份：{backup}")
    QA.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in items) + "\n",
                  encoding="utf-8")
    print(f"已写回：{QA}")
    print("\n下一步：python -m eval.scripts.eval_retrieval --data data/raw "
          "--qa eval/dataset/qa_pairs.jsonl --rebuild")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
