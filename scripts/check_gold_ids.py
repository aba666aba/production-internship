# -*- coding: utf-8 -*-
"""检查写回后的 gold_ids 质量：每题金标准块数分布 + 异常题清单。

用法::

    python scripts/check_gold_ids.py
    python scripts/check_gold_ids.py --list      # 打印每题块数与来源文件
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

_HERE = Path(__file__).resolve().parent
PACKAGE = _HERE.parent
for _candidate in (_HERE, *_HERE.parents):
    if (_candidate / "code" / "src" / "__init__.py").exists() or \
       (_candidate / "src" / "__init__.py").exists():
        PACKAGE = _candidate
        break

QA = PACKAGE / "eval" / "dataset" / "qa_pairs.jsonl"
CHUNKS = PACKAGE / "data" / "vectorstore" / "chunks.json"


def main() -> int:
    parser = argparse.ArgumentParser(description="检查 gold_ids 收敛情况")
    parser.add_argument("--list", action="store_true", help="逐题打印")
    parser.add_argument("--limit", type=int, default=3, help="理想上限（超过即列出）")
    args = parser.parse_args()

    items = [json.loads(line) for line in QA.read_text(encoding="utf-8").splitlines()
             if line.strip()]
    payload = json.loads(CHUNKS.read_text(encoding="utf-8"))
    source_of = {row["chunk_id"]: Path(row.get("source", "")).name
                 for row in payload.get("chunks", [])}

    counts = [(item["id"], item["type"], len(item.get("gold_ids") or []),
               item.get("source", "")) for item in items]
    dist = Counter(n for _, _, n, _ in counts)

    has_ids = sum(1 for _, _, n, _ in counts if n)
    print(f"评测题 {len(items)} 条 ｜ 已标注 gold_ids：{has_ids} 条 ｜ 仍走关键词匹配：{len(items) - has_ids} 条")
    print("每题金标准块数分布：" + " ｜ ".join(f"{k} 个 → {v} 题" for k, v in sorted(dist.items())))

    avg = sum(n for _, _, n, _ in counts) / max(len(counts), 1)
    print(f"平均每题 {avg:.2f} 块 ｜ 理想区间 1~{args.limit} 块")

    over = [(qid, qtype, n, src) for qid, qtype, n, src in counts if n > args.limit]
    print(f"\n超过 {args.limit} 块的题：{len(over)} 条")
    for qid, qtype, n, src in over:
        extra = ""
        if n:
            print(f"  · {qid} [{qtype}] {n} 块 ｜ 问题来源：{src}")
        else:
            print(f"  · {qid} [{qtype}] {n} 块（未标注）")
        if args.list:
            item = next(x for x in items if x["id"] == qid)
            for cid in item.get("gold_ids") or []:
                print(f"      {cid}  {source_of.get(cid, '?')}")

    zero = [(qid, qtype, src) for qid, qtype, n, src in counts if n == 0]
    if zero:
        print(f"\n未标注（仍走关键词匹配）的题：{len(zero)} 条")
        for qid, qtype, src in zero:
            print(f"  · {qid} [{qtype}] ｜ {src}")

    same_file = sum(1 for item in items
                    if (item.get("gold_ids") or [])
                    and len({source_of.get(c, "") for c in item["gold_ids"]}) == 1)
    print(f"\n金标准块全部来自同一篇论文的题：{same_file} 条（跨文档归纳题应少于该数）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
