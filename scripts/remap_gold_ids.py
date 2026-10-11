# -*- coding: utf-8 -*-
"""把已标注的 gold_ids 从旧 chunk_id 映射到修复后可复现的 chunk_id。

背景：`Document.create` 之前用**调用方传入的 source 字符串**参与 doc_id 哈希，
于是"相对路径建索引"与"绝对路径建索引"会得到两套完全不同的 chunk_id
（同一份 PDF、同一段正文，id 却不同）。人工复核的 gold_ids 标注在旧 id 上，
修复后新 id 会变，必须按正文内容做一次映射，否则 gold_ids 全部失效、
检索评测会静默退回关键词匹配。

映射规则：同一份 PDF 内按 (归一化正文) 唯一配对；正文不唯一时用出现顺序配对。

用法::

    python scripts/remap_gold_ids.py            # 预览
    python scripts/remap_gold_ids.py --write    # 写回 qa_pairs.jsonl（自动备份）
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from collections import defaultdict
from pathlib import Path

_HERE = Path(__file__).resolve().parent
PACKAGE = _HERE.parent
for _candidate in (_HERE, *_HERE.parents):
    if (_candidate / "code" / "src" / "__init__.py").exists() or \
       (_candidate / "src" / "__init__.py").exists():
        PACKAGE = _candidate
        break
ROOT = PACKAGE / "code" if (PACKAGE / "code" / "src" / "__init__.py").exists() else PACKAGE
sys.path.insert(0, str(ROOT))

from src.ingestion import load_batch, split_documents  # noqa: E402

QA = PACKAGE / "eval" / "dataset" / "qa_pairs.jsonl"
STORE = PACKAGE / "data" / "vectorstore" / "chunks.json"
SKIP = {"readme.md", "manifest.md", "index.md"}


def main() -> int:
    parser = argparse.ArgumentParser(description="映射旧 chunk_id → 新 chunk_id")
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()

    stored = json.loads(STORE.read_text(encoding="utf-8"))["chunks"]
    old_by_key: dict[tuple[str, str], list[str]] = defaultdict(list)
    for row in stored:
        key = (Path(row.get("source", "")).name.replace("\\", "/").split("/")[-1],
               " ".join(row.get("text", "").split()))
        old_by_key[key].append(row["chunk_id"])

    report = load_batch([PACKAGE / "data" / "raw"])
    docs = [d for d in report.documents if Path(d.source).name.lower() not in SKIP]
    chunks, _ = split_documents(docs, strategy="recursive", chunk_size=512, overlap=50)
    new_by_key: dict[tuple[str, str], list[str]] = defaultdict(list)
    for chunk in chunks:
        key = (Path(chunk.source).name, " ".join(chunk.text.split()))
        new_by_key[key].append(chunk.chunk_id)

    mapping: dict[str, str] = {}
    collisions = 0
    for key, old_ids in old_by_key.items():
        new_ids = new_by_key.get(key, [])
        if len(new_ids) != len(old_ids):
            collisions += 1
            continue
        for old, new in zip(old_ids, new_ids):
            mapping[old] = new

    print(f"旧块 {len(stored)} ｜ 新块 {len(chunks)} ｜ 可按正文配对 {len(mapping)}"
          + (f" ｜ 无法配对的正文组 {collisions}" if collisions else ""))

    items = [json.loads(line) for line in QA.read_text(encoding="utf-8").splitlines()
             if line.strip()]
    known_new = {c.chunk_id for c in chunks}
    updated = unmapped = already = 0
    for item in items:
        ids = item.get("gold_ids") or []
        if not ids:
            continue
        if all(i in known_new for i in ids):
            already += 1
            continue
        remapped = [mapping.get(i) for i in ids]
        if any(r is None for r in remapped):
            unmapped += 1
            print(f"  ⚠ {item['id']} 有 gold_id 无法映射："
                  + "、".join(str(i) for i, r in zip(ids, remapped) if r is None))
            continue
        item["gold_ids"] = [r for r in remapped if r]
        updated += 1

    print(f"本次重映射 {updated} 条 ｜ 已是新 id {already} 条 ｜ 无法映射 {unmapped} 条")

    if not args.write:
        print("\n（预览模式，未写文件。加 --write 写回）")
        return 0

    backup = QA.with_suffix(".jsonl.bak3")
    if not backup.exists():
        shutil.copy2(QA, backup)
        print(f"已备份：{backup}")
    QA.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in items) + "\n",
                  encoding="utf-8")
    print(f"已写回：{QA}")
    print("\n下一步：python scripts/check_gold_ids.py 核对是否全部落在当前 chunk 集合内")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
