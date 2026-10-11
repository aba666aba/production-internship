# -*- coding: utf-8 -*-
"""缺口 1 辅助工具：把复核结果写回评测集的 gold_ids 字段。

用法（先填好 eval/results/gold_review.jsonl 的 pick）：
    python scripts/apply_gold_review.py            # 预览，不写文件
    python scripts/apply_gold_review.py --write    # 真正写回 eval/dataset/qa_pairs.jsonl

行为：
    · 对每条，把 pick 里的候选编号（从 1 开始）换成对应的 chunk_id 写入 gold_ids；
    · pick 为空的行保持原样（仍走 gold_keywords 自动匹配），并在报告中列出；
    · 写回前自动备份为 qa_pairs.jsonl.bak（只备份一次，重复执行不会覆盖旧备份）。
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

# 提交包根定位（与其它脚本一致：向上找到含 code/src/__init__.py 或 src/__init__.py 的那一层）
_HERE = Path(__file__).resolve().parent
PACKAGE = _HERE.parent
for _candidate in (_HERE, *_HERE.parents):
    if (_candidate / "code" / "src" / "__init__.py").exists() or \
       (_candidate / "src" / "__init__.py").exists():
        PACKAGE = _candidate
        break

QA_PATH = PACKAGE / 'eval' / 'dataset' / 'qa_pairs.jsonl'
REVIEW_PATH = PACKAGE / 'eval' / 'results' / 'gold_review.jsonl'
BACKUP_PATH = PACKAGE / 'eval' / 'dataset' / 'qa_pairs.jsonl.bak'


def main() -> int:
    parser = argparse.ArgumentParser(description='把 gold_ids 复核结果写回评测集')
    parser.add_argument('--write', action='store_true', help='真正写回文件')
    args = parser.parse_args()

    if not REVIEW_PATH.exists():
        print(f'未找到复核结果：{REVIEW_PATH}')
        print('请先执行 python scripts/make_gold_review.py 并填写 pick 字段。')
        return 1

    review = {}
    for line in REVIEW_PATH.read_text(encoding='utf-8').splitlines():
        if line.strip():
            row = json.loads(line)
            review[row['id']] = row

    items = [json.loads(line) for line in QA_PATH.read_text(encoding='utf-8').splitlines()
             if line.strip()]
    updated = 0
    skipped = []
    for item in items:
        row = review.get(item['id'])
        if not row:
            skipped.append((item['id'], '未在复核表中'))
            continue
        pick = row.get('pick') or []
        cands = row.get('candidates') or []
        ids = []
        for n in pick:
            if 1 <= int(n) <= len(cands):
                ids.append(cands[int(n) - 1])
            else:
                print(f"  ⚠ {item['id']} 的候选编号 {n} 超出范围（共 {len(cands)} 个），已忽略")
        if ids:
            item['gold_ids'] = ids
            updated += 1
        else:
            skipped.append((item['id'], 'pick 为空'))

    print(f'评测题 {len(items)} 条 ｜ 本次写入 gold_ids：{updated} 条 ｜ 仍走关键词匹配：{len(skipped)} 条')
    if skipped:
        print('  未填写的题：' + '、'.join(f'{i}({why})' for i, why in skipped[:10])
              + ('…' if len(skipped) > 10 else ''))

    if not args.write:
        print()
        print('（预览模式，未写文件。确认无误后加 --write 真正写回）')
        return 0

    if not BACKUP_PATH.exists():
        shutil.copy2(QA_PATH, BACKUP_PATH)
        print(f'已备份原评测集：{BACKUP_PATH}')
    QA_PATH.write_text('\n'.join(json.dumps(x, ensure_ascii=False) for x in items) + '\n',
                       encoding='utf-8')
    print(f'已写回：{QA_PATH}')
    print()
    print('下一步：重跑检索评测，让指标反映人工复核后的金标准：')
    print('  python -m eval.scripts.eval_retrieval --data data/raw '
          '--qa eval/dataset/qa_pairs.jsonl --rebuild')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
