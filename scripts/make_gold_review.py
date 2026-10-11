# -*- coding: utf-8 -*-
"""缺口 1 辅助工具：为 58 条评测题生成 gold_ids 复核工作表。

用法（在提交包根目录执行）：
    python scripts/make_gold_review.py

产物（都放在 eval/results/ 下）：
    gold_review.md        人读的复核表：每题给出候选块（chunk_id / 来源 / 页码 / 片段）
    gold_review.jsonl     机读的待填表：每题一个候选列表，人工在 "pick" 里填编号（从 1 开始）

复核方式：打开 gold_review.md，看每题下面的候选块，把"真正包含答案"的候选编号写进
gold_review.jsonl 对应行的 "pick" 字段（正常每题 1~3 个）。填完执行：
    python scripts/apply_gold_review.py
脚本会把 chunk_id 写回 eval/dataset/qa_pairs.jsonl 的 gold_ids 字段。

设计说明（为什么不直接给"正确答案"）：
    "哪一块真正包含答案"必须读懂问题与原文才能判断，属人工判断，脚本只能把候选收敛到
    很小的范围（关键词命中 + 交叉编码器 Top-5），并额外混入 2 个对照块，避免只看高分块。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

PKG_ROOT = Path(__file__).resolve().parent
PACKAGE, ROOT = PKG_ROOT.parent, None
for _candidate in (PKG_ROOT, *PKG_ROOT.parents):
    for _repo in (_candidate / 'code', _candidate):
        if (_repo / 'src' / '__init__.py').exists():
            PACKAGE, ROOT = _candidate, _repo
            break
    if ROOT is not None:
        break
if ROOT is None:
    PACKAGE, ROOT = PKG_ROOT.parent, PKG_ROOT.parent / 'code'
sys.path.insert(0, str(ROOT))

from src.retrieval import build_retriever, get_embedder      # noqa: E402

QA_PATH = PACKAGE / 'eval' / 'dataset' / 'qa_pairs.jsonl'
OUT_MD = PACKAGE / 'eval' / 'results' / 'gold_review.md'
OUT_JSONL = PACKAGE / 'eval' / 'results' / 'gold_review.jsonl'


class _ChunkView:
    """只需要 chunk_id / source / page / text 四个字段，直接从 chunks.json 读，免建向量库对象。"""

    __slots__ = ('chunk_id', 'source', 'page', 'text')

    def __init__(self, row: Dict[str, Any]) -> None:
        self.chunk_id = row['chunk_id']
        self.source = row.get('source', '')
        self.page = row.get('page', 0)
        self.text = row.get('text', '')


def load_chunks(store_dir: Path) -> List[_ChunkView]:
    data = json.loads((store_dir / 'chunks.json').read_text(encoding='utf-8'))
    return [_ChunkView(row) for row in data.get('chunks', [])]


def candidates_for(item: Dict[str, Any], chunks: List[Any], retriever: Any,
                   *, keep: int = 5, controls: int = 2) -> List[Dict[str, Any]]:
    """给一道题挑候选块：关键词命中 + 检索 Top-k，再掺入 2 个对照块。"""
    keywords = [k for k in (item.get('gold_keywords') or []) if k]
    hits: List[Any] = []
    by_kw = [c for c in chunks
             if keywords and any(k.lower() in c.text.lower() for k in keywords)]
    result = retriever.retrieve(item['question'])
    by_retrieval = [h.chunk for h in result.hits]

    seen = set()
    for chunk in by_retrieval + by_kw:
        if chunk.chunk_id in seen:
            continue
        seen.add(chunk.chunk_id)
        hits.append(chunk)
        if len(hits) >= keep:
            break

    # 对照块：从其余块里按固定步长取，供复核者确认"没选漏/没选错"
    step = max(1, len(chunks) // (controls + 1))
    controls_chunks = [chunks[(i + 1) * step % len(chunks)] for i in range(controls)]

    out: List[Dict[str, Any]] = []
    for chunk in hits + controls_chunks:
        if any(c['chunk_id'] == chunk.chunk_id for c in out):
            continue
        out.append({
            'chunk_id': chunk.chunk_id,
            'source': Path(chunk.source).name,
            'page': chunk.page,
            'is_keyword_hit': chunk.chunk_id in {c.chunk_id for c in by_kw},
            'text': chunk.text,
        })
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description='生成 gold_ids 复核工作表')
    parser.add_argument('--store', default=str(PACKAGE / 'data' / 'vectorstore'))
    parser.add_argument('--keep', type=int, default=5, help='每题候选块数（默认 5）')
    args = parser.parse_args()

    items = [json.loads(line) for line in QA_PATH.read_text(encoding='utf-8').splitlines()
             if line.strip()]
    chunks = load_chunks(Path(args.store))
    print(f'评测题 {len(items)} 条 ｜ 语料块 {len(chunks)} 个 ｜ 向量库 {args.store}')

    embedder = get_embedder('BAAI/bge-large-zh-v1.5', prefer='transformers',
                            allow_download=False)
    retriever = build_retriever(preset='hybrid_rerank', embedder=embedder,
                                store_directory=Path(args.store))
    retriever.load(Path(args.store))

    lines = [
        '# gold_ids 复核工作表',
        '',
        '> 用法：看每题的候选块，找出**真正包含答案**的块，把它的编号（从 1 开始）填进',
        '> `eval/results/gold_review.jsonl` 对应行的 `pick` 字段（如 `"pick": [1, 3]`）。',
        '> 正常每题 1~3 个；若所有候选都不含答案，填 `"pick": []` 并在 `note` 里说明。',
        '',
        f'> 候选来源：关键词命中块 + 混合检索 Top-{args.keep}，另掺 2 个随机对照块。',
        '> ★ 标记的是关键词命中的块，更可能是标准答案，但**必须自己核对原文**再决定。',
        '',
        '---',
        '',
    ]
    jsonl_lines = []
    for item in items:
        cands = candidates_for(item, chunks, retriever, keep=args.keep)
        lines += [
            f"## {item['id']} · [{item['type']}] {item['question']}",
            '',
            f"**参考答案**：{item['answer']}",
            '',
            f"**来源文件**：`{item['source']}`",
            '',
        ]
        for i, c in enumerate(cands, start=1):
            mark = '★' if c['is_keyword_hit'] else ' '
            snippet = ' '.join(c['text'].split())
            lines += [
                f"{mark} **{i}.** `{c['chunk_id']}` ｜ {c['source']} 第 {c['page']} 页",
                '',
                f"      {snippet[:220]}{'…' if len(snippet) > 220 else ''}",
                '',
            ]
        lines += ['---', '']
        jsonl_lines.append({
            'id': item['id'],
            'question': item['question'],
            'candidates': [c['chunk_id'] for c in cands],
            'pick': [],
            'note': '',
        })

    OUT_MD.write_text('\n'.join(lines), encoding='utf-8')
    OUT_JSONL.write_text('\n'.join(json.dumps(x, ensure_ascii=False) for x in jsonl_lines) + '\n',
                         encoding='utf-8')
    print(f'复核表已生成：{OUT_MD}')
    print(f'待填文件已生成：{OUT_JSONL}')
    print('下一步：填完 pick 后执行 python scripts/apply_gold_review.py')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
