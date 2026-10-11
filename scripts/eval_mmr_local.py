"""本地评测第④档 MMR 检索效果：与前三档用同一套金标准对比（BC-A02 的实证）。

用法：python scripts/eval_mmr_local.py
说明：直接复用已建好的 data/vectorstore 索引与 eval/dataset/qa_pairs.jsonl 金标准，
      对 ①纯向量 / ②混合 / ③混合+Rerank / ④混合+Rerank+MMR 四档分别算指标。
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

PKG = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PKG / "code"))

from src.generation.logging_utils import best_effort_write  # noqa: F401  (占位，避免未使用告警)
from src.retrieval import (  # noqa: E402
    PRESETS,
    build_retriever,
    compare_metrics,
    evaluate_queries,
    get_embedder,
)

TOP_N = int(os.environ.get("MMR_TOP_N", "5"))   # 可通过 MMR_TOP_N 切换对比档位
QA = PKG / "eval" / "dataset" / "qa_pairs.jsonl"
STORE = PKG / "data" / "vectorstore"
OUT = PKG / "eval" / "results" / "mmr_comparison.json"


def main() -> int:
    items = [json.loads(line) for line in QA.read_text(encoding="utf-8").splitlines() if line.strip()]
    chunks = json.loads((STORE / "chunks.json").read_text(encoding="utf-8"))["chunks"]
    meta = json.loads((STORE / "meta.json").read_text(encoding="utf-8"))
    known = {c["chunk_id"] for c in chunks}
    print(f"语料块 {len(chunks)} ｜ 索引维度 {meta.get('dimension')} ｜ 评测题 {len(items)}")

    # 金标准：优先人工复核的 gold_ids（校验是否仍存在于当前索引）
    gold: dict[str, set] = {}
    for item in items:
        ids = {i for i in (item.get("gold_ids") or []) if i in known}
        if ids:
            gold[item["question"]] = ids
    print(f"人工金标准可定位 {len(gold)}/{len(items)} 条")

    embedder = get_embedder("BAAI/bge-large-zh-v1.5", prefer="transformers")
    print(f"Embedding：{embedder.name}（{embedder.dimension} 维，语义={embedder.is_semantic}）\n")

    metrics_list = []
    detail: dict[str, dict] = {}
    for name in ("vector_only", "hybrid", "hybrid_rerank", "hybrid_rerank_mmr"):
        preset = PRESETS[name]
        retriever = build_retriever(preset=name, embedder=embedder, store_backend="faiss",
                                    store_directory=STORE, top_k=20, top_n=TOP_N)
        retriever.load(STORE)
        started = time.perf_counter()
        predictions = [retriever.retrieve(q) for q in gold]
        elapsed = (time.perf_counter() - started) * 1000
        metrics = evaluate_queries(predictions, gold, k=TOP_N, label=preset["label"])
        metrics_list.append(metrics)
        # 归纳题单独统计（BC-A02 关注的就是这一类）
        summary_q = [q for q, ids in gold.items()
                     if any(i.get("type") == "summary" and i["question"] == q for i in items)]
        summary_pred = [p for p, q in zip(predictions, gold) if q in summary_q]
        hit = sum(1 for p in summary_pred if p.hits and any(
            h.chunk.chunk_id in gold[p.query] for h in p.hits)) / max(len(summary_pred), 1)
        # 来源多样性：Top-N 覆盖的不同论文数（MMR 的直接目标）
        sources = [len({Path(h.chunk.source).name for h in p.hits}) for p in predictions]
        detail[name] = {
            "label": preset["label"],
            "metrics": metrics.to_dict(),
            "summary_hit": round(hit, 4),
            "summary_questions": len(summary_pred),
            "distinct_sources_mean": round(sum(sources) / max(len(sources), 1), 2),
            "elapsed_ms": round(elapsed, 1),
        }
        print(f"{preset['label']:<28} Hit@{TOP_N} {metrics.hit_at_k:.4f} ｜ MRR {metrics.mrr:.4f} ｜ "
              f"Recall@{TOP_N} {metrics.recall_at_k:.4f} ｜ 归纳题 Hit {hit:.4f} ｜ "
              f"平均覆盖论文数 {detail[name]['distinct_sources_mean']:.2f} ｜ {elapsed:.0f} ms")

    print()
    print(compare_metrics(metrics_list))

    payload = {
        "corpus_chunks": len(chunks),
        "index_dimension": meta.get("dimension"),
        "top_n": TOP_N,
        "questions": len(items),
        "gold_resolved": len(gold),
        "detail": detail,
    }
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"结果已写入：{OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
