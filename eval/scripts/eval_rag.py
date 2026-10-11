"""RAG 端到端评测（模块二 + 模块五 5.5.2）。

在检索层评测之上，评测生成侧指标：

- **引用准确性** —— 答案中的 ``[n]`` 是否指向真正支持该结论的资料
  （自动筛查 + 人工复核清单）
- **引用覆盖率** —— 有多少事实性句子带了引用标记
- **忠实度（自动）** —— 答案内容与检索资料的重叠度，用于粗筛"凭空生成"
- **降级与缓存统计** —— 空检索率、低相关率、缓存命中率
- **端到端延迟与 Token** —— 平均/P95 延迟、平均 Token 消耗

⚠️ **能力边界（必须写进报告）**：本脚本的自动指标只能筛出"可疑"样本，
不能替代人工评分。方案要求的"正确性、完整性"两个维度必须由人工打分，
脚本会导出人工评分表模板（``eval/results/manual_scoring_*.csv``）。

用法::

    python -m eval.scripts.eval_rag --data data/raw --qa eval/dataset/qa_pairs.jsonl
    python -m eval.scripts.eval_rag --llm extractive      # 离线基线
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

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
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.generation import (  # noqa: E402
    RagConfig,
    RagPipeline,
    RequestLogger,
    build_llm_client,
    resolve_citations,
    validate_citations,
)
from src.models import RagAnswer  # noqa: E402
from src.retrieval import build_index, build_retriever, get_embedder  # noqa: E402
from src.text_utils import jaccard, tokenize  # noqa: E402


def load_qa(path: Optional[str]) -> List[Dict[str, Any]]:
    if not path:
        from eval.scripts.eval_retrieval import FALLBACK_QA

        return FALLBACK_QA
    file = Path(path)
    if not file.exists():
        raise SystemExit(f"评测集不存在：{file}")
    items: List[Dict[str, Any]] = []
    if file.suffix == ".jsonl":
        for line in file.read_text(encoding="utf-8").splitlines():
            if line.strip():
                items.append(json.loads(line))
    else:
        data = json.loads(file.read_text(encoding="utf-8"))
        items = data.get("qa_pairs", data) if isinstance(data, dict) else data
    if not items:
        raise SystemExit(f"评测集为空：{file}")
    return items


def faithfulness(answer: str, contexts: Sequence[str]) -> float:
    """忠实度的粗略代理指标：答案句子与检索资料的最大词项重叠。

    取值 0~1，越高说明答案越"有据可依"。同义改写会拉低该值，因此
    低分只代表**需要人工复核**，不代表一定不忠实。
    """
    from src.text_utils import split_sentences

    sentences = [s for s in split_sentences(answer) if len(s) >= 10]
    if not sentences or not contexts:
        return 0.0
    context_terms = [set(tokenize(c)) for c in contexts]
    scores = []
    for sentence in sentences:
        terms = set(tokenize(sentence))
        best = max((jaccard(terms, ct) for ct in context_terms), default=0.0)
        scores.append(best)
    return statistics.fmean(scores)


def evaluate_answers(answers: Sequence[RagAnswer]) -> Dict[str, Any]:
    """汇总生成侧指标。"""
    total = len(answers)
    if not total:
        return {"answers": 0}

    latencies = [a.metrics.total_ms for a in answers]
    tokens = [a.metrics.total_tokens for a in answers]
    coverages: List[float] = []
    invalid_citation_answers = 0
    suspicious_total = 0
    faithfulness_scores: List[float] = []
    no_citation_answers = 0

    for answer in answers:
        contexts = [h.chunk.text for h in (answer.retrieval.hits if answer.retrieval else [])]
        faithfulness_scores.append(faithfulness(answer.answer, contexts))

        if answer.retrieval and answer.retrieval.hits:
            report = resolve_citations(answer.answer, answer.citations)
            coverages.append(report.citation_coverage)
            if report.invalid_indices:
                invalid_citation_answers += 1
            suspicious_total += len(validate_citations(answer.answer, report.citations))
        if not answer.citations:
            no_citation_answers += 1

    sorted_latency = sorted(latencies)
    p95_index = min(int(len(sorted_latency) * 0.95), len(sorted_latency) - 1)

    return {
        "answers": total,
        "avg_latency_ms": round(statistics.fmean(latencies), 1),
        "p95_latency_ms": round(sorted_latency[p95_index], 1),
        "avg_tokens": round(statistics.fmean(tokens), 1),
        "total_tokens": int(sum(tokens)),
        "avg_faithfulness": round(statistics.fmean(faithfulness_scores), 4)
        if faithfulness_scores else 0.0,
        "avg_citation_coverage": round(statistics.fmean(coverages), 4) if coverages else 0.0,
        "answers_with_invalid_citation": invalid_citation_answers,
        "suspicious_citations": suspicious_total,
        "answers_without_citation": no_citation_answers,
        "degraded_answers": sum(1 for a in answers if a.degraded),
        "empty_retrieval": sum(
            1 for a in answers if a.retrieval is None or a.retrieval.is_empty
        ),
        "cache_hits": sum(1 for a in answers if a.metrics.cached),
    }


def export_manual_scoring(answers: Sequence[RagAnswer], path: Path) -> None:
    """导出人工评分表模板（正确性 / 完整性 / 引用准确性，5 分制）。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "序号", "问题", "系统回答", "引用来源", "检索Top1分数",
            "正确性(1-5)", "完整性(1-5)", "引用准确性(1-5)", "备注",
        ])
        for i, answer in enumerate(answers, start=1):
            citations = "；".join(
                f"[{c.index}] {c.label()}" for c in answer.citations
            )
            writer.writerow([
                i, answer.question, answer.answer.replace("\n", " ")[:500],
                citations, round(answer.metrics.top_score, 4), "", "", "", "",
            ])


def run(args: argparse.Namespace) -> Dict[str, Any]:
    workdir = Path(args.workdir).resolve()
    workdir.mkdir(parents=True, exist_ok=True)
    store_dir = workdir / "vectorstore"

    print("=" * 78)
    print("RAG 端到端评测")
    print("=" * 78)

    if args.data:
        raw_dir = Path(args.data)
    else:
        from eval.scripts.eval_retrieval import FALLBACK_DOCS

        raw_dir = workdir / "raw"
        raw_dir.mkdir(parents=True, exist_ok=True)
        for name, text in FALLBACK_DOCS.items():
            (raw_dir / name).write_text(text, encoding="utf-8")

    embedder = get_embedder(args.embedder, prefer=args.embedder_prefer)
    print(f"\nEmbedding：{embedder.name}（语义模型={embedder.is_semantic}）")

    indexer, stats = build_index(
        [raw_dir], embedder=embedder, strategy="recursive", chunk_size=args.chunk_size,
        store_directory=store_dir, incremental=not args.rebuild,
    )
    print(stats.summary())

    retriever = build_retriever(
        preset=args.preset, embedder=embedder, store_directory=store_dir,
        top_k=args.top_k, top_n=args.top_n,
    )
    retriever.load(store_dir)
    print(f"检索档位：{args.preset}，重排器={retriever.reranker.name}")

    llm = build_llm_client(args.llm, model=args.model)
    print(f"生成后端：{llm.name}（可用={llm.is_available()}）")
    if args.llm in ("auto", "ollama") and not llm.is_available():
        print("  ⚠ Ollama 不可用，已自动降级为离线抽取式生成器。")
        print("    抽取式生成器只能摘录原文，不具备归纳与推理能力，")
        print("    因此本轮的答案质量指标应视为**基线**而非最终结果。")

    pipeline = RagPipeline(
        retriever=retriever,
        llm=llm,
        logger=RequestLogger(workdir / "logs" / "rag_eval.jsonl"),
        cache_path=workdir / "cache" / "eval_cache.json",
        config=RagConfig(max_context_tokens=args.max_context_tokens,
                         use_cache=not args.no_cache),
    )

    qa_items = load_qa(args.qa)
    print(f"\n评测集：{len(qa_items)} 条问题")

    answers: List[RagAnswer] = []
    print("\n逐条评测：")
    for i, item in enumerate(qa_items, start=1):
        question = item.get("question", "").strip()
        if not question:
            continue
        answer = pipeline.ask(question)
        answers.append(answer)
        flag = "!" if answer.degraded else " "
        print(f"  [{i:>3}/{len(qa_items)}]{flag} {question[:38]:<40} "
              f"引用 {len(answer.citations)} 条，{answer.metrics.total_ms:.0f} ms，"
              f"{answer.metrics.total_tokens} tokens")

    summary = evaluate_answers(answers)
    quality = pipeline.quality_report()

    print("\n" + "-" * 78)
    print("生成侧指标")
    print("-" * 78)
    print(f"  回答数              : {summary['answers']}")
    print(f"  平均延迟            : {summary['avg_latency_ms']} ms"
          f"（P95 {summary['p95_latency_ms']} ms）")
    print(f"  平均 Token 消耗      : {summary['avg_tokens']}"
          f"（累计 {summary['total_tokens']}）")
    print(f"  引用覆盖率          : {summary['avg_citation_coverage']:.2%}")
    print(f"  忠实度（自动粗筛）   : {summary['avg_faithfulness']:.4f}")
    print(f"  引用不存在的编号     : {summary['answers_with_invalid_citation']} 条回答")
    print(f"  可疑引用（需人工复核）: {summary['suspicious_citations']} 处")
    print(f"  无引用回答          : {summary['answers_without_citation']}")
    print(f"  降级回答            : {summary['degraded_answers']}")
    print(f"  空检索              : {summary['empty_retrieval']}")
    print(f"  缓存命中            : {summary['cache_hits']}")

    print("\n" + "-" * 78)
    print("检索质量自评（来自请求日志）")
    print("-" * 78)
    print(quality.summary())

    output = {
        "config": {
            "embedder": embedder.describe(),
            "preset": args.preset,
            "reranker": retriever.reranker.describe(),
            "llm": llm.describe(),
            "chunk_size": args.chunk_size,
            "top_k": args.top_k,
            "top_n": args.top_n,
            "max_context_tokens": args.max_context_tokens,
        },
        "index": stats.to_dict(),
        "summary": summary,
        "quality": quality.to_dict(),
        "per_question": [
            {
                "question": a.question,
                "answer": a.answer,
                "citations": [c.to_dict() for c in a.citations],
                "metrics": a.metrics.to_dict(),
                "degraded": a.degraded,
                "notices": a.notices,
            }
            for a in answers
        ],
    }

    out_file = Path(args.output).resolve()
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n结果已写入：{out_file}")

    scoring_file = out_file.parent / f"manual_scoring_{out_file.stem}.csv"
    export_manual_scoring(answers, scoring_file)
    print(f"人工评分表模板已写入：{scoring_file}")
    print("\n⚠ 自动指标只能粗筛，正确性与完整性必须由人工按上表打分后填入评测报告。")
    return output


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="RAG 端到端评测（引用准确性 / 忠实度 / 延迟 / Token）",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--data", help="语料目录（默认使用内置示例）")
    parser.add_argument("--qa", help="评测集 jsonl/json（默认使用内置示例）")
    parser.add_argument("--workdir", default="eval/_work")
    parser.add_argument("--output", default="eval/results/rag_evaluation.json")
    parser.add_argument("--preset", default="hybrid_rerank",
                        choices=["vector_only", "hybrid", "hybrid_rerank"])
    parser.add_argument("--llm", default="auto",
                        choices=["auto", "ollama", "remote", "extractive"],
                        help="生成后端；extractive 为离线基线")
    parser.add_argument("--model", default="qwen2.5:7b", help="Ollama 模型名")
    parser.add_argument("--embedder", default="bge-large-zh")
    parser.add_argument("--embedder-prefer", choices=["local", "ollama", "hash", "remote"])
    parser.add_argument("--chunk-size", type=int, default=512)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--top-n", type=int, default=5)
    parser.add_argument("--max-context-tokens", type=int, default=3000)
    parser.add_argument("--no-cache", action="store_true", help="关闭语义缓存（测真实延迟）")
    parser.add_argument("--rebuild", action="store_true", help="强制重建索引")
    args = parser.parse_args(argv)

    run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
