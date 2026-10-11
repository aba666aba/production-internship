"""检索层对比实验（模块一 5.1.2 / 5.1.4 的实验产出）。

一次运行产出三张表，可直接贴进《分块策略对比实验报告》与《系统评测报告》：

1. **分块策略对比** —— fixed / recursive / semantic × chunk_size = 256 / 512 / 1024
2. **检索三档对比** —— ① 纯向量 → ② 混合（向量 + BM25 + RRF）→ ③ 混合 + Rerank
3. **Embedding 模型对比** —— 可选，需要本地语义模型或 Ollama

评测集格式（``eval/dataset/qa_pairs.jsonl``，每行一条）::

    {"question": "这篇论文用了什么数据集？", "type": "factual",
     "gold_keywords": ["ImageNet"], "gold_ids": []}

- ``gold_ids``：人工标注的正确 chunk_id（**最可靠**，优先使用）
- ``gold_keywords``：退而求其次的关键词标注，脚本会把包含关键词的块视为相关
  （自动标注，方便快速迭代，但会有噪声——报告中须说明来源）

用法::

    python -m eval.scripts.eval_retrieval                       # 用内置示例语料
    python -m eval.scripts.eval_retrieval --data data/raw       # 用真实论文目录
    python -m eval.scripts.eval_retrieval --qa eval/dataset/qa_pairs.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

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

from src.config import settings  # noqa: E402
from src.ingestion import compare_strategies, load_batch, split_documents  # noqa: E402
from src.models import Chunk  # noqa: E402
from src.retrieval import (  # noqa: E402
    PRESETS,
    Indexer,
    build_reranker,
    build_retriever,
    build_vector_store,
    compare_metrics,
    evaluate_queries,
    get_embedder,
    sentence_transformers_available,
)

#: 无外部语料时使用的内置示例（保证脚本开箱即用）
FALLBACK_DOCS: Dict[str, str] = {
    "attention_survey.md": """# 注意力机制的图像分类综述

## 摘要
本文综述了注意力机制在图像分类中的进展，主流方法在 ImageNet 数据集上
普遍采用 ResNet-50 作为主干网络，并结合 BatchNormalization 加速收敛。

## 主要方法
通道注意力（如 SE 模块）通过全局池化学习通道权重；空间注意力则在特征图上
生成重要性掩码。两类方法串联后参数量仅增加约 1M。

## 实验设置
训练使用 8 块 V100 显卡，批量大小 256，采用余弦退火学习率调度。
正则化策略包括 Dropout 与权重衰减，可有效缓解过拟合。

## 评估指标
分类任务报告 Top-1 与 Top-5 准确率；参数量与 FLOPs 用于衡量效率。
""",
    "diffusion_notes.md": """# 扩散模型笔记

## 背景
扩散模型通过逐步加噪与去噪学习数据分布，DDPM 是其中的代表性工作。

## 网络结构
去噪网络通常采用 U-Net，并在低分辨率层引入自注意力以建模长程依赖。
The transformer architecture relies on self-attention to model long-range
dependencies.

## 实验结果
在 CIFAR-10 上 FID 达到 3.17。训练需要约 500k steps。

## 局限性
采样速度慢是关键瓶颈，单张图像需要约 1000 步去噪，因此后续工作提出
DDIM 等加速采样方法，可在 50 步内生成。
""",
    "contrastive_learning.md": """# 自监督对比学习

## 摘要
对比学习通过拉近正样本、推远负样本学习表征，无需人工标注。

## 方法
SimCLR 使用大批量与强数据增强；MoCo 引入动量编码器与队列以扩大负样本。

## 评估协议
线性探测（linear probe）用于评估冻结表征的质量，在 ImageNet 上报告 Top-1 准确率。

## 损失函数
InfoNCE 损失是对比学习的标准目标函数，温度系数对性能影响显著。
""",
}

FALLBACK_QA: List[Dict[str, Any]] = [
    {"question": "这篇论文用了什么数据集？", "type": "factual",
     "gold_keywords": ["ImageNet 数据集"]},
    {"question": "主干网络是什么？", "type": "factual",
     "gold_keywords": ["ResNet-50 作为主干网络"]},
    {"question": "BatchNormalization 的作用是什么？", "type": "factual",
     "gold_keywords": ["BatchNormalization 加速收敛"]},
    {"question": "正则化策略有什么作用？", "type": "factual",
     "gold_keywords": ["缓解过拟合"]},
    {"question": "扩散模型的采样速度问题如何解决？", "type": "factual",
     "gold_keywords": ["DDIM", "加速采样"]},
    {"question": "去噪网络采用什么结构？", "type": "factual",
     "gold_keywords": ["U-Net"]},
    {"question": "对比学习用什么损失函数？", "type": "factual",
     "gold_keywords": ["InfoNCE"]},
    {"question": "如何评估冻结表征的质量？", "type": "factual",
     "gold_keywords": ["线性探测"]},
    {"question": "自注意力在扩散模型中起什么作用？", "type": "reasoning",
     "gold_keywords": ["自注意力", "长程依赖"]},
    {"question": "通道注意力与空间注意力有什么区别？", "type": "comparative",
     "gold_keywords": ["通道注意力", "空间注意力"]},
    {"question": "训练使用了什么硬件？", "type": "factual",
     "gold_keywords": ["V100"]},
    {"question": "分类任务报告哪些指标？", "type": "summarizing",
     "gold_keywords": ["Top-1", "准确率"]},
]


#: 语料目录中的说明文档，不属于论文语料（与 scripts/build_index.py 保持一致）
#: 不排除它们的后果很隐蔽：块数会从 895 变成 901，检索指标随之整体偏移。
CORPUS_SKIP = {"readme.md", "manifest.md", "index.md"}


def load_corpus_documents(raw_dir: Path) -> List[Any]:
    """加载语料目录中的**论文**文档（排除 README / MANIFEST 等说明文件）。"""
    report = load_batch([raw_dir])
    return [d for d in report.documents if Path(d.source).name.lower() not in CORPUS_SKIP]


# --------------------------------------------------------------------------- #
# 语料与评测集准备
# --------------------------------------------------------------------------- #
def prepare_corpus(data_dir: Optional[str], workdir: Path) -> Tuple[Path, Dict[str, Any]]:
    """准备语料目录。未指定 --data 时写入内置示例语料。"""
    if data_dir:
        path = Path(data_dir)
        if not path.exists():
            raise SystemExit(f"语料目录不存在：{path}")
        documents = load_corpus_documents(path)
        if not documents:
            raise SystemExit(f"目录中没有可解析的文档：{path}")
        return path, {"source": "外部语料", "files": len(documents),
                      "loaded": len(documents), "failed": 0,
                      "chars": sum(d.char_count for d in documents),
                      "skipped": "README / MANIFEST / index 说明文件已排除"}

    raw = workdir / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    for name, text in FALLBACK_DOCS.items():
        (raw / name).write_text(text, encoding="utf-8")
    return raw, {"source": "内置示例语料", "files": len(FALLBACK_DOCS),
                 "loaded": len(FALLBACK_DOCS), "failed": 0}


def load_qa(path: Optional[str]) -> List[Dict[str, Any]]:
    """读取评测集；未指定时用内置示例。"""
    if not path:
        return FALLBACK_QA
    file = Path(path)
    if not file.exists():
        raise SystemExit(f"评测集不存在：{file}")
    items: List[Dict[str, Any]] = []
    if file.suffix == ".jsonl":
        for line in file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                items.append(json.loads(line))
    else:
        items = json.loads(file.read_text(encoding="utf-8"))
        if isinstance(items, dict):
            items = items.get("qa_pairs", [])
    if not items:
        raise SystemExit(f"评测集为空：{file}")
    return items


def resolve_gold(items: Sequence[Dict[str, Any]], chunks: Sequence[Chunk]) -> Dict[str, Set[str]]:
    """把评测集转成 {question: {chunk_id}}。

    优先用人工标注的 ``gold_ids``；没有时才用 ``gold_keywords`` 自动匹配，
    并在报告中标注该来源（自动标注会引入噪声）。
    """
    gold: Dict[str, Set[str]] = {}
    for item in items:
        question = item.get("question", "").strip()
        if not question:
            continue
        ids = set(item.get("gold_ids") or [])
        keywords = [k for k in (item.get("gold_keywords") or []) if k]
        if not ids and keywords:
            for chunk in chunks:
                if any(k.lower() in chunk.text.lower() for k in keywords):
                    ids.add(chunk.chunk_id)
        if ids:
            gold[question] = ids
    return gold


def warn_gold_pollution(gold: Dict[str, Set[str]], *, limit: int = 10) -> List[str]:
    """护栏：金标准块数异常的题目列出来。

    关键词自动标注会带来一类隐蔽噪声——**单题金标准可达上百个块**，
    此时 Recall@5 的分母被撑大、指标不可解读，而且真实命中的块可能
    因为"另一个弱相关块排更前"被误报为未命中。这里主动告警，
    避免标注噪声静默污染报告。
    """
    return [q for q, ids in gold.items() if len(ids) > limit]


# --------------------------------------------------------------------------- #
# 实验主体
# --------------------------------------------------------------------------- #
def run_experiment(args: argparse.Namespace) -> Dict[str, Any]:
    workdir = Path(args.workdir).resolve()
    workdir.mkdir(parents=True, exist_ok=True)
    store_dir = workdir / "vectorstore"

    print("=" * 78)
    print("检索层对比实验")
    print("=" * 78)

    raw_dir, corpus_info = prepare_corpus(args.data, workdir)
    print(f"\n语料：{corpus_info['source']}，共 {corpus_info['loaded']} 篇文档")
    print(f"目录：{raw_dir}")

    embedder = get_embedder(args.embedder or settings.model.embedding_model,
                            prefer=args.embedder_prefer)
    print(f"Embedding：{embedder.name}（语义模型={embedder.is_semantic}，维度={embedder.dimension}）")
    if not embedder.is_semantic:
        print("  ⚠ 当前为离线哈希 Embedding，仅做词形匹配。")
        print("    安装 sentence-transformers 或启动 Ollama 后可获得真实语义检索结果。")
        print("    本实验的**结构性结论**（RRF 融合、分块影响趋势）仍然有效，")
        print("    但**绝对指标数值**不能作为最终报告数据。")
    if not sentence_transformers_available():
        print("  交叉编码器不可用，Rerank 档使用启发式重排（LexicalReranker）。")

    # ---------------- 1. 分块策略对比 ---------------- #
    print("\n" + "-" * 78)
    print("表 1 · 分块策略对比（同一文档，不同策略与 chunk_size）")
    print("-" * 78)
    documents = load_corpus_documents(raw_dir)
    reference_doc = max(documents, key=lambda d: d.char_count)
    strategy_rows = compare_strategies(
        reference_doc, chunk_sizes=tuple(args.chunk_sizes),
        embedder=embedder if args.semantic_split else None,
    )
    print(f"参考文档：{Path(reference_doc.source).name}（{reference_doc.char_count} 字符）\n")
    header = f"{'策略':<12}{'chunk_size':>11}{'块数':>7}{'平均字符':>10}{'平均Token':>11}{'最小':>7}{'最大':>7}"
    print(header)
    print("-" * len(header))
    for row in strategy_rows:
        print(f"{row.strategy:<12}{row.chunk_size:>11}{row.chunk_count:>7}"
              f"{row.avg_chars:>10.1f}{row.avg_tokens:>11.1f}"
              f"{row.min_chars:>7}{row.max_chars:>7}")

    # ---------------- 2. 检索三档对比 ---------------- #
    print("\n" + "-" * 78)
    print("表 2 · 检索三档对比（① 纯向量 / ② 混合检索 / ③ 混合 + Rerank）")
    print("-" * 78)

    # 统一用 recursive/512 建索引，保证三档之间只有检索策略不同
    indexer = Indexer(
        embedder=embedder,
        store=build_vector_store("auto", directory=store_dir),
        strategy="recursive",
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        store_directory=store_dir,
    )
    index_stats = indexer.index_documents(documents, incremental=not args.rebuild)
    if indexer.store.all_chunks() == [] and documents:
        # 增量清单与实际库内容不一致（工作目录被清理过，但 documents.json 还在）：
        # 此时清单说"15 篇都已索引"，库里却一个块都没有，指标会全部算成 0。
        # 这类假空结果极具迷惑性，因此这里强制全量重建。
        print("  ⚠ 增量清单与向量库内容不一致（清单认为已索引、库内 0 块），强制全量重建。")
        indexer.reset()
        index_stats = indexer.index_documents(documents, incremental=False)
    print(index_stats.summary())

    all_chunks = indexer.store.all_chunks()
    qa_items = load_qa(args.qa)
    gold = resolve_gold(qa_items, all_chunks)
    auto_labeled = sum(1 for item in qa_items if not item.get("gold_ids"))
    print(f"\n评测集：{len(qa_items)} 条问题，其中 {len(gold)} 条可定位到金标准块")
    if auto_labeled:
        print(f"  ⚠ {auto_labeled} 条使用关键词自动标注（非人工），指标存在噪声，")
        print("    正式报告请按 eval/dataset/qa_pairs.jsonl 的字段格式人工复核 gold_ids。")

    polluted = warn_gold_pollution(gold)
    if polluted:
        print(f"  ⚠ {len(polluted)} 条问题的金标准块数超过 10（关键词标注放大所致），")
        print("    Recall@5 会被撑大、不可解读；Hit@5 / MRR 不受影响。")
        for question in polluted[:3]:
            print(f"      · {question[:34]}… → {len(gold[question])} 块")
        if len(polluted) > 3:
            print(f"      …（其余 {len(polluted) - 3} 条同理）")

    if not gold:
        print("\n评测集与语料无交集，无法计算指标。请检查 --qa 与 --data 是否匹配。")
        return {"error": "no_gold"}

    metrics_list = []
    per_config_detail: Dict[str, Any] = {}
    for preset_name, preset in PRESETS.items():
        retriever = build_retriever(
            preset=preset_name,
            embedder=embedder,
            store_backend="auto",
            store_directory=store_dir,
            top_k=args.top_k,
            top_n=args.top_n,
        )
        retriever.load(store_dir)
        reranker = retriever.reranker
        print(f"\n[{preset['label']}] 重排器={reranker.name}（启用={reranker.enabled}）")

        predictions = [retriever.retrieve(q) for q in gold]
        metrics = evaluate_queries(predictions, gold, k=args.top_n, label=preset["label"])
        metrics_list.append(metrics)
        per_config_detail[preset_name] = {
            "metrics": metrics.to_dict(),
            "per_query": metrics.per_query,
        }

    print()
    print(compare_metrics(metrics_list))
    print("\n结论提示：")
    print("  · 若第②档优于第①档 → BM25 补充了向量检索漏掉的精确术语匹配")
    print("  · 若第③档优于第②档 → Rerank 有效提升了排序质量")
    print("  · 若三档接近 → 语料过小或评测集过于简单，需扩充到 10-20 篇论文 + 50+ 问答对")

    # ---------------- 3. 汇总输出 ---------------- #
    output = {
        "corpus": corpus_info,
        "embedder": embedder.describe(),
        "chunking": {
            "reference_doc": reference_doc.source,
            "rows": [row.to_dict() for row in strategy_rows],
        },
        "index": index_stats.to_dict(),
        "qa": {
            "total": len(qa_items),
            "auto_labeled": auto_labeled,
            "gold_resolved": len(gold),
        },
        "retrieval": per_config_detail,
        "comparison_table": [m.to_dict() for m in metrics_list],
    }

    out_file = Path(args.output).resolve()
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n结果已写入：{out_file}")

    md_file = out_file.with_suffix(".md")
    md_file.write_text(render_markdown(output, metrics_list, strategy_rows),
                       encoding="utf-8")
    print(f"Markdown 表格已写入：{md_file}")
    return output


def render_markdown(
    output: Dict[str, Any],
    metrics_list: Sequence[Any],
    strategy_rows: Sequence[Any],
) -> str:
    """把实验结果渲染成可直接贴进报告的 Markdown。"""
    lines = [
        "# 检索层对比实验结果",
        "",
        f"- Embedding 后端：`{output['embedder']['name']}`"
        f"（语义模型：{output['embedder']['is_semantic']}）",
        f"- 语料：{output['corpus']['source']}，{output['corpus']['loaded']} 篇文档",
        f"- 索引：{output['index']['chunks_total']} 个文本块，"
        f"切分 {output['index']['strategy']}/{output['index']['chunk_size']}",
        f"- 评测集：{output['qa']['total']} 条问题"
        f"（自动标注 {output['qa']['auto_labeled']} 条，已定位 {output['qa']['gold_resolved']} 条）",
        "",
        "> ⚠️ 若 Embedding 为 `hash-*`（离线哈希），绝对指标仅供链路验证，"
        "不可作为最终报告数据；结构性结论仍然有效。",
        "",
        "## 表 1 · 分块策略对比",
        "",
        "| 策略 | chunk_size | 块数 | 平均字符 | 平均 Token | 最小 | 最大 |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in strategy_rows:
        lines.append(
            f"| {row.strategy} | {row.chunk_size} | {row.chunk_count} | "
            f"{row.avg_chars:.1f} | {row.avg_tokens:.1f} | {row.min_chars} | {row.max_chars} |"
        )

    k = metrics_list[0].k if metrics_list else 5
    lines += [
        "",
        "## 表 2 · 检索三档对比",
        "",
        f"| 配置 | 查询数 | Hit@{k} | MRR | Recall@{k} | Precision@{k} | 平均延迟(ms) |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for metrics in metrics_list:
        lines.append(
            f"| {metrics.label} | {metrics.queries} | {metrics.hit_at_k:.4f} | "
            f"{metrics.mrr:.4f} | {metrics.recall_at_k:.4f} | "
            f"{metrics.precision_at_k:.4f} | {metrics.avg_latency_ms:.1f} |"
        )
    lines.append("")
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="检索层对比实验（分块策略 + 检索三档）",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--data", help="语料目录（默认使用内置示例）")
    parser.add_argument("--qa", help="评测集 jsonl/json（默认使用内置示例）")
    parser.add_argument("--workdir", default="eval/_work", help="工作目录（索引与临时文件）")
    parser.add_argument("--output", default="eval/results/retrieval_comparison.json",
                        help="结果输出路径")
    parser.add_argument("--chunk-size", type=int, default=512, help="建索引用的 chunk_size")
    parser.add_argument("--chunk-overlap", type=int, default=50)
    parser.add_argument("--chunk-sizes", type=int, nargs="+", default=[256, 512, 1024],
                        help="表1 中对比的 chunk_size 取值")
    parser.add_argument("--top-k", type=int, default=20, help="初检候选数")
    parser.add_argument("--top-n", type=int, default=5, help="重排后返回数（即评测的 k）")
    parser.add_argument("--embedder", default=None,
                        help="Embedding 模型名（默认取配置 settings.model.embedding_model）")
    parser.add_argument("--embedder-prefer", choices=["local", "ollama", "hash", "remote"],
                        help="强制指定 Embedding 后端")
    parser.add_argument("--semantic-split", action="store_true",
                        help="语义切分使用 Embedding（需语义模型才有意义）")
    parser.add_argument("--rebuild", action="store_true", help="忽略增量，强制重建索引")
    args = parser.parse_args(argv)

    output = run_experiment(args)
    return 0 if "error" not in output else 1


if __name__ == "__main__":
    raise SystemExit(main())
