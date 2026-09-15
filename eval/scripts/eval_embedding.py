"""Embedding 模型对比实验（模块一 5.1.3「对比 bge-large-zh、m3e-base 的效果与速度」）。

对比维度（对应方案要求"效果与速度"）：

============  ==================================================================
维度           指标
============  质量   检索三档下的 Hit@5 / MRR / Recall@5 / Precision@5
效果   语义泛化探测（同义改写 vs 无关句的相似度差）
效果   相似度分布（判断固定阈值是否需要按模型校准）
速度   模型加载时间、向量化吞吐（段/s）
开销   向量维度、模型体积、显存占用
============  ==================================================================

用法::

    python -m eval.scripts.eval_embedding                       # 默认对比 small vs large
    python -m eval.scripts.eval_embedding --models BAAI/bge-small-zh-v1.5 BAAI/bge-large-zh-v1.5
    python -m eval.scripts.eval_embedding --include-hash        # 把离线哈希作为下界基线

⚠ 显存提示：4GB 显存下逐个加载模型（脚本已按顺序加载并释放），
   不要把多个大模型同时驻留显存。
"""

from __future__ import annotations

import argparse
import gc
import json
import shutil
import statistics
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _early_endpoint() -> str:
    import os

    if os.environ.get("HF_ENDPOINT"):
        return os.environ["HF_ENDPOINT"]
    import urllib.request

    for candidate in ("https://huggingface.co", "https://hf-mirror.com"):
        try:
            urllib.request.urlopen(candidate, timeout=3)
            os.environ["HF_ENDPOINT"] = candidate
            return candidate
        except Exception:
            continue
    os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
    return os.environ["HF_ENDPOINT"]


ENDPOINT = _early_endpoint()

from eval.scripts.make_corpus import DIRECTION, write_corpus  # noqa: E402
from src.ingestion import load_batch  # noqa: E402
from src.retrieval import (  # noqa: E402
    PRESETS,
    HashEmbedder,
    Indexer,
    build_retriever,
    build_vector_store,
    compare_metrics,
    device_report,
    evaluate_queries,
    get_embedder,
    model_available_locally,
)

#: 默认对比的模型（small 为已验证可用的小模型，large 为方案推荐）
DEFAULT_MODELS = ["BAAI/bge-small-zh-v1.5", "BAAI/bge-large-zh-v1.5"]

#: 语义泛化探测三元组：(锚点, 同义改写, 无关句)
SEMANTIC_PROBES: List[Tuple[str, str, str]] = [
    ("这篇论文用了什么数据集", "该工作是在哪个数据集上评估的", "合同法规定的违约责任条款"),
    ("注意力机制的作用", "self-attention 能带来什么效果", "混凝土抗压强度的测试方法"),
    ("过拟合怎么缓解", "如何避免模型在训练集上表现过好", "光合作用中二氧化碳的固定过程"),
    ("扩散模型的采样速度", "生成一张图片需要多少步去噪", "唐朝诗人的生平与创作风格"),
    ("目标检测用什么指标", "检测任务怎么衡量精度", "水电站大坝的混凝土浇筑工艺"),
    ("自监督学习怎么评估", "无标签预训练的效果如何衡量", "茶叶的采摘与烘焙流程"),
    ("Swin 为什么用窗口注意力", "移动窗口机制解决了什么问题", "城市轨道交通的客流预测模型"),
    ("输入分辨率提高有什么代价", "把图像放大到 384 会带来什么影响", "葡萄酒的发酵温度控制"),
]


def build_eval_set() -> List[Tuple[str, List[str]]]:
    """检索评测集：(问题, 金标准关键词)。关键词取自语料原文。"""
    return [
        ("ViT 用了多大的 patch，在哪里预训练？", ["16×16", "ImageNet-21k"]),
        ("Swin Transformer 的复杂度为什么是线性的？", ["局部窗口", "线性增长"]),
        ("DETR 用什么算法做预测与真值的匹配？", ["匈牙利算法"]),
        ("DINO 的教师网络参数怎么更新？", ["指数滑动平均"]),
        ("CLIP 用什么损失训练？", ["InfoNCE"]),
        ("MAE 的掩蔽比例是多少？", ["75%"]),
        ("DDIM 能在多少步内生成？", ["50 步"]),
        ("图像分类用什么指标？", ["Top-1", "Top-5"]),
        ("目标检测按尺寸怎么分档报告？", ["小、中、大"]),
        ("自监督学习用什么协议评估？", ["线性探测"]),
        ("patch 从 16 变成 8 会怎样？", ["序列长度变为 4 倍"]),
        ("输入分辨率从 224 提到 384 的代价是什么？", ["2.6 倍"]),
        ("扩散模型和 GAN 各自的缺点是什么？", ["模式坍塌", "采样成本"]),
        ("Swin 和 ViT 做检测哪个更好？", ["47.2 AP", "44.5 AP"]),
        ("对比学习和掩码重建的损失函数有什么不同？", ["InfoNCE", "MSE"]),
        ("Swin 的窗口大小取多少？", ["7"]),
        ("DETR 训练需要多少个 epoch？", ["500"]),
        ("CIFAR-10 上 DDPM 的 FID 是多少？", ["3.17"]),
    ]


def semantic_probe(embedder: Any) -> Dict[str, Any]:
    """语义泛化探测：同义改写的相似度应高于无关句。"""
    import numpy as np

    rows: List[Dict[str, Any]] = []
    passed = 0
    for anchor, paraphrase, unrelated in SEMANTIC_PROBES:
        vectors = embedder.encode([anchor, paraphrase, unrelated])
        sim_para = float(np.dot(vectors[0], vectors[1]))
        sim_unrel = float(np.dot(vectors[0], vectors[2]))
        ok = sim_para > sim_unrel
        passed += int(ok)
        rows.append({
            "anchor": anchor,
            "sim_paraphrase": round(sim_para, 4),
            "sim_unrelated": round(sim_unrel, 4),
            "margin": round(sim_para - sim_unrel, 4),
            "passed": ok,
        })
    margins = [r["margin"] for r in rows]
    return {
        "passed": passed,
        "total": len(rows),
        "pass_rate": round(passed / len(rows), 4) if rows else 0.0,
        "margin_mean": round(statistics.fmean(margins), 4) if margins else 0.0,
        "rows": rows,
    }


def similarity_distribution(embedder: Any, sentences: Sequence[str]) -> Dict[str, Any]:
    """语料内两两相似度分布。

    用途：判断"低相关阈值"与"缓存阈值"能否跨模型通用。
    若两个模型的分布差异明显，就不能用同一组固定阈值。
    """
    import numpy as np

    vectors = embedder.encode(list(sentences))
    sims: List[float] = []
    for i in range(len(vectors)):
        for j in range(i + 1, len(vectors)):
            sims.append(float(np.dot(vectors[i], vectors[j])))
    if not sims:
        return {}
    array = np.asarray(sims, dtype="float32")
    return {
        "pairs": len(sims),
        "mean": round(float(array.mean()), 4),
        "median": round(float(np.median(array)), 4),
        "p10": round(float(np.percentile(array, 10)), 4),
        "p90": round(float(np.percentile(array, 90)), 4),
        "p99": round(float(np.percentile(array, 99)), 4),
        "max": round(float(array.max()), 4),
        "above_0.92_ratio": round(float((array > 0.92).mean()), 4),
    }


def model_footprint(embedder: Any) -> Optional[float]:
    """统计当前模型自身占用的显存（MB）。

    注意：不能用 ``torch.cuda.max_memory_allocated()`` —— 那是**进程峰值**，
    会被此前加载过的其它模型（如交叉编码器）污染，得出与模型体积无关的数字。
    这里直接累加模型参数的字节数，得到与模型体积一致的可解释值。
    """
    try:
        model = getattr(embedder, "_model", None)
        if model is None:
            return None
        total = sum(p.numel() * p.element_size() for p in model.parameters())
        return round(total / 1024 ** 2, 1)
    except Exception:
        return None


def evaluate_model(
    name: str,
    *,
    corpus_dir: Path,
    workdir: Path,
    chunk_size: int,
    k: int,
    with_hash: bool,
) -> Dict[str, Any]:
    """对单个 Embedding 模型跑完整评测。"""
    gc.collect()

    result: Dict[str, Any] = {"model": name}
    print(f"\n{'─' * 78}\n模型：{name}\n{'─' * 78}")

    # ---- 加载 ----
    started = time.perf_counter()
    try:
        if name == "hash":
            embedder = HashEmbedder(dimension=1024)
        else:
            embedder = get_embedder(name, prefer="transformers", allow_download=False,
                                    use_fp16=True, batch_size=16)
    except Exception as exc:
        print(f"  加载失败：{type(exc).__name__}: {exc}")
        return {**result, "error": str(exc)}
    load_s = time.perf_counter() - started

    result["dimension"] = embedder.dimension
    result["is_semantic"] = embedder.is_semantic
    result["load_seconds"] = round(load_s, 2)
    result["model_size_mb"] = model_footprint(embedder)
    device = getattr(embedder, "device", "cpu")
    print(f"  加载 {load_s:.2f}s ｜ 维度 {embedder.dimension} ｜ 设备 {device} "
          f"｜ 语义模型 {embedder.is_semantic} ｜ 参数显存 {result['model_size_mb']} MB")

    # ---- 语义泛化 ----
    probe = semantic_probe(embedder)
    result["semantic_probe"] = {k2: v for k2, v in probe.items() if k2 != "rows"}
    print(f"  语义泛化：{probe['passed']}/{probe['total']} 通过"
          f"（平均差值 {probe['margin_mean']:+.4f}）")

    # ---- 语料与索引 ----
    docs = load_batch([corpus_dir]).documents
    store_dir = workdir / f"store_{Path(name).name}"
    indexer = Indexer(
        embedder=embedder,
        store=build_vector_store("faiss", directory=store_dir),
        strategy="recursive",
        chunk_size=chunk_size,
        chunk_overlap=50,
        store_directory=store_dir,
    )
    started = time.perf_counter()
    stats = indexer.index_paths([corpus_dir])
    index_ms = (time.perf_counter() - started) * 1000
    texts_count = stats.chunks_added or len(indexer.store.all_chunks())
    result["index"] = {
        "chunks": stats.chunks_total,
        "elapsed_ms": round(index_ms, 1),
        "chunks_per_sec": round(texts_count / max(index_ms / 1000, 1e-6), 1),
    }
    print(f"  索引 {stats.chunks_total} 块，{index_ms:.0f} ms"
          f"（{result['index']['chunks_per_sec']} 块/s）")

    # ---- 相似度分布 ----
    sample_texts = [c.text for c in indexer.store.all_chunks()][:40]
    if len(sample_texts) >= 3:
        dist = similarity_distribution(embedder, sample_texts)
        result["similarity_distribution"] = dist
        print(f"  语料内相似度：中位 {dist['median']} P90 {dist['p90']} "
              f"最高 {dist['max']} ｜ 高于 0.92 的比例 {dist['above_0.92_ratio']}")

    # ---- 编码吞吐（单独计时，排除索引开销） ----
    batch = sample_texts[:32] if sample_texts else ["测试文本"]
    embedder.encode([batch[0]])                      # 预热
    started = time.perf_counter()
    embedder.encode(batch)
    encode_ms = (time.perf_counter() - started) * 1000
    result["encoding"] = {
        "texts": len(batch),
        "elapsed_ms": round(encode_ms, 1),
        "texts_per_sec": round(len(batch) / max(encode_ms / 1000, 1e-6), 1),
    }
    print(f"  编码 {len(batch)} 段 {encode_ms:.1f} ms ｜ "
          f"{result['encoding']['texts_per_sec']} 段/s")

    # ---- 检索三档 ----
    docs_all = indexer.store.all_chunks()
    qa = build_eval_set()
    gold: Dict[str, set] = {}
    for question, keywords in qa:
        matched = {c.chunk_id for c in docs_all
                   if any(kw.lower() in c.text.lower() for kw in keywords)}
        if matched:
            gold[question] = matched
    result["eval_set"] = {"questions": len(qa), "resolvable": len(gold)}

    metrics_list = []
    if gold:
        for preset_name, preset in PRESETS.items():
            retriever = build_retriever(
                preset=preset_name,
                embedder=embedder,
                store_backend="faiss",
                store_directory=store_dir,
                reranker_prefer=None if preset_name == "hybrid_rerank" else "none",
                top_k=20,
                top_n=k,
            )
            retriever.load(store_dir)
            predictions = [retriever.retrieve(q) for q in gold]
            metrics_list.append(
                evaluate_queries(predictions, gold, k=k, label=preset["label"])
            )
        result["retrieval"] = [m.to_dict() for m in metrics_list]

    result["_metrics"] = metrics_list          # 供汇总打印使用（不写入 JSON）

    # ---- 释放 ----
    if hasattr(embedder, "unload"):
        embedder.unload()
    del embedder, indexer
    gc.collect()
    return result


def render_markdown(results: Sequence[Dict[str, Any]], k: int) -> str:
    lines = [
        "# Embedding 模型对比实验结果",
        "",
        f"- 研究方向：{DIRECTION}",
        f"- 评测取 Top-{k}",
        f"- 模型源：{ENDPOINT}",
        "",
        "## 综合对比",
        "",
        "| 模型 | 维度 | 语义模型 | 语义泛化 | 加载(s) | 编码(段/s) | 索引(块/s) | 参数显存(MB) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in results:
        if "error" in r:
            lines.append(f"| {r['model']} | — | — | 加载失败 | — | — | — | — |")
            continue
        probe = r.get("semantic_probe", {})
        lines.append(
            f"| {r['model']} | {r.get('dimension')} | {r.get('is_semantic')} | "
            f"{probe.get('passed')}/{probe.get('total')} | {r.get('load_seconds')} | "
            f"{r.get('encoding', {}).get('texts_per_sec')} | "
            f"{r.get('index', {}).get('chunks_per_sec')} | {r.get('model_size_mb')} |"
        )

    lines += [
        "",
        f"## 检索质量（Hit@{k} / MRR / Recall@{k}）",
        "",
        "| 模型 | 配置 | " + f"Hit@{k} | MRR | Recall@{k} | Precision@{k} | 延迟(ms) |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in results:
        if "error" in r:
            continue
        for m in r.get("retrieval", []):
            lines.append(
                f"| {r['model']} | {m['label']} | {m[f'hit@{k}']:.4f} | {m['mrr']:.4f} | "
                f"{m[f'recall@{k}']:.4f} | {m[f'precision@{k}']:.4f} | {m['avg_latency_ms']} |"
            )

    lines += ["", "## 相似度分布（判断阈值能否跨模型通用）", "",
              "| 模型 | 中位 | P90 | P99 | 最高 | 高于0.92比例 |",
              "| --- | --- | --- | --- | --- | --- |"]
    for r in results:
        dist = r.get("similarity_distribution")
        if not dist:
            continue
        lines.append(
            f"| {r['model']} | {dist['median']} | {dist['p90']} | {dist['p99']} | "
            f"{dist['max']} | {dist['above_0.92_ratio']} |"
        )
    lines.append("")
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Embedding 模型对比实验")
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--include-hash", action="store_true",
                        help="额外把离线哈希 Embedding 作为下界基线")
    parser.add_argument("--chunk-size", type=int, default=512)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--output", default="eval/results/embedding_comparison.json")
    parser.add_argument("--keep-workdir", action="store_true")
    args = parser.parse_args(argv)

    print("=" * 78)
    print("Embedding 模型对比实验（模块一 5.1.3 模型选型）")
    print("=" * 78)

    report = device_report()
    print(f"\n设备：{report['device']}"
          + (f"（{report['gpu']}，{report['vram_gb']} GB）" if report.get("gpu") else ""))
    print(f"模型源：{ENDPOINT}")

    models = list(args.models)
    if args.include_hash:
        models.append("hash")

    ready = [m for m in models if m == "hash" or model_available_locally(m)]
    missing = [m for m in models if m not in ready]
    if missing:
        print(f"\n⚠ 以下模型不在本地，将被跳过：{missing}")
        print("  下载：python -m scripts.fetch_models --embedder <模型名>")
    if not ready:
        print("\n没有可用模型，退出。")
        return 1
    print(f"参与对比：{ready}")

    workdir = Path(tempfile.mkdtemp(prefix="embed_cmp_"))
    try:
        corpus_dir = workdir / "raw"
        write_corpus(corpus_dir)

        results: List[Dict[str, Any]] = []
        for name in ready:
            results.append(evaluate_model(
                name, corpus_dir=corpus_dir, workdir=workdir,
                chunk_size=args.chunk_size, k=args.top_k, with_hash=args.include_hash,
            ))

        # ---- 汇总 ----
        print(f"\n{'=' * 78}\n对比汇总\n{'=' * 78}")
        header = (f"{'模型':<28}{'维度':>6}{'语义':>7}{'泛化':>7}"
                  f"{'加载s':>8}{'编码段/s':>10}")
        print("\n" + header)
        print("-" * 72)
        for r in results:
            if "error" in r:
                print(f"{r['model']:<28}  加载失败：{r['error'][:40]}")
                continue
            probe = r.get("semantic_probe", {})
            overview = f"{probe.get('passed', 0)}/{probe.get('total', 0)}"
            print(f"{r['model']:<28}{r.get('dimension'):>6}"
                  f"{str(r.get('is_semantic')):>7}{overview:>7}"
                  f"{r.get('load_seconds'):>8}"
                  f"{r.get('encoding', {}).get('texts_per_sec'):>10}")

        for r in results:
            if r.get("_metrics"):
                print(f"\n【{r['model']}】检索质量：")
                print(compare_metrics(r["_metrics"]))

        # ---- 结论 ----
        semantic_results = [r for r in results
                            if r.get("semantic_probe") and "error" not in r]
        if len(semantic_results) >= 2:
            best_probe = max(semantic_results,
                             key=lambda r: r["semantic_probe"].get("pass_rate", 0))
            best_speed = max(semantic_results,
                             key=lambda r: r.get("encoding", {}).get("texts_per_sec", 0))
            print(f"\n结论：")
            print(f"  · 语义泛化最好：{best_probe['model']}"
                  f"（{best_probe['semantic_probe']['passed']}/"
                  f"{best_probe['semantic_probe']['total']}）")
            print(f"  · 编码速度最快：{best_speed['model']}"
                  f"（{best_speed.get('encoding', {}).get('texts_per_sec')} 段/s）")
            dists = {r["model"]: r.get("similarity_distribution", {}) for r in semantic_results}
            medians = {m: d.get("median") for m, d in dists.items() if d}
            if medians:
                spread = max(medians.values()) - min(medians.values())
                print(f"  · 语料内相似度中位数差异：{spread:.4f}"
                      f"（{medians}）→ "
                      + ("阈值需要按模型校准" if spread > 0.05 else "阈值可跨模型通用"))

        output = {
            "direction": DIRECTION,
            "endpoint": ENDPOINT,
            "device": report,
            "top_k": args.top_k,
            "chunk_size": args.chunk_size,
            # 剔除仅供打印的内部字段
            "results": [{k2: v for k2, v in r.items() if not k2.startswith("_")}
                        for r in results],
        }
        out_file = Path(args.output)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_file.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
        md_file = out_file.with_suffix(".md")
        md_file.write_text(render_markdown(results, args.top_k), encoding="utf-8")
        print(f"\n结果已写入：{out_file}")
        print(f"Markdown 表格：{md_file}")
        return 0
    finally:
        if args.keep_workdir:
            print(f"工作目录保留：{workdir}")
        else:
            shutil.rmtree(workdir, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
