"""真实语义模型 + GPU 的后端功能验证。

与 ``scripts/verify_backend.py``（离线降级链路验证）的区别：本脚本使用
**真实 bge 语义模型与交叉编码器**，在 GPU 上跑通并按方案口径测指标。

覆盖内容：

1. 设备与依赖自检（GPU 型号、显存、精度）
2. 真实 Embedding：语义泛化能力验证（同义不同词能否匹配）
3. 真实交叉编码器重排：相关性排序能力
4. GPU vs CPU 推理速度对比（**实测硬件可行性**）
5. 检索三档对比：纯向量 → 混合（+BM25+RRF）→ 混合+Rerank
6. 分块策略对比
7. 完整 RAG 链路（引用溯源 + 三级降级）

前置条件（模型未就绪时脚本会给出明确提示）：

.. code-block:: bash

    python -m scripts.fetch_models --small      # 下载模型（约 1.2GB）
    python scripts/verify_backend_gpu.py

用法::

    python scripts/verify_backend_gpu.py
    python scripts/verify_backend_gpu.py --embedder BAAI/bge-large-zh-v1.5 --download
    python scripts/verify_backend_gpu.py --skip-speed-test      # 跳过 CPU 对比（较慢）
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
import time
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


def _early_endpoint() -> str:
    """在导入 huggingface_hub 之前定好模型源（该库在 import 时绑定 HF_ENDPOINT）。"""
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

from src.generation import (  # noqa: E402
    ExtractiveGenerator,
    RagConfig,
    RagPipeline,
    RequestLogger,
    build_llm_client,
)
from src.ingestion import compare_strategies, load_batch, split_documents  # noqa: E402
from src.models import Chunk  # noqa: E402
from src.retrieval import (  # noqa: E402
    PRESETS,
    Indexer,
    TransformersCrossEncoderReranker,
    TransformersEmbedder,
    build_reranker,
    build_retriever,
    build_vector_store,
    compare_metrics,
    device_report,
    evaluate_queries,
    model_available_locally,
    reciprocal_rank_fusion,
)
#: 合成语料生成器在 scripts/ 下（它被本脚本真实依赖：GPU 验证需要不依赖真实 PDF 的输入）
sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_corpus import CORPUS, DIRECTION, write_corpus  # noqa: E402


def section(title: str) -> None:
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}")


def check_models(embedder: str, reranker: str) -> Tuple[bool, List[str]]:
    missing = [m for m in (embedder, reranker) if m and not model_available_locally(m)]
    return not missing, missing


def semantic_probe(embedder: Any, pairs: Sequence[Tuple[str, str, str]]) -> List[Dict[str, Any]]:
    """语义泛化探测：给定 (锚句, 同义改写, 无关句) 三元组，比较两组相似度。

    这是**哈希特征向量做不到的事**：字面不同的同义表达应当比无关句更相似。
    能通过这一项，才说明用的是真正的语义模型而非词形匹配。
    """
    results = []
    for anchor, paraphrase, unrelated in pairs:
        vectors = embedder.encode([anchor, paraphrase, unrelated])
        import numpy as np

        similar = float(np.dot(vectors[0], vectors[1]))
        different = float(np.dot(vectors[0], vectors[2]))
        results.append({
            "anchor": anchor,
            "paraphrase": paraphrase,
            "unrelated": unrelated,
            "sim_paraphrase": round(similar, 4),
            "sim_unrelated": round(different, 4),
            "passed": similar > different,
            "margin": round(similar - different, 4),
        })
    return results


def speed_test(embedder_model: str, reranker_model: str, texts: Sequence[str],
               query: str) -> Dict[str, Any]:
    """GPU vs CPU 推理速度对比。"""
    report: Dict[str, Any] = {}

    for device in ("cuda", "cpu"):
        entry: Dict[str, Any] = {}
        try:
            started = time.perf_counter()
            embedder = TransformersEmbedder(embedder_model, device=device, batch_size=16)
            load_ms = (time.perf_counter() - started) * 1000

            embedder.encode([query])                      # 预热
            started = time.perf_counter()
            embedder.encode(list(texts))
            embed_ms = (time.perf_counter() - started) * 1000

            entry["embedder"] = {
                "load_ms": round(load_ms, 1),
                "encode_ms": round(embed_ms, 1),
                "texts_per_sec": round(len(texts) / max(embed_ms / 1000, 1e-6), 1),
                "fp16": getattr(embedder, "_use_fp16", False),
            }
            embedder.unload()

            started = time.perf_counter()
            reranker = TransformersCrossEncoderReranker(reranker_model, device=device,
                                                        batch_size=8)
            rerank_load_ms = (time.perf_counter() - started) * 1000
            entry["reranker"] = {"load_ms": round(rerank_load_ms, 1)}
        except Exception as exc:
            entry["error"] = f"{type(exc).__name__}: {exc}"
        report[device] = entry

    if "embedder" in report.get("cuda", {}) and "embedder" in report.get("cpu", {}):
        gpu = report["cuda"]["embedder"]["encode_ms"]
        cpu = report["cpu"]["embedder"]["encode_ms"]
        report["speedup"] = round(cpu / max(gpu, 1e-6), 2)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="真实语义模型 + GPU 后端验证")
    parser.add_argument("--embedder", default="BAAI/bge-small-zh-v1.5")
    parser.add_argument("--reranker", default="BAAI/bge-reranker-base")
    # 4GB 显存机器上实测可整模型驻留的是 1.5B；无 GPU（纯 CPU）时更应该用小模型。
    # 默认保留方案原文的 7b，便于与原报告对照；换机器时用这个参数覆盖即可。
    parser.add_argument("--llm-model", default="qwen2.5:7b",
                        help="Ollama 模型名（显存/算力受限时改用 qwen2.5:1.5b）")
    parser.add_argument("--chunk-size", type=int, default=512)
    parser.add_argument("--download", action="store_true",
                        help="模型不在本地时允许联网下载")
    parser.add_argument("--skip-speed-test", action="store_true",
                        help="跳过 GPU/CPU 对比（CPU 推理较慢）")
    parser.add_argument("--keep-workdir", action="store_true")
    args = parser.parse_args()

    print("=" * 78)
    print("后端功能验证 · 真实语义模型 + GPU")
    print("=" * 78)

    # ---------------- 0. 环境自检 ---------------- #
    report = device_report()
    print(f"\n模型源      : {ENDPOINT}")
    print(f"推理设备    : {report['device']}"
          + (f"（{report['gpu']}，{report['vram_gb']} GB，计算能力 {report.get('compute_capability')}）"
             if report.get("gpu") else "（CPU）"))
    print(f"torch       : {report['torch']} ｜ CUDA {report['cuda']}")
    print(f"transformers: {report['transformers']}")
    print(f"Embedding   : {args.embedder}")
    print(f"Reranker    : {args.reranker}")

    ready, missing = check_models(args.embedder, args.reranker)
    if not ready:
        print(f"\n⚠ 以下模型不在本地缓存：{missing}")
        print("  请先下载：python -m scripts.fetch_models --small")
        if not args.download:
            return 1
        print("  （--download 已指定，将尝试联网下载…）")

    workdir = Path(tempfile.mkdtemp(prefix="gpu_verify_"))
    try:
        # ---------------- 1. 语料 ---------------- #
        section("1 · 评测语料（模块五 5.5.1）")
        raw = workdir / "raw"
        write_corpus(raw)
        report_load = load_batch([raw])
        print(f"研究方向：{DIRECTION}")
        print(report_load.summary())
        total_chars = sum(d.char_count for d in report_load.documents)
        print(f"语料规模：{len(report_load.documents)} 篇，共 {total_chars} 字符")
        if total_chars < 20000:
            print("  提示：语料偏小（<20k 字符），三档检索指标可能饱和。")
            print("        真实评测请替换为 10-20 篇完整论文。")

        # ---------------- 2. 真实 Embedding ---------------- #
        section("2 · 真实语义 Embedding（模块一 5.1.3）")
        started = time.perf_counter()
        embedder = TransformersEmbedder(
            args.embedder,
            device=None,
            batch_size=16,
            use_fp16=True,
            local_files_only=not args.download,
        )
        load_s = time.perf_counter() - started
        info = embedder.describe()
        print(f"加载完成：{load_s:.1f}s ｜ 维度 {embedder.dimension} ｜ 设备 {info['device']}"
              f" ｜ fp16 {info['fp16']} ｜ 池化 {info['pooling']}")
        print(f"本机语义模型能力：is_semantic={embedder.is_semantic}")

        probe = semantic_probe(embedder, [
            ("这篇论文用了什么数据集", "该工作是在哪个数据集上评估的", "合同法规定的违约责任条款"),
            ("注意力机制的作用", "self-attention 能带来什么效果", "混凝土抗压强度的测试方法"),
            ("过拟合怎么缓解", "如何避免模型在训练集上表现过好", "光合作用中二氧化碳的固定过程"),
            ("扩散模型的采样速度", "生成一张图片需要多少步去噪", "唐朝诗人的生平与创作风格"),
        ])
        print(f"\n{'锚点问题':<20}{'同义改写相似度':>16}{'无关句相似度':>14}{'差值':>10}{'判定':>8}")
        print("-" * 70)
        passed = 0
        for item in probe:
            passed += int(item["passed"])
            print(f"{item['anchor']:<20}{item['sim_paraphrase']:>16.4f}"
                  f"{item['sim_unrelated']:>14.4f}{item['margin']:>10.4f}"
                  f"{'✓' if item['passed'] else '✗':>8}")
        print(f"\n语义泛化通过率：{passed}/{len(probe)}"
              f"（哈希 Embedding 在此项会大幅失败，这是判断'是否真的语义检索'的关键）")

        # ---------------- 3. 真实交叉编码器 ---------------- #
        section("3 · 真实交叉编码器重排（模块一 5.1.4）")
        started = time.perf_counter()
        reranker = TransformersCrossEncoderReranker(
            args.reranker, device=None, batch_size=8, use_fp16=True,
            local_files_only=not args.download,
        )
        print(f"加载完成：{time.perf_counter() - started:.1f}s ｜ 设备 {reranker.device}")

        from src.models import RetrievedChunk

        candidates = [
            RetrievedChunk(chunk=Chunk(chunk_id="c1", text="DDIM 在 50 步内生成质量接近的图像，采样速度提升约 20 倍。"), rank=1),
            RetrievedChunk(chunk=Chunk(chunk_id="c2", text="扩散模型在图像生成任务上取得了突破。"), rank=2),
            RetrievedChunk(chunk=Chunk(chunk_id="c3", text="Top-1 准确率用于评估图像分类性能。"), rank=3),
            RetrievedChunk(chunk=Chunk(chunk_id="c4", text="合同法违约责任条款的认定标准。"), rank=4),
        ]
        query = "如何加快扩散模型的采样速度？"
        started = time.perf_counter()
        ranked = reranker.rerank(query, candidates, top_n=4)
        rerank_ms = (time.perf_counter() - started) * 1000
        print(f"\n查询：{query}（重排耗时 {rerank_ms:.1f} ms）")
        for hit in ranked:
            print(f"  #{hit.rank} 分数={hit.score:.4f}  {hit.chunk.text[:42]}…")
        top_is_relevant = "采样" in ranked[0].chunk.text
        print(f"\nTop-1 是否为最相关文档：{'✓ 是' if top_is_relevant else '✗ 否'}")

        # ---------------- 4. GPU/CPU 速度 ---------------- #
        if not args.skip_speed_test:
            section("4 · GPU vs CPU 推理速度（实测硬件可行性）")
            texts = [d.text[:1000] for d in report_load.documents]
            speed = speed_test(args.embedder, args.reranker, texts, "注意力机制")
            for device in ("cuda", "cpu"):
                entry = speed.get(device, {})
                if "error" in entry:
                    print(f"  {device:>5}: {entry['error'][:70]}")
                    continue
                emb = entry.get("embedder", {})
                print(f"  {device:>5}: 加载 {emb.get('load_ms')} ms ｜ "
                      f"编码 {len(texts)} 段 {emb.get('encode_ms')} ms ｜ "
                      f"{emb.get('texts_per_sec')} 段/s ｜ fp16={emb.get('fp16')}")
            if "speedup" in speed:
                print(f"\n→ GPU 相对 CPU 加速比：{speed['speedup']}×")
            embedder.unload()
            reranker.unload()
            embedder = TransformersEmbedder(args.embedder, use_fp16=True,
                                            local_files_only=not args.download)

        # ---------------- 5. 检索三档对比 ---------------- #
        section("5 · 检索三档对比（模块一 5.1.4 核心实验）")
        store_dir = workdir / "vectorstore"
        indexer = Indexer(
            embedder=embedder,
            store=build_vector_store("faiss", directory=store_dir),
            strategy="recursive",
            chunk_size=args.chunk_size,
            chunk_overlap=50,
            store_directory=store_dir,
        )
        started = time.perf_counter()
        stats = indexer.index_paths([raw])
        index_ms = (time.perf_counter() - started) * 1000
        print(stats.summary())
        print(f"索引耗时：{index_ms:.0f} ms（含 {stats.chunks_total} 个块的向量化）")

        # 评测集：从语料构造问题，金标准为"包含答案关键短语的块"
        qa = _build_eval_set()
        chunks = indexer.store.all_chunks()
        gold: Dict[str, set] = {}
        for question, keywords, _kind in qa:
            matched = {c.chunk_id for c in chunks
                       if any(k.lower() in c.text.lower() for k in keywords)}
            if matched:
                gold[question] = matched
        print(f"评测集：{len(qa)} 条问题，{len(gold)} 条可定位金标准块")

        if gold:
            metrics_list = []
            for preset_name, preset in PRESETS.items():
                retriever = build_retriever(
                    preset=preset_name,
                    embedder=embedder,
                    store_backend="faiss",
                    store_directory=store_dir,
                    reranker_prefer=None if preset_name == "hybrid_rerank" else "none",
                    top_k=20,
                    top_n=5,
                )
                retriever.load(store_dir)
                print(f"  [{preset['label']}] 重排器={retriever.reranker.name}")
                predictions = [retriever.retrieve(q) for q in gold]
                metrics_list.append(
                    evaluate_queries(predictions, gold, k=5, label=preset["label"])
                )
            print()
            print(compare_metrics(metrics_list))

        # ---------------- 6. 分块策略对比 ---------------- #
        section("6 · 分块策略对比（模块一 5.1.2）")
        reference = max(report_load.documents, key=lambda d: d.char_count)
        rows = compare_strategies(reference, chunk_sizes=(256, 512, 1024),
                                  embedder=embedder)
        print(f"参考文档：{Path(reference.source).name}（{reference.char_count} 字符）\n")
        header = f"{'策略':<12}{'chunk_size':>11}{'块数':>7}{'平均字符':>10}{'平均Token':>11}"
        print(header)
        print("-" * len(header))
        for row in rows:
            print(f"{row.strategy:<12}{row.chunk_size:>11}{row.chunk_count:>7}"
                  f"{row.avg_chars:>10.1f}{row.avg_tokens:>11.1f}")

        # ---------------- 7. 完整 RAG 链路 ---------------- #
        section("7 · 完整 RAG 链路（模块二，真实语义检索 + 真实重排）")
        retriever = build_retriever(
            preset="hybrid_rerank", embedder=embedder,
            store_backend="faiss", store_directory=store_dir,
            top_k=20, top_n=5,
        )
        retriever.load(store_dir)

        llm = build_llm_client("auto", model=args.llm_model)
        print(f"生成后端：{llm.name}（可用={llm.is_available()}）")
        if not llm.is_available():
            print("  说明：本机未运行 Ollama，生成侧使用离线抽取式生成器。")
            print("        因此下文验证的是**检索 + 引用 + 降级链路**，")
            print("        答案质量（归纳/推理）需接入真实 LLM 后再评。")

        pipeline = RagPipeline(
            retriever=retriever,
            llm=llm,
            logger=RequestLogger(workdir / "logs" / "requests.jsonl"),
            cache_path=workdir / "cache" / "cache.json",
            config=RagConfig(max_context_tokens=2000),
        )

        for question in ["ViT 用了多大的 patch，在哪里预训练？",
                         "扩散模型采样慢怎么解决？",
                         "Swin Transformer 为什么用窗口注意力？"]:
            answer = pipeline.ask(question)
            print(f"\n问题：{question}")
            print(f"回答：{answer.answer[:220]}")
            print(f"引用：{[(c.index, c.label(), round(c.score, 3)) for c in answer.citations]}")
            print(f"指标：检索 {answer.metrics.retrieval_ms:.0f}ms ｜ "
                  f"生成 {answer.metrics.generation_ms:.0f}ms ｜ "
                  f"Top-1 分数 {answer.metrics.top_score:.4f} ｜ "
                  f"降级={answer.metrics.degraded or '无'}")

        section("8 · 检索质量自评（模块二 5.2.4）")
        print(pipeline.quality_report().summary())

        # ---------------- 汇总 ---------------- #
        section("验证完成 · 汇总")
        reranker_info = (
            reranker.describe() if hasattr(reranker, "describe") else {}
        )
        summary = {
            "device": report,
            "endpoint": ENDPOINT,
            "embedder": {"model": args.embedder, **embedder.describe()},
            "reranker": {"model": args.reranker, **reranker_info},
            "corpus": {"documents": len(report_load.documents), "chars": total_chars},
            "index": stats.to_dict(),
            "semantic_probe": {"passed": passed, "total": len(probe)},
            "retrieval_metrics": [m.to_dict() for m in metrics_list] if gold else [],
        }
        out = Path("eval/results/gpu_verification.json")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"验证结果已写入：{out}")
        print("\n结论：")
        print(f"  · 真实语义 Embedding 语义泛化：{passed}/{len(probe)} 通过")
        print(f"  · 真实交叉编码器 top-1 相关性判定：{'正确' if top_is_relevant else '错误'}")
        print("  · 注意：答案质量依赖生成模型，本机无 LLM，未评归纳与推理能力。")
        return 0
    finally:
        if args.keep_workdir:
            print(f"\n工作目录保留：{workdir}")
        else:
            shutil.rmtree(workdir, ignore_errors=True)


def _build_eval_set() -> List[Tuple[str, List[str], str]]:
    """构造检索评测集：(问题, 金标准关键词, 类型)。

    关键词取自语料原文，用于自动定位包含答案的文本块。
    """
    return [
        ("ViT 用了多大的 patch，在哪里预训练？", ["16×16", "ImageNet-21k"], "事实性"),
        ("Swin Transformer 的复杂度为什么是线性的？", ["局部窗口", "线性增长"], "推理性"),
        ("DETR 用什么算法做预测与真值的匹配？", ["匈牙利算法"], "事实性"),
        ("DINO 的教师网络参数怎么更新？", ["指数滑动平均"], "事实性"),
        ("CLIP 用什么损失训练？", ["InfoNCE"], "事实性"),
        ("MAE 的掩蔽比例是多少？", ["75%"], "事实性"),
        ("DDIM 能在多少步内生成？", ["50 步"], "事实性"),
        ("图像分类用什么指标？", ["Top-1", "Top-5"], "归纳性"),
        ("目标检测按尺寸怎么分档报告？", ["小、中、大"], "归纳性"),
        ("自监督学习用什么协议评估？", ["线性探测"], "归纳性"),
        ("patch 从 16 变成 8 会怎样？", ["序列长度变为 4 倍"], "推理性"),
        ("输入分辨率从 224 提到 384 的代价是什么？", ["2.6 倍"], "推理性"),
        ("扩散模型和 GAN 各自的缺点是什么？", ["模式坍塌", "采样成本"], "对比性"),
        ("Swin 和 ViT 做检测哪个更好？", ["47.2 AP", "44.5 AP"], "对比性"),
        ("对比学习和掩码重建的损失函数有什么不同？", ["InfoNCE", "MSE"], "对比性"),
        ("Swin 的窗口大小取多少？", ["7"], "事实性"),
        ("DETR 训练需要多少个 epoch？", ["500"], "事实性"),
        ("CIFAR-10 上 DDPM 的 FID 是多少？", ["3.17"], "事实性"),
    ]


if __name__ == "__main__":
    raise SystemExit(main())
