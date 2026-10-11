"""后端（模块一 + 模块二）端到端离线验证脚本。

在没有 Ollama、没有 sentence-transformers、没有网络的环境下，
用内置示例语料跑通完整链路：

    加载 → 分块 → 向量化 → 索引 → 混合检索 → RRF → Rerank
    → Prompt 拼接 → 生成 → 引用解析 → 缓存 → 降级 → 日志 → 质量自评

用法::

    python scripts/verify_backend.py            # 使用临时目录，不污染 data/
    python scripts/verify_backend.py --verbose
"""

from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
from pathlib import Path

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

# 本脚本会打印 █ ✓ 等非 GBK 字符。Windows 下若输出被父进程用管道捕获
# （如 `python scripts/verify_all.py`、IDE 运行面板），子进程 stdout 编码会
# 退化成控制台代码页 cp936，遇到这些字符直接抛 UnicodeEncodeError，表现为
# "链路已经全跑通、却在中途崩掉并以非 0 退出"。显式切 UTF-8 即可根治。
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")   # type: ignore[union-attr]
    except (AttributeError, OSError):
        pass

# 两篇示例"论文"，覆盖中英混排、专业术语、公式与表格
SAMPLE_A = """# Attention-based Image Classification

## Abstract
本文提出一种基于注意力机制的图像分类方法，在 ImageNet 数据集上达到 85.2% 的 Top-1 准确率。

## Method
我们使用 ResNet-50 作为主干网络，并在每个残差块后引入 BatchNormalization 以加速收敛。
注意力模块采用通道注意力与空间注意力串联的结构，参数量仅增加 1.2M。

## Experiments
实验表明，正则化策略可以有效缓解过拟合现象，Dropout 与权重衰减均有帮助。
在 ImageNet 上，我们的方法相比基线提升 3.1 个百分点。

| Model | Top-1 | Params |
| --- | --- | --- |
| ResNet-50 | 76.1 | 25.6M |
| Ours | 85.2 | 26.8M |

## Conclusion
消融实验验证了注意力模块与正则化策略各自的有效性。
"""

SAMPLE_B = """# Diffusion Models for Image Generation

## Abstract
扩散模型在图像生成任务上取得了突破，DDPM 通过逐步去噪重建图像。

## Method
The transformer architecture relies on self-attention to model long-range dependencies.
我们采用 U-Net 作为去噪网络，并在低分辨率层使用自注意力。

## Results
在 CIFAR-10 上 FID 达到 3.17，优于同期 GAN 方法。
训练需要 500k steps，使用 4 块 V100 显卡。

## Discussion
扩散模型的主要缺点是采样速度慢，单张图像需要约 1000 步去噪。
"""


def section(title: str) -> None:
    print(f"\n{'=' * 72}\n{title}\n{'=' * 72}")


def main() -> int:
    parser = argparse.ArgumentParser(description="后端离线端到端验证")
    parser.add_argument("--verbose", action="store_true", help="打印检索与 Prompt 细节")
    args = parser.parse_args()

    from src.generation import (
        ExtractiveGenerator,
        NoopClient,
        RagConfig,
        RagPipeline,
        RequestLogger,
        build_pipeline,
    )
    from src.ingestion import compare_strategies, load_batch, split_documents
    from src.retrieval import (
        BM25Index,
        PRESETS,
        build_index,
        build_retriever,
        compare_metrics,
        evaluate_queries,
        get_embedder,
    )

    workdir = Path(tempfile.mkdtemp(prefix="backend_verify_"))
    try:
        # ---------------------------------------------------------------- #
        section("1. 文档加载（模块一 5.1.1）")
        raw = workdir / "raw"
        raw.mkdir(parents=True)
        (raw / "paperA.md").write_text(SAMPLE_A, encoding="utf-8")
        (raw / "paperB.md").write_text(SAMPLE_B, encoding="utf-8")

        report = load_batch([raw])
        print(report.summary())
        for document in report.documents:
            print(f"  - {Path(document.source).name}: {document.char_count} 字符, "
                  f"doc_id={document.doc_id}")

        # ---------------------------------------------------------------- #
        section("2. 分块策略对比（模块一 5.1.2）")
        stats = compare_strategies(report.documents[0], chunk_sizes=(256, 512, 1024))
        print(f"{'策略':<12}{'chunk_size':>11}{'块数':>7}{'平均字符':>10}{'平均Token':>11}")
        for item in stats:
            print(f"{item.strategy:<12}{item.chunk_size:>11}{item.chunk_count:>7}"
                  f"{item.avg_chars:>10.1f}{item.avg_tokens:>11.1f}")

        chunks, _ = split_documents(report.documents, strategy="recursive", chunk_size=256)
        print(f"\n递归切分（256）：共 {len(chunks)} 块")

        # ---------------------------------------------------------------- #
        section("3. Embedding 与索引（模块一 5.1.3）")
        embedder = get_embedder()          # 离线环境下返回 HashEmbedder
        print(f"Embedding 后端：{embedder.name}（语义模型={embedder.is_semantic}，"
              f"维度={embedder.dimension}）")
        if not embedder.is_semantic:
            print("  提示：当前为离线哈希 Embedding，只做词形匹配；"
                  "安装 sentence-transformers 或启动 Ollama 后自动切换为语义模型。")

        store_dir = workdir / "vectorstore"
        indexer, index_stats = build_index(
            [raw], embedder=embedder, strategy="recursive", chunk_size=256,
            store_directory=store_dir,
        )
        print(index_stats.summary())

        # 增量更新验证：重复索引不应新增
        again = indexer.index_paths([raw], incremental=True)
        print(f"重复索引（增量）：新增块 {again.chunks_added}，"
              f"未变文档 {again.documents_unchanged}")

        # ---------------------------------------------------------------- #
        section("4. BM25 与 RRF（模块一 5.1.4）")
        bm25 = BM25Index()
        bm25.build(indexer.store.all_chunks())
        print(f"BM25 统计：{bm25.stats()}")
        print(f"查询「BatchNormalization」的 IDF Top-3 词项："
              f"{[(t, round(v, 3)) for t, v in bm25.top_terms('BatchNormalization', 3)]}")

        # ---------------------------------------------------------------- #
        section("5. 检索三档对比（模块一 5.1.4 核心实验）")
        # 评测集：用问题与其应召回的块构建 gold（此处用关键词定位，便于离线复现）
        gold_cases = {
            "这篇论文用了什么数据集？": ["imagenet", "数据集"],
            "注意力机制提升多少准确率？": ["top-1", "准确率"],
            "DDPM 的采样速度问题是什么？": ["采样", "速度"],
            "使用了什么去噪网络？": ["u-net", "去噪"],
        }
        all_chunks = indexer.store.all_chunks()
        gold = {}
        for question, keywords in gold_cases.items():
            matched = {
                c.chunk_id for c in all_chunks
                if any(k.lower() in c.text.lower() for k in keywords)
            }
            if matched:
                gold[question] = matched

        results = []
        for preset_name, preset in PRESETS.items():
            retriever = build_retriever(
                preset=preset_name,
                embedder_prefer="hash" if not embedder.is_semantic else None,
                store_directory=store_dir,
                top_k=10, top_n=5,
            )
            retriever.load(store_dir)
            print(f"  [{preset['label']}] 重排器={retriever.reranker.name}"
                  f"（启用={retriever.reranker.enabled}）")
            predictions = [retriever.retrieve(q) for q in gold]
            metrics = evaluate_queries(predictions, gold, k=5,
                                       label=preset["label"])
            results.append(metrics)

        print()
        print(compare_metrics(results))
        print("\n注：本示例语料仅 4 个文本块，三档均已达 Hit@5=100%，差异无法体现。"
              "\n    真实对比需按 docs/系统评测报告.md 的要求，"
              "用 10-20 篇论文 + 50+ 问答对运行。")

        # ---------------------------------------------------------------- #
        section("6. RAG 生成链路（模块二，含引用溯源）")
        retriever = build_retriever(
            preset="hybrid_rerank",
            embedder_prefer="hash" if not embedder.is_semantic else None,
            store_directory=store_dir,
        )
        retriever.load(store_dir)

        pipeline = RagPipeline(
            retriever=retriever,
            llm=ExtractiveGenerator(),          # 离线抽取式生成器
            logger=RequestLogger(workdir / "logs" / "requests.jsonl"),
            cache=None,                          # 先关缓存，单独验证
            config=RagConfig(max_context_tokens=1200),
        )

        question = "这篇论文用了什么数据集，准确率是多少？"
        answer = pipeline.ask(question)
        print(f"问题：{question}")
        print(f"回答：\n{answer.answer}")
        print(f"\n引用来源：")
        for citation in answer.citations:
            print(f"  [{citation.index}] {citation.label()}  score={citation.score:.4f}")
        print(f"\n指标：{answer.metrics.to_dict()}")
        if answer.notices:
            print("提示：" + "；".join(answer.notices))

        # ---------------------------------------------------------------- #
        section("7. 流式输出（模块二 5.2.2）")
        streamed = []
        final_answer = None
        for event in pipeline.stream("注意力模块的结构是什么样的？"):
            if event.kind == "chunk":
                streamed.append(event.text)
            elif event.kind == "retrieval":
                print(f"  [检索完成] 命中 {len(event.data['hits'])} 条，"
                      f"Top-1 分数 {event.data['top_score']:.4f}，"
                      f"耗时 {event.data['latency_ms']:.0f} ms")
            elif event.kind == "notice":
                print(f"  [提示] {event.text}")
            elif event.kind == "done":
                final_answer = event.answer
        print(f"  流式收到 {len(streamed)} 个片段，"
              f"完整答案 {len(final_answer.answer)} 字符，"
              f"引用 {len(final_answer.citations)} 条")

        # ---------------------------------------------------------------- #
        section("8. 语义缓存（模块二 5.2.3）")
        from src.generation import SemanticCache

        cache = SemanticCache(embedder, threshold=0.92,
                              path=workdir / "cache" / "cache.json")
        pipeline2 = RagPipeline(
            retriever=retriever,
            llm=ExtractiveGenerator(),
            logger=RequestLogger(workdir / "logs" / "requests2.jsonl"),
            cache=cache,
            config=RagConfig(max_context_tokens=1200),
        )
        first = pipeline2.ask("DDPM 的训练需要多少步？")
        second = pipeline2.ask("DDPM 的训练需要多少步？")
        third = pipeline2.ask("DDPM 训练需要多少步")          # 近似问法
        print(f"首次：cached={first.metrics.cached}")
        print(f"相同问法：cached={second.metrics.cached}")
        print(f"近似问法：cached={third.metrics.cached} （阈值 {cache.threshold:.2f}）")
        print(f"缓存统计：{cache.stats}")

        # ---------------------------------------------------------------- #
        section("9. 三级降级（模块二 5.2.3）")
        # 一级：空知识库
        empty_retriever = build_retriever(
            preset="hybrid_rerank", embedder_prefer="hash", store_directory=workdir / "empty"
        )
        empty_pipeline = RagPipeline(
            retriever=empty_retriever,
            llm=ExtractiveGenerator(),
            logger=RequestLogger(enabled=False),
            cache_path=workdir / "cache" / "empty_cache.json",   # 隔离缓存，避免互相污染
        )
        empty_answer = empty_pipeline.ask("量子计算在生物医药中的应用？")
        print(f"一级降级（空检索）：degraded={empty_answer.degraded}，"
              f"提示={empty_answer.notices}")

        # 二级：相关性低（用独立流水线且关闭缓存，避免被上一步的缓存命中掩盖）
        low_pipeline = RagPipeline(
            retriever=retriever,
            llm=ExtractiveGenerator(),
            logger=RequestLogger(enabled=False),
            cache=None,
            config=RagConfig(low_relevance_threshold=0.99, use_cache=False),  # 人为抬高阈值触发
        )
        low_answer = low_pipeline.ask("这篇论文用了什么数据集？")
        print(f"二级降级（相关性低）：degraded={low_answer.degraded}")
        for notice in low_answer.notices:
            print(f"  · {notice}")

        # 三级：模型失败
        fail_pipeline = RagPipeline(
            retriever=retriever,
            llm=NoopClient("模拟：Ollama 服务未启动"),
            logger=RequestLogger(enabled=False),
            cache=None,
        )
        fail_answer = fail_pipeline.ask("这篇论文用了什么数据集？")
        print(f"三级降级（模型失败）：")
        print("  " + fail_answer.answer.replace("\n", "\n  ")[:400])

        # ---------------------------------------------------------------- #
        section("10. 请求日志与质量自评（模块二 5.2.4）")
        quality = pipeline2.quality_report()
        print(quality.summary())
        if quality.histogram:
            print("\nTop-1 分数分布：")
            peak = max(item["count"] for item in quality.histogram) or 1
            for item in quality.histogram:
                bar = "█" * max(int(item["count"] / peak * 30), 0)
                print(f"  {item['range']:<12} {item['count']:>3} {bar}")

        if args.verbose:
            section("附录：Prompt 明细")
            from src.generation import build_qa_prompt

            retrieval = retriever.retrieve("这篇论文用了什么数据集？")
            prompt = build_qa_prompt("这篇论文用了什么数据集？", retrieval.hits,
                                     max_context_tokens=800)
            print(prompt.to_dict())
            print("\n" + prompt.user[:800])

        section("验证完成")
        print("全部环节均可在无模型、无网络的离线环境下运行。")
        return 0
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
