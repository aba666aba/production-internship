"""Embedding 模型对比实验（模块一 5.1.3「对比 bge-large-zh、m3e-base 的效果与速度」）。

对比维度（对应方案要求"效果与速度"）：

============  ==================================================================
维度           指标
============  ==================================================================
效果   检索三档下的 Hit@5 / MRR / Recall@5 / Precision@5
效果   语义泛化探测（同义改写 vs 无关句的相似度差）
效果   相似度分布（判断固定阈值是否需要按模型校准）
速度   模型加载时间、向量化吞吐（段/s）、建索引耗时
开销   向量维度、模型体积、显存占用
============  ==================================================================

⚠ 完整评测链路说明（重要）

本脚本默认用**真实 15 篇论文语料 + 人工复核评测集**跑完整链路：
先做一次 PDF 解析与切块，再把**同一批 chunk** 分别喂给每个 Embedding 模型，
因此模型之间的差异只来自向量化本身，不受切块波动影响（对照组更干净）。

用法::

    # 真实语料（推荐，报告使用的就是这一组）
    python -m eval.scripts.eval_embedding --real
    python -m eval.scripts.eval_embedding --real --include-hash

    # 指定模型（本地目录亦可）
    python -m eval.scripts.eval_embedding --real \
        --models BAAI/bge-small-zh-v1.5 BAAI/bge-large-zh-v1.5 data/cache/models/m3e-base

    # 旧的内置示例语料（仅做链路自检，数字不可作为报告数据）
    python -m eval.scripts.eval_embedding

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

from src.ingestion import load_batch, split_documents  # noqa: E402
from src.models import Chunk  # noqa: E402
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

#: 默认对比的模型：方案指定的 bge-large-zh + m3e-base，外加轻量档 bge-small-zh
DEFAULT_MODELS = ["BAAI/bge-small-zh-v1.5", "BAAI/bge-large-zh-v1.5",
                  "data/cache/models/m3e-base"]

#: 语料目录排除项（说明文档不应进入检索语料）
CORPUS_SKIP = {"readme.md", "manifest.md", "index.md"}

#: m3e 系列使用平均池化（与 BGE 的 CLS 池化不同），按模型名自动推断
POOLING_BY_HINT = {"m3e": "mean"}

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

#: 古建筑病害检测方向的泛化探测（跨领域改写 + 同领域不同病害类型）
DOMAIN_PROBES: List[Tuple[str, str, str]] = [
    ("古建筑病害检测用什么数据集", "该研究在哪些古建筑影像上做了验证", "合同法规定的违约责任条款"),
    ("裂缝检测的精度指标是多少", "识别裂缝时报告了哪些准确率数值", "混凝土抗压强度的测试方法"),
    ("YOLO 改进后速度有什么变化", "模型轻量化对推理帧率的影响", "光合作用中二氧化碳的固定过程"),
    ("无人机航拍影像怎么做拼接", "多视角图像如何配准与融合", "唐朝诗人的生平与创作风格"),
    ("壁画病害有哪几类", "壁画表面损伤的分级依据", "水电站大坝的混凝土浇筑工艺"),
    ("红外与可见光图像如何对齐", "多模态图像配准的方法", "茶叶的采摘与烘焙流程"),
    ("Transformer 在检测里起什么作用", "自注意力对特征提取的贡献", "城市轨道交通的客流预测模型"),
    ("边缘设备部署怎么加速", "在低算力平台上如何提速", "葡萄酒的发酵温度控制"),
]


# --------------------------------------------------------------------------- #
# 过时实现（旧内置示例语料）——保留以支持历史复现
# --------------------------------------------------------------------------- #
def build_eval_set() -> List[Tuple[str, List[str]]]:
    """旧示例语料的检索评测集：(问题, 金标准关键词)。仅 ``--legacy`` 使用。"""
    return [
        ("ViT 用了多大的 patch，在哪里预训练？", ["16×16", "ImageNet-21k"]),
        ("Swin Transformer 的复杂度为什么是线性的？", ["局部窗口", "线性增长"]),
        ("DETR 用什么算法做预测与真值的匹配？", ["匈牙利算法"]),
        ("DINO 的教师网络参数怎么更新？", ["指数滑动平均"]),
        ("CLIP 用什么损失训练？", ["InfoNCE"]),
        ("MAE 的掩蔽比例是多少？", ["75%"]),
        ("DDIM 能在多少步内生成？", ["50 步"]),
        ("图像分类用什么指标？", ["Top-1", "Top-5"]),
    ]


def semantic_probe(embedder: Any, probes: Sequence[Tuple[str, str, str]]) -> Dict[str, Any]:
    """语义泛化探测：同义改写的相似度应高于无关句。"""
    import numpy as np

    rows: List[Dict[str, Any]] = []
    passed = 0
    for anchor, paraphrase, unrelated in probes:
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


def disk_size(model: str) -> Optional[float]:
    """模型权重目录体积（MB）；模型名走 HF 缓存时读缓存目录。"""
    import os

    path = Path(model) if os.path.isdir(model) else None
    if path is None:
        cache_root = Path(
            os.environ.get("HF_HUB_CACHE")
            or Path(os.environ.get("HF_HOME") or (Path.home() / ".cache" / "huggingface")) / "hub"
        )
        candidate = cache_root / ("models--" + model.replace("/", "--"))
        path = candidate if candidate.is_dir() else None
    if path is None:
        return None
    total = sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
    return round(total / 1024 ** 2, 1)


def _pooling_for(model: str) -> str:
    """按模型名推断池化方式（m3e 用平均池化，其余默认 CLS）。"""
    lowered = model.lower()
    for hint, pooling in POOLING_BY_HINT.items():
        if hint in lowered:
            return pooling
    return "cls"


def label_of(model: str) -> str:
    """展示名：本地目录取末级目录名，其余保留仓库名。"""
    path = Path(model)
    return path.name if path.is_dir() else model


def _probe_usable(embedder: Any, probes: Sequence[Tuple[str, str, str]]) -> Dict[str, Any]:
    """先用探测三元组跑一次，确认模型确实加载成功且向量可用。"""
    result = semantic_probe(embedder, probes)
    print(f"  语义泛化：{result['passed']}/{result['total']} 通过"
          f"（平均差值 {result['margin_mean']:+.4f}）")
    return result


# --------------------------------------------------------------------------- #
# 语料与评测集准备
# --------------------------------------------------------------------------- #
def prepare_corpus(args: argparse.Namespace, workdir: Path) -> Tuple[Path, Dict[str, Any], List[Chunk]]:
    """准备语料并切块。返回 (语料目录, 语料信息, chunk 列表)。

    ``--real`` 时用 ``data/raw`` 的真实论文；否则写入内置示例语料。
    无论哪条路径，**都在这里切一次块**，后面所有模型共用同一批 chunk。
    """
    if args.real or args.data:
        raw = Path(args.data or (PACKAGE / "data" / "raw")).resolve()
        if not raw.is_dir():
            raise SystemExit(f"语料目录不存在：{raw}")
        report = load_batch([raw])
        docs = [d for d in report.documents
                if Path(d.source).name.lower() not in CORPUS_SKIP]
        if not docs:
            raise SystemExit(f"目录中没有可解析的文档：{raw}\n{report.summary()}")
        chars = sum(d.char_count for d in docs)
        info = {"source": "真实论文语料", "dir": str(raw),
                "files": len(docs), "chars": chars, "failed": report.failed}
    else:
        raw = workdir / "raw"
        raw.mkdir(parents=True, exist_ok=True)
        from eval.scripts.make_corpus import write_corpus

        write_corpus(raw)
        report = load_batch([raw])
        docs = list(report.documents)
        info = {"source": "内置示例语料", "dir": str(raw),
                "files": len(docs), "chars": sum(d.char_count for d in docs), "failed": 0}

    chunks, _split_stats = split_documents(docs, strategy=args.strategy,
                                           chunk_size=args.chunk_size,
                                           overlap=args.chunk_overlap)
    info["strategy"] = args.strategy
    info["chunk_size"] = args.chunk_size
    info["chunk_overlap"] = args.chunk_overlap
    info["chunks"] = len(chunks)
    return raw, info, chunks


def load_qa(args: argparse.Namespace) -> List[Dict[str, Any]]:
    """读取评测集。

    默认用 `eval/dataset/qa_pairs.jsonl`（58 条，含人工复核的 `gold_ids`）——
    与评测报告 3.0 节主表同一套金标准，因此模型之间的对比与主表可直接对齐。
    ``--legacy`` 才退回旧示例关键词集（仅用于复现历史数字）。
    """
    if args.legacy:
        return [{"question": q, "gold_keywords": kw} for q, kw in build_eval_set()]
    path = Path(args.qa)
    if not path.is_absolute():
        path = (PACKAGE / path) if (PACKAGE / path).exists() else Path.cwd() / path
    if not path.is_file():
        raise SystemExit(f"评测集不存在：{path}")
    items: List[Dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            items.append(json.loads(line))
    if not items:
        raise SystemExit(f"评测集为空：{path}")
    return items


def resolve_gold(items: Sequence[Dict[str, Any]],
                 chunks: Sequence[Chunk]) -> Tuple[Dict[str, set], int]:
    """把评测集转成 {question: {chunk_id}}，返回 (gold, 用关键词自动标注的条数)。

    人工标注的 chunk_id 受切块参数影响：切块一变，旧的 id 会失效。
    因此这里会校验 ``gold_ids`` 是否真的存在于当前 chunk 集合中，
    失效的条目降级为关键词匹配，避免"人工标注被静默丢弃导致指标虚低"。
    """
    known = {c.chunk_id for c in chunks}
    gold: Dict[str, set] = {}
    auto = 0
    for item in items:
        question = (item.get("question") or "").strip()
        if not question:
            continue
        ids = {i for i in (item.get("gold_ids") or []) if i in known}
        keywords = [k for k in (item.get("gold_keywords") or []) if k]
        if not ids:
            auto += 1
            for chunk in chunks:
                if any(k.lower() in chunk.text.lower() for k in keywords):
                    ids.add(chunk.chunk_id)
        if ids:
            gold[question] = ids
    return gold, auto


# --------------------------------------------------------------------------- #
# 单个模型的评测
# --------------------------------------------------------------------------- #
def evaluate_model(
    name: str,
    *,
    chunks: Sequence[Chunk],
    workdir: Path,
    gold: Dict[str, set],
    probes: Sequence[Tuple[str, str, str]],
    k: int,
    top_k: int,
    skip_rerank: bool,
) -> Dict[str, Any]:
    """对单个 Embedding 模型跑完整评测（建索引 → 检索三档）。"""
    gc.collect()

    result: Dict[str, Any] = {"model": name, "label": label_of(name)}
    print(f"\n{'─' * 78}\n模型：{result['label']}\n{'─' * 78}")

    # ---- 加载 ----
    started = time.perf_counter()
    try:
        if name == "hash":
            embedder = HashEmbedder(dimension=1024)
        else:
            embedder = get_embedder(name, prefer="transformers", allow_download=False,
                                    use_fp16=True, batch_size=16,
                                    pooling=_pooling_for(name))
    except Exception as exc:
        print(f"  加载失败：{type(exc).__name__}: {exc}")
        return {**result, "error": f"{type(exc).__name__}: {exc}"}
    load_s = time.perf_counter() - started

    result["dimension"] = embedder.dimension
    result["is_semantic"] = embedder.is_semantic
    result["pooling"] = _pooling_for(name)
    result["load_seconds"] = round(load_s, 2)
    result["model_size_mb"] = model_footprint(embedder)
    result["disk_size_mb"] = disk_size(name)
    device = getattr(embedder, "device", "cpu")
    print(f"  加载 {load_s:.2f}s ｜ 维度 {embedder.dimension} ｜ 设备 {device} "
          f"｜ 语义模型 {embedder.is_semantic} ｜ 参数显存 {result['model_size_mb']} MB "
          f"｜ 池化 {result['pooling']}")

    # ---- 语义泛化 ----
    probe = _probe_usable(embedder, probes)
    result["semantic_probe"] = {k2: v for k2, v in probe.items() if k2 != "rows"}

    # ---- 建索引（同一批 chunk，只换向量化） ----
    store_dir = workdir / f"store_{result['label'].replace('/', '_').replace(':', '_')}"
    store = build_vector_store("faiss", directory=store_dir)
    started = time.perf_counter()
    vectors = embedder.encode([c.text for c in chunks])
    store.add(chunks, vectors)
    store.save(store_dir)
    index_ms = (time.perf_counter() - started) * 1000
    result["index"] = {
        "chunks": len(chunks),
        "elapsed_ms": round(index_ms, 1),
        "chunks_per_sec": round(len(chunks) / max(index_ms / 1000, 1e-6), 1),
    }
    print(f"  索引 {len(chunks)} 块，{index_ms:.0f} ms"
          f"（{result['index']['chunks_per_sec']} 块/s）")

    # ---- 相似度分布 ----
    sample_texts = [c.text for c in chunks][:40]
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
    result["eval_set"] = {"questions": len(gold)}
    metrics_list = []
    if gold:
        for preset_name, preset in PRESETS.items():
            if skip_rerank and preset_name == "hybrid_rerank":
                continue
            retriever = build_retriever(
                preset=preset_name,
                embedder=embedder,
                store_backend="faiss",
                store_directory=store_dir,
                reranker_prefer=None if preset_name == "hybrid_rerank" else "none",
                top_k=top_k,
                top_n=k,
            )
            retriever.load(store_dir)
            predictions = [retriever.retrieve(q) for q in gold]
            metrics_list.append(
                evaluate_queries(predictions, gold, k=k, label=preset["label"])
            )
        result["retrieval"] = [m.to_dict() for m in metrics_list]

    # ---- 释放（4GB 显存：必须逐个卸载，不能多个大模型同时驻留） ----
    if hasattr(embedder, "unload"):
        embedder.unload()
    del embedder, store
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass

    result["_metrics"] = metrics_list          # 供汇总打印使用（不写入 JSON）
    result["_store"] = str(store_dir)          # 保留索引目录供人工复核
    return result


def render_markdown(results: Sequence[Dict[str, Any]], k: int, corpus: Dict[str, Any]) -> str:
    lines = [
        "# Embedding 模型对比实验结果",
        "",
        f"- 语料：{corpus['source']}，{corpus['files']} 篇文档，"
        f"{corpus['chars']:,} 字符",
        f"- 切分：{corpus['strategy']}/{corpus['chunk_size']}"
        f"（overlap {corpus['chunk_overlap']}），共 {corpus['chunks']} 块",
        f"- 评测取 Top-{k}",
        f"- HuggingFace 模型源：{ENDPOINT}；m3e-base 经魔搭社区（ModelScope）获取",
        "",
        "## 综合对比",
        "",
        "| 模型 | 维度 | 池化 | 语义泛化 | 加载(s) | 编码(段/s) | 索引(块/s) | 参数显存(MB) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in results:
        if "error" in r:
            lines.append(f"| {r['label']} | — | — | 加载失败 | — | — | — | — |")
            continue
        probe = r.get("semantic_probe", {})
        lines.append(
            f"| {r['label']} | {r.get('dimension')} | {r.get('pooling')} | "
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
                f"| {r['label']} | {m['label']} | {m[f'hit@{k}']:.4f} | {m['mrr']:.4f} | "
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
            f"| {r['label']} | {dist['median']} | {dist['p90']} | {dist['p99']} | "
            f"{dist['max']} | {dist['above_0.92_ratio']} |"
        )
    lines.append("")
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Embedding 模型对比实验")
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--real", action="store_true",
                        help="用 data/raw 的真实论文语料（报告数据必须用这一档）")
    parser.add_argument("--data", default=None, help="语料目录（隐含 --real）")
    parser.add_argument("--qa", default="eval/dataset/qa_pairs.jsonl",
                        help="评测集 jsonl（默认用真实评测集）")
    parser.add_argument("--legacy", action="store_true",
                        help="用旧内置示例语料与其关键词评测集（仅复现历史结果）")
    parser.add_argument("--include-hash", action="store_true",
                        help="额外把离线哈希 Embedding 作为下界基线")
    parser.add_argument("--chunk-size", type=int, default=512)
    parser.add_argument("--chunk-overlap", type=int, default=50)
    parser.add_argument("--strategy", default="recursive",
                        choices=["fixed", "recursive", "semantic"])
    parser.add_argument("--top-k", type=int, default=20, help="初检候选数")
    parser.add_argument("--top-n", type=int, default=5, help="最终返回数（即评测的 k）")
    parser.add_argument("--skip-rerank", action="store_true",
                        help="跳过 Rerank 档（省时间，只比前两档）")
    parser.add_argument("--output", default="eval/results/embedding_comparison.json")
    parser.add_argument("--keep-workdir", action="store_true")
    args = parser.parse_args(argv)

    print("=" * 78)
    print("Embedding 模型对比实验（模块一 5.1.3 模型选型）")
    print("=" * 78)

    report = device_report()
    print(f"\n设备：{report['device']}"
          + (f"（{report['gpu']}，{report['vram_gb']} GB）" if report.get("gpu") else ""))
    print(f"HuggingFace 模型源：{ENDPOINT}")

    workdir = Path(tempfile.mkdtemp(prefix="embed_cmp_"))
    try:
        raw_dir, corpus, chunks = prepare_corpus(args, workdir)
        print(f"\n语料：{corpus['source']}（{raw_dir}）")
        print(f"  {corpus['files']} 篇文档 ｜ {corpus['chars']:,} 字符 ｜ "
              f"{corpus['strategy']}/{corpus['chunk_size']} 切分 → {corpus['chunks']} 块")

        items = load_qa(args)
        gold, auto = resolve_gold(items, chunks)
        print(f"\n评测集：{len(items)} 条问题，其中 {len(gold)} 条可定位到金标准块"
              f"（关键词自动标注 {auto} 条）")
        if auto:
            print("  ⚠ 自动标注的条目指标存在噪声；正式报告以人工复核的 gold_ids 为准。")

        probes = DOMAIN_PROBES if (args.real or args.data) else SEMANTIC_PROBES

        models = list(args.models)
        if args.include_hash:
            models.append("hash")

        ready, missing = [], []
        for m in models:
            if m == "hash" or Path(m).is_dir() or model_available_locally(m):
                ready.append(m)
            else:
                missing.append(m)
        if missing:
            print(f"\n⚠ 以下模型不在本地，将被跳过：{missing}")
            print("  HuggingFace 系列：python -m scripts.fetch_models --embedder <模型名>")
            print("  m3e 系列：python scripts/fetch_m3e.py")
        if not ready:
            print("\n没有可用模型，退出。")
            return 1
        print(f"参与对比：{ready}")

        results: List[Dict[str, Any]] = []
        for name in ready:
            results.append(evaluate_model(
                name, chunks=chunks, workdir=workdir, gold=gold, probes=probes,
                k=args.top_n, top_k=args.top_k, skip_rerank=args.skip_rerank,
            ))

        # ---- 汇总 ----
        print(f"\n{'=' * 78}\n对比汇总\n{'=' * 78}")
        header = (f"{'模型':<34}{'维度':>6}{'池化':>7}{'泛化':>7}"
                  f"{'加载s':>8}{'编码段/s':>10}")
        print("\n" + header)
        print("-" * 76)
        for r in results:
            if "error" in r:
                print(f"{r['label']:<34}  加载失败：{r['error'][:40]}")
                continue
            probe = r.get("semantic_probe", {})
            overview = f"{probe.get('passed', 0)}/{probe.get('total', 0)}"
            print(f"{r['label']:<34}{r.get('dimension'):>6}"
                  f"{str(r.get('pooling')):>7}{overview:>7}"
                  f"{r.get('load_seconds'):>8}"
                  f"{r.get('encoding', {}).get('texts_per_sec'):>10}")

        for r in results:
            if r.get("_metrics"):
                print(f"\n【{r['label']}】检索质量：")
                print(compare_metrics(r["_metrics"]))

        # ---- 结论 ----
        semantic_results = [r for r in results
                            if r.get("semantic_probe") and "error" not in r]
        if len(semantic_results) >= 2:
            best_probe = max(semantic_results,
                             key=lambda r: r["semantic_probe"].get("pass_rate", 0))
            best_speed = max(semantic_results,
                             key=lambda r: r.get("encoding", {}).get("texts_per_sec", 0))
            print("\n结论：")
            print(f"  · 语义泛化最好：{best_probe['label']}"
                  f"（{best_probe['semantic_probe']['passed']}/"
                  f"{best_probe['semantic_probe']['total']}）")
            print(f"  · 编码速度最快：{best_speed['label']}"
                  f"（{best_speed.get('encoding', {}).get('texts_per_sec')} 段/s）")
            dists = {r["label"]: r.get("similarity_distribution", {})
                     for r in semantic_results}
            medians = {m: d.get("median") for m, d in dists.items() if d}
            if medians:
                spread = max(medians.values()) - min(medians.values())
                print(f"  · 语料内相似度中位数差异：{spread:.4f}"
                      f"（{medians}）→ "
                      + ("阈值需要按模型校准" if spread > 0.05 else "阈值可跨模型通用"))

        output = {
            "corpus": corpus,
            "endpoint": ENDPOINT,
            "device": report,
            "top_k": args.top_n,
            "chunk_size": args.chunk_size,
            "qa": {"total": len(items), "gold_resolved": len(gold), "auto_labeled": auto},
            # 剔除仅供打印的内部字段
            "results": [{k2: v for k2, v in r.items() if not k2.startswith("_")}
                        for r in results],
        }
        out_file = Path(args.output)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_file.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
        md_file = out_file.with_suffix(".md")
        md_file.write_text(render_markdown(results, args.top_n, corpus), encoding="utf-8")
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
