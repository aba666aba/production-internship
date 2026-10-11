"""答案质量评测（模块二 + 模块五 5.5.2）——需要真实生成模型。

与 ``eval_rag.py`` 的区别：``eval_rag.py`` 用启发式指标粗筛；本脚本面向
**真实 LLM**（Ollama + Qwen2.5）做答案质量评测，覆盖方案要求的四个维度：

======================  ==========================================================
维度                      评测方式
======================  正确性    LLM 裁判（把参考答案与系统答案一起给裁判模型打分）
完整性    LLM 裁判
引用准确性（自动）  引用编号合法性 + 引用内容与被引资料的词项重叠
效率      延迟 / Token 消耗 / 检索命中
======================  ==========================================================

**方法学声明（必须写进报告）**：
本项目没有人工标注条件，因此"正确性 / 完整性"采用 **LLM-as-judge**。
该方法的已知偏差：
- 裁判模型可能偏好与自己风格相近、篇幅更长的答案
- 对同一模型家族（裁判 = 被评 = Qwen2.5）存在自我偏好
- 分数尺度不稳定，跨批次比较需谨慎

因此本脚本同时导出人工评分表（CSV），**LLM 裁判分只能作为参考**，
最终报告应说明评分方式与上述局限。

用法::

    python -m eval.scripts.eval_answer_quality                      # 自动探测后端
    python -m eval.scripts.eval_answer_quality --llm ollama --model qwen2.5:7b
    python -m eval.scripts.eval_answer_quality --judge-model qwen2.5:7b
"""

from __future__ import annotations

import argparse
import os
import csv
import json
import re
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

from eval.scripts.make_corpus import DIRECTION, write_corpus  # noqa: E402
from src.config import load_settings  # noqa: E402
from src.generation import (  # noqa: E402
    RagConfig,
    RagPipeline,
    RequestLogger,
    build_llm_client,
    resolve_citations,
    validate_citations,
)
from src.models import RagAnswer  # noqa: E402
from src.retrieval import (  # noqa: E402
    build_index,
    build_retriever,
    device_report,
    get_embedder,
    ollama_available,
)

#: 评测问答集：(问题, 参考答案要点, 类型)
#: 参考答案要点来自语料原文，用于 LLM 裁判比对
QA_SET: List[Tuple[str, str, str]] = [
    ("ViT 用了多大的 patch，在哪里预训练？",
     "16×16 的 patch；在 ImageNet-21k 上预训练", "事实性"),    ("Swin Transformer 为什么用窗口注意力？",
     "把自注意力限制在局部窗口内，使计算复杂度随图像尺寸线性增长", "推理性"),
    ("DETR 用什么算法做预测与真值的匹配？",
     "匈牙利算法做二分匹配；损失含分类分数、L1 距离与 GIoU", "事实性"),
    ("DINO 的教师网络参数怎么更新？",
     "用学生网络参数的指数滑动平均（EMA）更新", "事实性"),
    ("CLIP 用什么损失训练？零样本怎么分类？",
     "InfoNCE 对比损失；把类别名填入提示模板生成文本嵌入做相似度比较", "事实性"),
    ("MAE 的掩蔽比例是多少？为什么有效？",
     "75%；图像 patch 冗余度高，只编码可见 patch 可大幅降低计算量", "推理性"),
    ("DDIM 相比 DDPM 好在哪？",
     "非马尔可夫扩散过程，采样确定性，可在 50 步内生成，速度提升约 20 倍", "对比性"),
    ("图像分类、目标检测、语义分割分别用什么指标？",
     "分类用 Top-1/Top-5 准确率；检测用 AP/AP50/AP75 并按尺寸分档；分割用 mIoU", "归纳性"),
    ("自监督学习有哪两条主要技术路线，怎么评估？",
     "对比学习（SimCLR/MoCo/DINO，InfoNCE）与掩码重建（MAE，MSE）；"
     "用线性探测与 k-NN 评估冻结表征", "归纳性"),
    ("输入分辨率从 224 提高到 384 有什么收益与代价？",
     "Top-1 提升约 1.5 个点，推理时间增加约 2.6 倍；实践中先用低分辨率预训练再插值微调位置编码", "推理性"),
    ("对比学习和掩码重建的损失函数有什么不同？",
     "对比学习用 InfoNCE，掩码重建用被掩蔽 patch 上的 MSE", "对比性"),
    ("扩散模型和 GAN 各自的缺点是什么？",
     "扩散模型采样成本高（需多步去噪）；GAN 训练不稳定、有模式坍塌", "对比性"),
    ("Swin 和 ViT 做检测主干哪个效果更好，为什么？",
     "Swin 更好（47.2 AP vs 44.5 AP），因为层次化多尺度特征更适合密集预测", "对比性"),
    ("DETR 训练为什么慢？小目标检测为什么弱？",
     "二分匹配需要 500 epoch 收敛，比 Faster R-CNN 慢约 10 倍；"
     "小目标 AP 仅 20.5，与高分辨率特征图上的计算代价有关", "推理性"),
    ("ViT 在小数据集上表现如何？",
     "小数据集上弱于同规模 ResNet，需要大规模预训练才能超越卷积网络", "事实性"),
    ("patch 大小从 16 改成 8 会带来什么影响？",
     "序列长度变为 4 倍，自注意力计算量随序列长度平方增长，显存占用显著上升", "推理性"),
    ("MAE 和对比学习的训练效率哪个高？为什么？",
     "MAE 更高，因为只编码可见 patch，预训练计算量大幅降低", "对比性"),
    ("Swin 的层次化结构是怎么实现的？",
     "四个阶段，每阶段通过 patch merging 下采样，分辨率逐级减半", "事实性"),
]

#: 语料换版后，评测问题默认从 eval/dataset/qa_pairs.jsonl 读取（与检索评测同一套题），
#: 内置的 ``QA_SET`` 仅作为找不到评测集文件时的兜底。
QA_TYPE_LABEL = {
    "factual": "事实性",
    "comparison": "对比性",
    "summary": "归纳性",
    "reasoning": "推理性",
}


def _first_sentence(text: str, limit: int = 160) -> str:
    """把标准答案压成"参考要点"，供 LLM 裁判比对（避免裁判直接抄长句）。"""
    cleaned = " ".join((text or "").split())
    for sep in ("。", "；", ".", ";"):
        if sep in cleaned[:limit]:
            return cleaned.split(sep)[0] + sep
    return cleaned[:limit]


def load_qa_items(path: Path) -> List[Tuple[str, str, str]]:
    """从 ``qa_pairs.jsonl`` 读取 (问题, 参考要点, 类型)。"""
    items: List[Tuple[str, str, str]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        items.append((
            row["question"],
            _first_sentence(row.get("answer", "")),
            QA_TYPE_LABEL.get(row.get("type", ""), row.get("type", "")),
        ))
    return items


JUDGE_PROMPT = """你是一位严格的科研答辩评委，需要评估一个问答系统的回答质量。

【问题】
{question}

【参考答案要点】
{reference}

【系统回答】
{answer}

【系统引用的资料】
{context}

请从两个维度打分（1-5 分整数）：
1. 正确性：回答中的事实是否准确，有无与参考答案冲突或凭空编造的内容
2. 完整性：是否覆盖了参考答案的要点

评分标准：5=完全正确/完整；4=基本正确，有小遗漏；3=部分正确，遗漏明显；
2=有实质性错误；1=完全错误或答非所问。

只输出 JSON，不要任何其他文字：
{{"correctness": <int>, "completeness": <int>, "reason": "<20字以内理由>"}}"""


def parse_judge_output(text: str) -> Dict[str, Any]:
    """从裁判模型输出中解析 JSON 分数（容错处理常见的多余文字）。"""
    if not text:
        return {}
    match = re.search(r"\{.*?\}", text, re.DOTALL)
    if not match:
        return {}
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return {}
    result: Dict[str, Any] = {}
    for key in ("correctness", "completeness"):
        value = data.get(key)
        if isinstance(value, (int, float)):
            result[key] = max(1, min(5, int(value)))
        elif isinstance(value, str) and value.strip().isdigit():
            result[key] = max(1, min(5, int(value.strip())))
    if "reason" in data:
        result["reason"] = str(data["reason"])[:60]
    return result


def judge_answer(judge_client: Any, question: str, reference: str,
                 answer: RagAnswer) -> Dict[str, Any]:
    """用裁判模型给单条回答打分。"""
    context = "\n".join(
        f"[{c.index}] {c.label()}：{c.snippet[:150]}" for c in answer.citations[:5]
    ) or "（无引用）"
    prompt = JUDGE_PROMPT.format(question=question, reference=reference,
                                 answer=answer.answer[:1500], context=context)
    try:
        output = judge_client.generate(
            [{"role": "user", "content": prompt}], temperature=0.0, max_tokens=200
        )
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {str(exc)[:80]}"}
    parsed = parse_judge_output(output.text)
    parsed["raw"] = output.text[:200]
    parsed["judge_tokens"] = output.total_tokens
    return parsed


def citation_accuracy(answer: RagAnswer) -> Dict[str, Any]:
    """引用准确性（自动部分）：编号合法性与内容重叠。"""
    if not answer.citations:
        return {"citations": 0, "invalid": 0, "suspicious": 0, "coverage": 0.0}
    report = resolve_citations(answer.answer, answer.citations)
    suspicious = validate_citations(answer.answer, report.citations)
    return {
        "citations": len(answer.citations),
        "cited": len(report.cited_indices),
        "invalid": len(report.invalid_indices),
        "uncited": len(report.uncited),
        "suspicious": len(suspicious),
        "coverage": round(report.citation_coverage, 4),
    }


def export_manual_scoring(records: Sequence[Dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["序号", "类型", "问题", "系统回答", "引用来源",
                         "LLM裁判-正确性", "LLM裁判-完整性", "人工-正确性(1-5)",
                         "人工-完整性(1-5)", "人工-引用准确性(1-5)", "备注"])
        for i, rec in enumerate(records, start=1):
            writer.writerow([
                i, rec.get("type", ""), rec.get("question", ""),
                rec.get("answer", "").replace("\n", " ")[:600],
                rec.get("citation_labels", ""),
                rec.get("judge", {}).get("correctness", ""),
                rec.get("judge", {}).get("completeness", ""),
                "", "", "", "",
            ])


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="答案质量评测（需要真实 LLM）")
    parser.add_argument("--llm", default="auto",
                        choices=["auto", "ollama", "local", "remote", "extractive"],
                        help="生成后端；local = transformers 直接在本地生成")
    parser.add_argument("--model", default="qwen2.5:7b", help="Ollama 模型名")
    parser.add_argument("--local-model", default="Qwen/Qwen2.5-1.5B-Instruct",
                        help="transformers 本地模型（provider=local 时使用）")
    parser.add_argument("--judge-model", default="", help="裁判模型（默认同生成模型）")
    parser.add_argument("--embedder", default="BAAI/bge-large-zh-v1.5")
    parser.add_argument("--preset", default="hybrid_rerank",
                        choices=["vector_only", "hybrid", "hybrid_rerank"])
    parser.add_argument("--chunk-size", type=int, default=512)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--top-n", type=int, default=5)
    parser.add_argument("--max-context-tokens", type=int, default=3000)
    parser.add_argument("--limit", type=int, default=0, help="只评测前 N 条（0=全部）")
    parser.add_argument("--qa", default=str(ROOT.parent / "eval" / "dataset" / "qa_pairs.jsonl"),
                        help="评测集（默认 eval/dataset/qa_pairs.jsonl，与检索评测同一套题）")
    parser.add_argument("--data", default=str(ROOT.parent / "data" / "raw"),
                        help="语料目录（默认真实语料 data/raw；传 synthetic 用合成语料）")
    parser.add_argument("--temperature", type=float, default=None,
                        help="覆盖生成温度（用于参数对比实验；也可用环境变量 TEMPERATURE）")
    parser.add_argument("--top-p", type=float, default=None,
                        help="覆盖生成 top_p（同上；也可用环境变量 TOP_P）")
    # 注意命名：--top-k 已被"检索初检候选数"占用，生成侧的采样 top_k 用 --gen-top-k，
    # 否则 argparse 直接以 "conflicting option string" 报错（实测踩过）。
    parser.add_argument("--gen-top-k", dest="top_k", type=int, default=None,
                        help="覆盖**生成**的 top_k（采样候选集大小；环境变量 TOP_K_GEN）")
    parser.add_argument("--output", default="eval/results/answer_quality.json")
    parser.add_argument("--keep-workdir", action="store_true")
    args = parser.parse_args(argv)

    print("=" * 78)
    print("答案质量评测（模块二 + 模块五 5.5.2）")
    print("=" * 78)

    # ---- 后端检查 ----
    print(f"\nOllama 服务：{'可用' if ollama_available() else '不可用'}")
    llm = build_llm_client(args.llm, model=args.model, local_model=args.local_model)
    print(f"生成后端：{llm.name}（可用={llm.is_available()}）")
    if hasattr(llm, "describe"):
        print(f"  后端详情：{llm.describe()}")
    if llm.name == "extractive-offline":
        print("\n⚠ 未找到可用的生成模型，已降级为离线抽取式生成器。")
        print("  该生成器只能摘录原文，不具备归纳与推理能力，产出的是**基线**。")
        print("  用法：python -m scripts.fetch_models --small 下载本地小模型（或 ollama pull qwen2.5:7b），")
        print("        然后加 --llm local（Ollama 则加 --llm ollama）重跑。")

    judge_client = llm
    if args.judge_model:
        judge_client = build_llm_client(
            "ollama", model=args.judge_model, local_model=args.local_model
        )
        print(f"裁判模型：{judge_client.name}")

    # 生成参数覆盖（课程 5.2.1「对比不同生成参数对回答质量的影响」实验用）
    #
    # 踩坑记录（重要）：早先这里只设 TEMPERATURE / TOP_P 环境变量，但
    # ① `src.config.settings` 是**模块导入时构造的单例**，之后再改环境变量也不会影响它；
    # ② 而且 RagPipeline 用的是 `RagConfig` 自己的默认值（temperature=0.1 / top_p=0.9），
    # 根本没有从 settings 取值。
    # 结果是"参数对比实验"的三组配置实际上跑的是同一套参数 —— 数据无效。
    # 现在改为：命令行参数 → 显式覆盖环境变量 → **重新构造 settings** → 传入 RagConfig。
    if args.temperature is not None:
        os.environ["TEMPERATURE"] = str(args.temperature)
        print(f"生成温度：{args.temperature}")
    if args.top_p is not None:
        os.environ["TOP_P"] = str(args.top_p)
        print(f"生成 top_p：{args.top_p}")
    if getattr(args, "top_k", None) is not None:
        os.environ["TOP_K_GEN"] = str(args.top_k)
        print(f"生成 top_k：{args.top_k}")
    experiment_settings = load_settings()          # 重新加载，确保上面的覆盖生效
    llm_params = {
        "temperature": experiment_settings.model.temperature,
        "top_p": experiment_settings.model.top_p,
        "top_k": experiment_settings.model.top_k,
    }
    print(f"生效的生成参数：{llm_params}")

    if not llm.is_available():
        print("\n提示：生成模型不可用时仍会继续，但分数仅作链路验证。")

    report = device_report()
    print(f"\nEmbedding：{args.embedder}"
          f"（设备 {report['device']}）")

    workdir = Path(tempfile.mkdtemp(prefix="answer_quality_"))
    try:
        # 语料：默认用真实语料（data/raw，与检索评测同一批）；--data synthetic 时用合成语料
        if args.data and args.data != "synthetic":
            corpus_dir = Path(args.data)
            print(f"语料：{corpus_dir}（真实语料，与 eval_retrieval 同一批）")
            # 排除语料管理文档：README.md / MANIFEST.md 不是语料，
            # 若入库会出现"引用来源是 README/MANIFEST"这类脏数据（实测踩过）
            from src.ingestion import discover_files          # noqa: PLC0415
            corpus_inputs = [
                p for p in discover_files([corpus_dir])
                if p.name.lower() not in {"readme.md", "manifest.md", "index.md"}
            ]
            print(f"  语料文件 {len(corpus_inputs)} 个（已排除 README.md / MANIFEST.md）")
        else:
            corpus_dir = workdir / "raw"
            write_corpus(corpus_dir)
            print("语料：合成语料（make_corpus 生成的 12 篇示意文档）")
            corpus_inputs = [corpus_dir]

        embedder = get_embedder(args.embedder, prefer="transformers",
                                allow_download=False, use_fp16=True)
        print(f"Embedding 后端：{embedder.name}（维度 {embedder.dimension}）")

        store_dir = workdir / "vectorstore"
        indexer, stats = build_index(
            corpus_inputs, embedder=embedder, strategy="recursive",
            chunk_size=args.chunk_size, store_directory=store_dir,
        )
        print(stats.summary())

        retriever = build_retriever(
            preset=args.preset, embedder=embedder, store_backend="faiss",
            store_directory=store_dir, top_k=args.top_k, top_n=args.top_n,
        )
        retriever.load(store_dir)
        print(f"检索档位：{args.preset} ｜ 重排器：{retriever.reranker.name}")

        pipeline = RagPipeline(
            retriever=retriever,
            llm=llm,
            logger=RequestLogger(workdir / "logs" / "quality.jsonl"),
            cache_path=workdir / "cache" / "q.json",
            config=RagConfig(max_context_tokens=args.max_context_tokens,
                             use_cache=False,
                             **llm_params),
        )

        qa_path = Path(args.qa)
        if qa_path.exists():
            all_items = load_qa_items(qa_path)
            print(f"评测集：{qa_path}（{len(all_items)} 条，与检索评测同一套题）")
        else:
            all_items = list(QA_SET)
            print(f"⚠ 未找到 {qa_path}，回退到脚本内置的 {len(all_items)} 条示例问题")

        items = all_items[:args.limit] if args.limit else all_items
        records: List[Dict[str, Any]] = []

        print(f"\n开始评测（{len(items)} 条问题）…\n")
        for i, (question, reference, qtype) in enumerate(items, start=1):
            started = time.perf_counter()
            answer = pipeline.ask(question)
            elapsed = time.perf_counter() - started
            judge = judge_answer(judge_client, question, reference, answer)
            cites = citation_accuracy(answer)

            record = {
                "index": i,
                "type": qtype,
                "question": question,
                "reference": reference,
                "answer": answer.answer,
                "citation_labels": "；".join(f"[{c.index}] {c.label()}"
                                             for c in answer.citations),
                "judge": judge,
                "citations": cites,
                "metrics": answer.metrics.to_dict(),
                "degraded": answer.degraded,
                "notices": answer.notices,
                "elapsed_seconds": round(elapsed, 2),
            }
            records.append(record)

            score = (f"{judge.get('correctness', '?')}/{judge.get('completeness', '?')}"
                     if judge else "?/?")
            print(f"  [{i:>2}/{len(items)}] {qtype:<5} 评分 {score:<6} "
                  f"引用 {cites['citations']} 条（可疑 {cites['suspicious']}）  "
                  f"{answer.metrics.total_ms:.0f}ms  "
                  f"{answer.metrics.total_tokens} tokens")
            print(f"        Q: {question[:52]}")

        # ---- 汇总 ----
        scored = [r for r in records if r["judge"].get("correctness")]
        correctness = [r["judge"]["correctness"] for r in scored]
        completeness = [r["judge"]["completeness"] for r in scored]
        by_type: Dict[str, Dict[str, float]] = {}
        for r in scored:
            bucket = by_type.setdefault(r["type"], {"n": 0, "c": 0.0, "m": 0.0})
            bucket["n"] += 1
            bucket["c"] += r["judge"]["correctness"]
            bucket["m"] += r["judge"]["completeness"]

        latencies = [r["metrics"]["total_ms"] for r in records]
        tokens = [r["metrics"]["total_tokens"] for r in records]
        top_scores = [r["metrics"]["top_score"] for r in records]
        suspicious_total = sum(r["citations"]["suspicious"] for r in records)
        invalid_total = sum(r["citations"]["invalid"] for r in records)

        summary = {
            "questions": len(records),
            "scored": len(scored),
            "correctness_mean": round(statistics.fmean(correctness), 3) if correctness else None,
            "completeness_mean": round(statistics.fmean(completeness), 3) if completeness else None,
            "avg_latency_ms": round(statistics.fmean(latencies), 1),
            "avg_tokens": round(statistics.fmean(tokens), 1),
            "avg_top_score": round(statistics.fmean(top_scores), 4),
            "suspicious_citations": suspicious_total,
            "invalid_citations": invalid_total,
            "degraded": sum(1 for r in records if r["degraded"]),
            "by_type": {
                t: {"n": v["n"], "correctness": round(v["c"] / v["n"], 2),
                    "completeness": round(v["m"] / v["n"], 2)}
                for t, v in sorted(by_type.items())
            },
        }

        print(f"\n{'=' * 78}\n答案质量汇总\n{'=' * 78}")
        if scored:
            print(f"  正确性均值   : {summary['correctness_mean']} / 5（{len(scored)} 条）")
            print(f"  完整性均值   : {summary['completeness_mean']} / 5")
        else:
            print("  未能取得裁判分数（生成或裁判模型不可用）")
        print(f"  分类别：")
        for qtype, value in summary["by_type"].items():
            print(f"    {qtype:<6} n={value['n']:<3} 正确性 {value['correctness']} "
                  f"完整性 {value['completeness']}")
        print(f"  平均延迟     : {summary['avg_latency_ms']} ms")
        print(f"  平均 Token   : {summary['avg_tokens']}")
        print(f"  检索 Top-1   : {summary['avg_top_score']}")
        print(f"  可疑引用     : {summary['suspicious_citations']} 处"
              f"（非法编号 {summary['invalid_citations']} 处）")
        print(f"  降级回答     : {summary['degraded']} 条")

        output = {
            "direction": DIRECTION,
            "config": {
                "generator": llm.describe(),
                "judge": judge_client.describe() if judge_client is not llm else "same-as-generator",
                "embedder": embedder.describe(),
                "preset": args.preset,
                "chunk_size": args.chunk_size,
                "top_k": args.top_k,
                "top_n": args.top_n,
                "device": report,
            },
            "methodology_note": (
                "正确性/完整性由 LLM-as-judge 打分。已知偏差：偏好长答案、"
                "同模型家族存在自我偏好、分数尺度不稳定。"
                "最终报告须说明评分方式，并以人工评分为准。"
            ),
            "summary": summary,
            "records": records,
        }
        out_file = Path(args.output)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_file.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n结果已写入：{out_file}")

        scoring = out_file.parent / "manual_scoring_answer_quality.csv"
        export_manual_scoring(records, scoring)
        print(f"人工评分表：{scoring}")

        print("\n⚠ LLM 裁判分仅作参考：本机无人工标注条件，该方法存在自我偏好等偏差，")
        print("  最终报告应以人工评分或人工抽样复核为准。")
        return 0
    finally:
        if args.keep_workdir:
            print(f"工作目录保留：{workdir}")
        else:
            shutil.rmtree(workdir, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
