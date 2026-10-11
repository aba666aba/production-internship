"""模块五 5.5.2 · 性能图表生成（对应交付物 2 中"含图表"的要求）。

`docs/系统评测报告.md` 此前只有表格、没有图（交付物 2 明确要求"含评测方法、数据、**图表**、
Bad Case 分析"）。本脚本把 `eval/results/` 下的实测数据渲染成几张图，直接供报告引用。

用法::

    python -m eval.scripts.make_charts                      # 读取默认结果文件
    python -m eval.scripts.make_charts --outdir eval/results

产出（PNG，均基于真实跑出来的结果文件，缺失的数据源会跳过并说明）：

- ``chart_retrieval_metrics.png``  检索三档 Hit@5 / MRR / Recall@5 / Precision@5 对比
- ``chart_retrieval_latency.png``  检索三档延迟对比（对数坐标，含数值标注）
- ``chart_chunk_strategy.png``     分块策略：块数 / 平均字符 / 平均 Token
- ``chart_agent_metrics.png``      Agent 工具选择准确率与平均推理轮次（按问题类型）
- ``chart_agent_latency_tokens.png`` Agent 延迟分布与 Token 消耗

中文字体：优先使用系统里的黑体/雅黑，找不到时自动退回 DejaVu Sans 并**去掉中文标签**
（宁可图能看，也不要出现一堆方框）。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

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

for stream in (sys.stdout, sys.stderr):
    try:
        stream.reconfigure(encoding="utf-8", errors="replace")     # type: ignore[union-attr]
    except (AttributeError, ValueError):                            # pragma: no cover
        pass

DEFAULT_RESULTS = "eval/results"


def _setup_matplotlib():
    """配置 matplotlib：无界面后端 + 尽量用上中文字体。"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.font_manager as fm
    from matplotlib import pyplot as plt

    candidates = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "Source Han Sans SC",
                  "PingFang SC", "WenQuanYi Zen Hei"]
    available = {font.name for font in fm.fontManager.ttflist}
    chosen = next((name for name in candidates if name in available), None)
    if chosen:
        plt.rcParams["font.sans-serif"] = [chosen]
        plt.rcParams["axes.unicode_minus"] = False
        print(f"中文字体：{chosen}")
    else:
        print("⚠ 未找到中文字体，图中标签将使用英文（避免出现方框）")
    plt.rcParams["figure.dpi"] = 140
    plt.rcParams["savefig.bbox"] = "tight"
    return plt, chosen is not None


def _load_json(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:                                    # noqa: BLE001
        print(f"⚠ 读取失败 {path.name}: {exc}")
        return None


def chart_retrieval(results: Path, plt, chinese: bool, outdir: Path) -> Optional[Path]:
    """检索三档对比：指标柱状图 + 延迟图。"""
    data = _load_json(results / "retrieval_comparison.json")
    if not data:
        print("跳过检索图表：未找到 retrieval_comparison.json（先跑 eval_retrieval）")
        return None

    rows = data.get("comparison_table") or data.get("retrieval") or []
    if isinstance(rows, dict):                                  # {preset: {...}}
        rows = [
            {"label": name, **detail}
            for name, detail in rows.items() if isinstance(detail, dict)
        ]
    if not rows:
        print("跳过检索图表：结果文件里没有三档对比数据")
        return None

    labels = [str(row.get("label") or row.get("preset") or row.get("name") or f"配置{i+1}")
              for i, row in enumerate(rows)]
    # 结果文件里的键名是 'hit@5' / 'recall@5' …，这里做一次兼容映射
    metric_keys = [("hit@5", "Hit@5"), ("mrr", "MRR"),
                   ("recall@5", "Recall@5"), ("precision@5", "Precision@5")]

    def value_of(row: Dict[str, Any], key: str) -> float:
        for candidate in (key, key.replace("@", "_at_"), key.replace("@", "")):
            if row.get(candidate) is not None:
                return float(row[candidate])
        return 0.0

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    width = 0.2
    positions = range(len(labels))
    for offset, (key, label) in enumerate(metric_keys):
        values = [value_of(row, key) for row in rows]
        axes[0].bar([p + offset * width for p in positions], values, width, label=label)
    axes[0].set_xticks([p + 1.5 * width for p in positions])
    axes[0].set_xticklabels(labels, fontsize=8)
    axes[0].set_ylim(0, 1.0)
    axes[0].set_title("检索三档指标对比" if chinese else "Retrieval metrics by preset")
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", alpha=0.3)

    latency = [float(row.get("avg_latency_ms") or row.get("latency_ms") or 0.0) for row in rows]
    axes[1].bar(range(len(labels)), latency, color="#d9534f")
    axes[1].set_xticks(range(len(labels)))
    axes[1].set_xticklabels(labels, fontsize=8, rotation=10)
    axes[1].set_yscale("log")
    axes[1].set_title("平均延迟（对数坐标）" if chinese else "Mean latency (log)")
    for index, value in enumerate(latency):
        axes[1].text(index, value, f"{value:.0f}", ha="center", va="bottom", fontsize=8)
    axes[1].grid(axis="y", alpha=0.3)

    target = outdir / "chart_retrieval_metrics.png"
    fig.savefig(target)
    plt.close(fig)
    print(f"已生成：{target}")
    return target


def chart_chunk_strategy(results: Path, plt, chinese: bool, outdir: Path) -> Optional[Path]:
    """分块策略对比：块数与平均字符。"""
    data = _load_json(results / "retrieval_comparison.json")
    if not data:
        return None
    rows = data.get("chunking") or {}
    rows = rows.get("rows") if isinstance(rows, dict) else rows
    if not rows:
        print("跳过分块图表：结果文件里没有分块策略数据")
        return None

    labels = [f"{row.get('strategy', '?')}/{row.get('chunk_size', '?')}" for row in rows]
    chunks = [int(row.get("chunk_count") or row.get("chunks") or 0) for row in rows]
    avg_chars = [float(row.get("avg_chars") or 0.0) for row in rows]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    axes[0].bar(labels, chunks, color="#5bc0de")
    axes[0].set_title("各策略文本块数" if chinese else "Chunk count per strategy")
    axes[0].tick_params(axis="x", labelrotation=25, labelsize=8)
    axes[0].grid(axis="y", alpha=0.3)

    axes[1].bar(labels, avg_chars, color="#5cb85c")
    axes[1].set_title("各策略平均字符数" if chinese else "Avg chars per chunk")
    axes[1].tick_params(axis="x", labelrotation=25, labelsize=8)
    axes[1].grid(axis="y", alpha=0.3)

    target = outdir / "chart_chunk_strategy.png"
    fig.savefig(target)
    plt.close(fig)
    print(f"已生成：{target}")
    return target


def chart_agent(results: Path, plt, chinese: bool, outdir: Path) -> List[Path]:
    """Agent 决策层：准确率 / 轮次 / 延迟 / Token。"""
    produced: List[Path] = []
    payload = _load_json(results / "agent_evaluation.json")
    if not payload:
        print("跳过 Agent 图表：未找到 agent_evaluation.json"
              "（先跑 python -m eval.scripts.eval_agent）")
        return produced

    summary = payload.get("summary") or {}
    meta = payload.get("meta") or {}
    tool = summary.get("tool_selection") or {}
    by_type = tool.get("by_type") or {}
    iterations = summary.get("iterations") or {}
    latency = summary.get("latency_ms") or {}
    tokens = summary.get("tokens") or {}
    records = payload.get("records") or []

    # 图 1：准确率（总 + 分类型）与平均轮次
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    names = ["全部"] if not by_type else ["全部"] + list(by_type.keys())
    values = [float(tool.get("accuracy") or 0.0)]
    for kind, info in by_type.items():
        judged = int(info.get("judged") or 0)
        values.append(float(info.get("correct") or 0) / judged if judged else 0.0)
    axes[0].bar(names, values, color="#337ab7")
    axes[0].set_ylim(0, 1.0)
    axes[0].axhline(0.75, color="orange", linestyle="--", linewidth=1,
                    label="75% 参考线")
    axes[0].set_title("工具选择准确率" if chinese else "Tool-selection accuracy")
    axes[0].legend(fontsize=8)
    for index, value in enumerate(values):
        axes[0].text(index, value, f"{value:.0%}", ha="center", va="bottom", fontsize=8)
    axes[0].tick_params(axis="x", labelsize=8)
    axes[0].grid(axis="y", alpha=0.3)

    round_labels = ["平均轮次", "中位数", "最大"]
    round_values = [float(iterations.get("mean") or 0.0),
                    float(iterations.get("median") or 0.0),
                    float(iterations.get("max") or 0.0)]
    axes[1].bar(round_labels, round_values, color="#8e44ad")
    axes[1].set_title("Agent 推理轮次" if chinese else "Agent reasoning rounds")
    for index, value in enumerate(round_values):
        axes[1].text(index, value, f"{value:.2f}", ha="center", va="bottom", fontsize=8)
    axes[1].grid(axis="y", alpha=0.3)

    target = outdir / "chart_agent_metrics.png"
    fig.savefig(target)
    plt.close(fig)
    produced.append(target)
    print(f"已生成：{target}")

    # 图 2：逐条延迟散点 + Token 分布
    if records:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
        ok = [record for record in records if "error" not in record]
        delays = [float(record.get("elapsed_ms") or 0.0) for record in ok]
        axes[0].plot(range(1, len(delays) + 1), delays, marker="o", markersize=3,
                     linewidth=1, color="#e67e22")
        axes[0].axhline(float(latency.get("mean") or 0), color="red", linestyle="--",
                        linewidth=1, label=f"均值 {float(latency.get('mean') or 0):.0f} ms")
        axes[0].set_xlabel("问题序号" if chinese else "question #")
        axes[0].set_ylabel("延迟 (ms)" if chinese else "latency (ms)")
        axes[0].set_title("逐条端到端延迟" if chinese else "Per-question latency")
        axes[0].legend(fontsize=8)
        axes[0].grid(alpha=0.3)

        values = [int(record.get("total_tokens") or 0) for record in ok]
        axes[1].hist(values, bins=min(10, max(3, len(values) // 3)), color="#16a085")
        axes[1].set_xlabel("Token/次" if chinese else "tokens per run")
        axes[1].set_ylabel("问题数" if chinese else "questions")
        axes[1].set_title("Token 消耗分布" if chinese else "Token distribution")
        axes[1].grid(axis="y", alpha=0.3)

        target = outdir / "chart_agent_latency_tokens.png"
        fig.savefig(target)
        plt.close(fig)
        produced.append(target)
        print(f"已生成：{target}")

    print(f"数据来源：{meta.get('qa')} ｜ LLM：{meta.get('llm')} ｜ 生成时间：{meta.get('generated_at')}")
    if float(tokens.get("mean") or 0) == 0 and meta.get("routing_only"):
        print("提示：本次结果是 --routing-only 模式，延迟/Token 图为空属预期")
    return produced


def main() -> int:
    parser = argparse.ArgumentParser(description="生成系统评测报告用的图表")
    parser.add_argument("--results", default=DEFAULT_RESULTS, help="结果目录")
    parser.add_argument("--outdir", default=DEFAULT_RESULTS, help="图片输出目录")
    args = parser.parse_args()

    results = Path(args.results)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    print("=" * 74)
    print("生成评测图表（交付物 2：含图表）")
    print("=" * 74)
    plt, chinese = _setup_matplotlib()

    produced: List[Path] = []
    for chart in (chart_retrieval, chart_chunk_strategy):
        target = chart(results, plt, chinese, outdir)
        if target:
            produced.append(target)
    produced.extend(chart_agent(results, plt, chinese, outdir))

    print()
    if produced:
        print(f"共生成 {len(produced)} 张图：")
        for path in produced:
            print(f"  - {path}（{path.stat().st_size / 1024:.1f} KB）")
        print("报告引用方式：`![说明](results/{name})`".format(name=produced[0].name))
    else:
        print("未生成任何图：请先跑 eval_retrieval 与 eval_agent 生成结果文件")
    return 0 if produced else 1


if __name__ == "__main__":
    raise SystemExit(main())
