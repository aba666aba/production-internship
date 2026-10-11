"""模块五 5.5.2 · Agent 决策层评测（工具选择准确率 / 平均推理轮次 / 路由收益 / 延迟与 Token）。

对应课程方案5.5.2 表中「Agent 决策」与「端到端响应」两行 —— 这两行此前只有
`scripts/verify_agent.py` 的协议级自检（47 项），**没有质量口径的实测数据**，
`docs/系统评测报告.md` 中一直标注为"待补"。本脚本把它补齐。

用法::

    # 离线（推荐，不依赖模型/网络）：脚本化 LLM + 本地索引
    python -m eval.scripts.eval_agent --qa eval/dataset/qa_pairs.jsonl --llm scripted

    # 接真实本地小模型（慢，但反映真实决策质量）
    python -m eval.scripts.eval_agent --llm ollama --llm-model qwen2.5:1.5b --limit 20

    # 只看路由（零 Token，秒级）
    python -m eval.scripts.eval_agent --llm scripted --routing-only

指标口径：

- **工具选择准确率**：按问题类型判定"期望工具"（见 EXPECTED_TOOL_BY_TYPE），
  与 Agent 实际首个成功调用的工具比对；路由短路命中同样算对。
- **平均推理轮次**：``AgentResult.iterations`` 的均值（路由短路为 0 轮）。
- **路由收益**：路由短路的问题其推理 Token 为 0，与非短路问题对比给出节省比例。
- **端到端延迟 / Token**：``elapsed_ms`` 与 ``total_tokens`` 的均值、中位数、P90。
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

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

DEFAULT_QA = "eval/dataset/qa_pairs.jsonl"
DEFAULT_OUTPUT = "eval/results/agent_evaluation"

#: 问题类型 → 期望工具。用于"工具选择准确率"的判定基准。
#: 说明：事实/对比/归纳/推理四类都应以知识库检索为主 —— 本项目语料是教材与论文，
#: 这四类问题的答案都在文献里；元信息类问题才期望走 paper_meta。
EXPECTED_TOOL_BY_TYPE: Dict[str, str] = {
    "factual": "kb_search",
    "comparative": "kb_search",
    "summarizing": "kb_search",
    "reasoning": "kb_search",
    "metadata": "paper_meta",
    "time": "current_time",
    "arithmetic": "calculator",
    "keywords": "keyword_extract",
}


def load_qa(path: str | Path, limit: Optional[int] = None) -> List[Dict[str, Any]]:
    """读取评测集（JSONL）。"""
    items: List[Dict[str, Any]] = []
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            items.append(json.loads(line))
    return items[:limit] if limit else items


def expected_tool(item: Dict[str, Any]) -> str:
    """该问题期望 Agent 使用哪个工具。"""
    explicit = item.get("expected_tool")
    if explicit:
        return str(explicit)
    return EXPECTED_TOOL_BY_TYPE.get(str(item.get("type", "")), "")


def _percentile(values: Sequence[float], ratio: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(round(ratio * (len(ordered) - 1)))))
    return float(ordered[index])


def build_agent(args: argparse.Namespace):
    """按模式装配 Agent：scripted（脚本化 LLM）/ ollama / local / extractive。

    注意：``build_agent()`` 不接收模型名参数（配置由 ``src.config.settings`` 决定），
    所以要换模型必须**在构造前**设置 ``LLM_MODEL`` 环境变量并重载配置 —— 这正是
    命令行 ``--llm-model`` 的实现方式。
    """
    import importlib
    import os

    from src.agent import build_agent as build

    if args.llm == "scripted":
        # 脚本化 LLM：让脚本**跟随路由器给出的工具建议**（没有建议时退回 kb_search），
        # 然后收尾作答。这样测的是"控制流 + 路由决策"两条链路，且**不冒充模型质量**：
        # 如果让脚本无脑调 kb_search，工具选择准确率必然是 100%，那是测量假象。
        #
        # 性能提示：脚本化模式下每条问题都是一次**新的检索查询**，语义缓存难以命中，
        # 而 Rerank 档要为每条查询跑交叉编码器（本机 GPU 上约 0.3~1s/条，CPU 更慢）。
        # 因此本模式默认改用 `--retrieval-preset hybrid`（纯混合检索，不重排），
        # 把注意力放在"路由与工具选择"而不是排序质量上。
        import os

        if args.retrieval_preset:
            os.environ["RETRIEVAL_PRESET"] = args.retrieval_preset
        import importlib

        import src.config as config_module

        importlib.reload(config_module)

        from tests.unit.test_agent import ScriptedLLM

        agent = build(llm=ScriptedLLM(['{"thought": "占位", "final_answer": "占位"}']),
                      enable_llm=True)
        original_run = agent.run

        def run_scripted(question: str, session_id: str = "", **kwargs: Any):
            decision = agent.router.route(question) if agent.router is not None else None
            tool = (decision.tool if decision and decision.tool else "kb_search")
            arguments: Dict[str, Any] = {"query": question}
            if tool == "current_time":
                arguments = {}
            elif tool == "calculator":
                arguments = {"expression": question}
            elif tool == "keyword_extract":
                arguments = {"question": question}
            agent.llm.outputs = [
                json.dumps({"thought": "先按路由建议调用工具", "action": tool,
                            "action_input": arguments}, ensure_ascii=False),
                json.dumps({"thought": "资料已足够",
                            "final_answer": "（脚本化回答，用于链路评测）"},
                           ensure_ascii=False),
            ]
            return original_run(question, session_id, **kwargs)

        agent.run = run_scripted                        # type: ignore[method-assign]
        return agent

    # 真实模型：先设环境变量再重载配置，保证 Agent 与 RAG 链路都用同一个模型
    if args.llm_model:
        os.environ["LLM_MODEL"] = args.llm_model
    if args.llm != "ollama":
        os.environ["LLM_PROVIDER"] = args.llm
    import src.config as config_module

    importlib.reload(config_module)
    import src.generation as generation_module

    importlib.reload(generation_module)
    from src.agent import build_agent as build_reloaded

    return build_reloaded()


def run_case(agent: Any, item: Dict[str, Any]) -> Dict[str, Any]:
    """跑一条评测问题，采集工具选择、轮次、Token、延迟。"""
    question = str(item.get("question", "")).strip()
    started = time.perf_counter()
    try:
        result = agent.run(question, session_id=f"eval-{item.get('id', '')}")
    except Exception as exc:                                    # noqa: BLE001
        return {
            "id": item.get("id"), "type": item.get("type"), "question": question,
            "error": f"{type(exc).__name__}: {exc}",
            "expected_tool": expected_tool(item),
        }
    elapsed_ms = (time.perf_counter() - started) * 1000

    tool_steps = [step for step in result.steps if step.action]
    first_tool = tool_steps[0].action if tool_steps else ""
    routed = result.stopped_reason == "routed"
    citation_tools = {"kb_search", "paper_meta", "paper_compare", "summarizer"}

    return {
        "id": item.get("id"),
        "type": item.get("type"),
        "question": question,
        "expected_tool": expected_tool(item),
        "first_tool": first_tool,
        "used_tools": list(result.used_tools),
        "routed_shortcut": routed,
        "iterations": int(result.iterations),
        "tool_calls": int(result.tool_calls),
        "tool_failures": int(result.tool_failures),
        "prompt_tokens": int(result.prompt_tokens),
        "completion_tokens": int(result.completion_tokens),
        "total_tokens": int(result.total_tokens),
        "elapsed_ms": round(elapsed_ms, 1),
        "stopped_reason": result.stopped_reason,
        "degraded": bool(result.degraded),
        "answer_chars": len(result.answer or ""),
        "citations": len(result.citations),
        "counted": first_tool in citation_tools or routed,
        "correct_tool": bool(first_tool) and first_tool == expected_tool(item),
    }


def summarize(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """把逐条结果汇总为 5.5.2 要求的指标。"""
    ok = [record for record in records if "error" not in record]
    errors = len(records) - len(ok)
    if not ok:
        return {"count": len(records), "errors": errors}

    routed = [record for record in ok if record["routed_shortcut"]]
    llm_path = [record for record in ok if not record["routed_shortcut"]]
    judged = [record for record in ok if record["expected_tool"]]

    def mean(values: Sequence[float]) -> float:
        return round(statistics.fmean(values), 4) if values else 0.0

    accuracy = (
        sum(1 for record in judged if record["correct_tool"]) / len(judged)
        if judged else 0.0
    )
    routed_tokens = [record["total_tokens"] for record in routed]
    llm_tokens = [record["total_tokens"] for record in llm_path]
    baseline = mean(routed_tokens + llm_tokens) or 1.0
    routed_mean = mean(routed_tokens)

    return {
        "count": len(records),
        "evaluated": len(ok),
        "errors": errors,
        "tool_selection": {
            "judged": len(judged),
            "correct": sum(1 for record in judged if record["correct_tool"]),
            "accuracy": round(accuracy, 4),
            "by_type": {
                kind: {
                    "judged": sum(1 for r in judged if r["type"] == kind),
                    "correct": sum(1 for r in judged if r["type"] == kind and r["correct_tool"]),
                }
                for kind in sorted({str(r["type"]) for r in judged})
            },
        },
        "iterations": {
            "mean": mean([record["iterations"] for record in ok]),
            "median": round(statistics.median([record["iterations"] for record in ok]), 2),
            "max": max(record["iterations"] for record in ok),
        },
        "routing": {
            "shortcut_count": len(routed),
            "shortcut_ratio": round(len(routed) / len(ok), 4),
            "shortcut_tokens_mean": routed_mean,
            "llm_path_tokens_mean": mean(llm_tokens),
            "token_saving_vs_llm_path": round(1 - routed_mean / (mean(llm_tokens) or 1.0), 4)
            if llm_tokens else 0.0,
            "token_saving_vs_all_mean": round(1 - routed_mean / baseline, 4),
        },
        "latency_ms": {
            "mean": mean([record["elapsed_ms"] for record in ok]),
            "median": round(statistics.median([record["elapsed_ms"] for record in ok]), 1),
            "p90": round(_percentile([record["elapsed_ms"] for record in ok], 0.9), 1),
        },
        "tokens": {
            "total": sum(record["total_tokens"] for record in ok),
            "prompt_total": sum(record["prompt_tokens"] for record in ok),
            "completion_total": sum(record["completion_tokens"] for record in ok),
            "mean": mean([record["total_tokens"] for record in ok]),
        },
        "tools_used": {
            name: sum(1 for record in ok if name in record["used_tools"])
            for name in sorted({tool for record in ok for tool in record["used_tools"]})
        },
        "tool_failures": sum(record["tool_failures"] for record in ok),
        "degraded": sum(1 for record in ok if record["degraded"]),
        "stopped_reasons": {
            reason: sum(1 for record in ok if record["stopped_reason"] == reason)
            for reason in sorted({record["stopped_reason"] for record in ok})
        },
        "citations_total": sum(record["citations"] for record in ok),
    }


def markdown_table(summary: Dict[str, Any], meta: Dict[str, Any]) -> str:
    """渲染可直接贴进《系统评测报告》的 Markdown 片段。"""
    tool = summary.get("tool_selection", {})
    iterations = summary.get("iterations", {})
    routing = summary.get("routing", {})
    latency = summary.get("latency_ms", {})
    tokens = summary.get("tokens", {})
    lines = [
        "# Agent 决策层评测结果",
        "",
        f"- 评测集：`{meta['qa']}`（{summary.get('count', 0)} 条，成功 "
        f"{summary.get('evaluated', 0)} 条，异常 {summary.get('errors', 0)} 条）",
        f"- LLM：`{meta['llm']}` ｜ Embedding：`{meta['embedding']}` ｜ 索引块数：{meta['index_size']}",
        f"- 生成时间：{meta['generated_at']}",
        "",
        "## 5.5.2 Agent 决策指标",
        "",
        "| 指标 | 数值 |",
        "| --- | --- |",
        f"| 工具选择准确率 | **{tool.get('accuracy', 0):.4f}**"
        f"（{tool.get('correct', 0)}/{tool.get('judged', 0)}） |",
        f"| 平均推理轮次 | **{iterations.get('mean', 0):.2f}** 轮"
        f"（中位数 {iterations.get('median', 0)}，最大 {iterations.get('max', 0)}） |",
        f"| 路由短路占比 | {routing.get('shortcut_ratio', 0):.1%}"
        f"（{routing.get('shortcut_count', 0)}/{summary.get('evaluated', 0)}） |",
        f"| 路由收益（短路 Token vs LLM 路径） | 短路均值 "
        f"{routing.get('shortcut_tokens_mean', 0):.0f} vs LLM 路径均值 "
        f"{routing.get('llm_path_tokens_mean', 0):.0f}，**节省 "
        f"{routing.get('token_saving_vs_llm_path', 0):.1%}** |",
        "",
        "## 5.5.2 端到端响应",
        "",
        "| 指标 | 数值 |",
        "| --- | --- |",
        f"| 平均延迟 | {latency.get('mean', 0):.0f} ms（中位数 {latency.get('median', 0):.0f}，"
        f"P90 {latency.get('p90', 0):.0f}） |",
        f"| 平均 Token | {tokens.get('mean', 0):.0f}/次（累计 {tokens.get('total', 0)}） |",
        f"| 引用条数合计 | {summary.get('citations_total', 0)} |",
        f"| 工具调用失败 | {summary.get('tool_failures', 0)} 次 |",
        f"| 降级次数 | {summary.get('degraded', 0)} 次 |",
        "",
        "## 工具使用分布",
        "",
        "| 工具 | 使用次数 |",
        "| --- | --- |",
    ]
    for name, count in (summary.get("tools_used") or {}).items():
        lines.append(f"| `{name}` | {count} |")
    lines += [
        "",
        "## 停止原因分布",
        "",
        "| 原因 | 次数 |",
        "| --- | --- |",
    ]
    for reason, count in (summary.get("stopped_reasons") or {}).items():
        lines.append(f"| `{reason}` | {count} |")
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Agent 决策层评测（5.5.2）")
    parser.add_argument("--qa", default=DEFAULT_QA, help=f"评测集（默认 {DEFAULT_QA}）")
    parser.add_argument("--limit", type=int, default=None, help="只评测前 N 条")
    parser.add_argument("--llm", default="scripted",
                        choices=["scripted", "ollama", "local", "extractive"],
                        help="LLM 后端（scripted=离线脚本化，秒级）")
    parser.add_argument("--llm-model", default="", help="LLM 模型名（如 qwen2.5:1.5b）")
    parser.add_argument("--routing-only", action="store_true",
                        help="只统计路由判定，不跑 Agent（零 Token）")
    parser.add_argument("--retrieval-preset", default="hybrid",
                        choices=["hybrid", "hybrid_rerank", "vector_only", ""],
                        help="检索档位（脚本化模式默认 hybrid：跳过交叉编码器重排，快很多）")
    parser.add_argument("--output", default=DEFAULT_OUTPUT, help="输出前缀（不含扩展名）")
    args = parser.parse_args()

    from src.config import settings

    items = load_qa(args.qa, args.limit)
    print("=" * 78)
    print("Agent 决策层评测（课程方案5.5.2）")
    print("=" * 78)
    print(f"评测集：{args.qa}（{len(items)} 条） ｜ LLM：{args.llm} ｜ 模式："
          f"{'仅路由' if args.routing_only else '完整问答'}")
    print()

    index_size = 0
    embedding_name = settings.model.embedding_model
    if args.routing_only:
        from src.agent import build_agent as build

        agent = build(enable_llm=False, build_pipeline=False)
        records = []
        for item in items:
            decision = agent.router.route(str(item.get("question", "")))
            records.append({
                "id": item.get("id"), "type": item.get("type"),
                "question": item.get("question"), "expected_tool": expected_tool(item),
                "first_tool": decision.tool, "used_tools": [decision.tool] if decision.tool else [],
                "routed_shortcut": bool(decision.shortcut),
                "iterations": 0, "tool_calls": 0, "tool_failures": 0,
                "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0,
                "elapsed_ms": 0.0, "stopped_reason": "routed" if decision.shortcut else "planned",
                "degraded": False, "answer_chars": 0, "citations": 0,
                "counted": bool(decision.tool),
                "correct_tool": bool(decision.tool) and decision.tool == expected_tool(item),
            })
    else:
        agent = build_agent(args)
        try:
            index_size = int(agent.registry.get("kb_search").index_size())
        except Exception:                                       # noqa: BLE001
            index_size = 0
        records = []
        for index, item in enumerate(items, start=1):
            record = run_case(agent, item)
            records.append(record)
            flag = "✓" if record.get("correct_tool") else "✗"
            print(f"[{index}/{len(items)}] {flag} {str(item.get('question'))[:38]:38s} "
                  f"期望={record['expected_tool'] or '-':14s} 实际={record.get('first_tool') or '-':14s} "
                  f"轮次={record.get('iterations', 0)} Token={record.get('total_tokens', 0)} "
                  f"{record.get('elapsed_ms', 0):.0f}ms")

    summary = summarize(records)
    meta = {
        "qa": args.qa,
        "llm": args.llm + (f":{args.llm_model}" if args.llm_model else ""),
        "embedding": embedding_name,
        "index_size": index_size,
        "routing_only": args.routing_only,
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }

    print()
    print("=" * 78)
    tool = summary.get("tool_selection", {})
    iterations = summary.get("iterations", {})
    routing = summary.get("routing", {})
    latency = summary.get("latency_ms", {})
    print(f"工具选择准确率：{tool.get('accuracy', 0):.4f}（{tool.get('correct', 0)}/{tool.get('judged', 0)}）")
    print(f"平均推理轮次：{iterations.get('mean', 0):.2f} ｜ 平均延迟：{latency.get('mean', 0):.0f} ms "
          f"｜ 平均 Token：{summary.get('tokens', {}).get('mean', 0):.0f}")
    print(f"路由短路：{routing.get('shortcut_count', 0)} 条（{routing.get('shortcut_ratio', 0):.1%}），"
          f"短路 Token 均值 {routing.get('shortcut_tokens_mean', 0):.0f} vs LLM 路径 "
          f"{routing.get('llm_path_tokens_mean', 0):.0f}，节省 {routing.get('token_saving_vs_llm_path', 0):.1%}")
    print("=" * 78)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    (output.with_suffix(".json")).write_text(
        json.dumps({"meta": meta, "summary": summary, "records": records},
                   ensure_ascii=False, indent=2), encoding="utf-8")
    (output.with_suffix(".md")).write_text(markdown_table(summary, meta), encoding="utf-8")
    print(f"结果已写入：{output.with_suffix('.json')} 与 {output.with_suffix('.md')}")
    return 0 if summary.get("errors", 0) == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
