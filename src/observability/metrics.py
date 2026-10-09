"""模块四 · 指标聚合（方案 5.4.2「Token 消耗与命中率统计」）。

把多次 ``AgentResult`` 聚合为一张可读的统计表，供前端「可观测性」面板与
评测报告直接使用。统计口径与 ``src.agent.AgentResult`` 的字段一一对应：

- Token：``prompt_tokens`` / ``completion_tokens``（路由短路时为 0）
- 延迟：``elapsed_ms``（一次完整问答的端到端耗时）
- 工具：``tool_calls`` / ``tool_failures`` / ``used_tools``
- 终止原因：``stopped_reason``（done / max_iterations / loop_detected / error / routed）
- 引用溯源：``citations`` 条数（答案可溯源性的间接度量）

不依赖 Streamlit / 重型依赖，纯标准库 + 可选 numpy 计算，可单测。
"""

from __future__ import annotations

from collections import Counter
from statistics import mean, median
from typing import Any, Dict, List, Sequence

from src.agent import AgentResult

# 停止原因 → 中文说明（前端与报告直接展示）
STOP_REASON_LABELS = {
    "done": "正常结束",
    "max_iterations": "达到最大轮次",
    "loop_detected": "检测到死循环",
    "error": "模型调用异常",
    "routed": "路由短路",
    "empty_question": "空问题",
}


def _as_dict(result: AgentResult | Dict[str, Any]) -> Dict[str, Any]:
    return result.to_dict() if isinstance(result, AgentResult) else dict(result)


class MetricsCollector:
    """按需累积 Agent 结果并输出聚合指标。

    用法::

        from src.observability import MetricsCollector

        collector = MetricsCollector()
        collector.collect(agent.run("论文 A 用了什么数据集？"))
        collector.collect(agent.run("论文 A 和 B 的方法有何不同？"))
        print(collector.report())
    """

    def __init__(self) -> None:
        self._results: List[Dict[str, Any]] = []

    # ------------------------------------------------------------------ #
    def collect(self, result: AgentResult | Dict[str, Any]) -> None:
        """累积一条 Agent 结果。"""
        self._results.append(_as_dict(result))

    def extend(self, results: Sequence[AgentResult | Dict[str, Any]]) -> None:
        for result in results:
            self.collect(result)

    def reset(self) -> None:
        self._results.clear()

    def count(self) -> int:
        return len(self._results)

    # ------------------------------------------------------------------ #
    def report(self) -> Dict[str, Any]:
        """输出聚合指标字典（全部可 JSON 序列化）。"""
        n = len(self._results)
        if n == 0:
            return {
                "count": 0,
                "tokens": {},
                "latency_ms": {},
                "tools": {},
                "stop_reasons": {},
                "citations": {},
                "degraded": 0,
            }

        prompt = [r.get("prompt_tokens", 0) for r in self._results]
        completion = [r.get("completion_tokens", 0) for r in self._results]
        total = [r.get("total_tokens", 0) for r in self._results]
        latency = [float(r.get("elapsed_ms") or 0.0) for r in self._results]
        tool_calls = [int(r.get("tool_calls") or 0) for r in self._results]
        tool_failures = [int(r.get("tool_failures") or 0) for r in self._results]
        citations = [len(r.get("citations") or []) for r in self._results]

        stop_counter: Counter = Counter(r.get("stopped_reason") or "done" for r in self._results)
        tool_counter: Counter = Counter()
        # 按工具分别统计 Token（对应《项目方案》5.4.2「每次 Agent 推理的 Token 消耗
        # （按工具调用分别统计）」）：每步的 completion_tokens 是**该步决策**的开销，
        # 因此把它归到该步调用的工具名下；不调工具的步归入 "(直接作答)"。
        token_by_tool: Dict[str, Dict[str, int]] = {}
        for r in self._results:
            for step in (r.get("steps") or []):
                if not isinstance(step, dict):
                    continue
                name = step.get("action") or "(直接作答)"
                bucket = token_by_tool.setdefault(name, {"calls": 0, "tokens": 0})
                if step.get("action"):
                    bucket["calls"] += 1
                bucket["tokens"] += int(step.get("completion_tokens") or 0)
        for r in self._results:
            for name in (r.get("used_tools") or []):
                tool_counter[name] += 1

        calls_total = sum(tool_calls)
        failures_total = sum(tool_failures)
        tokens_grand_total = sum(bucket["tokens"] for bucket in token_by_tool.values())

        return {
            "count": n,
            "tokens": {
                "prompt_total": int(sum(prompt)),
                "completion_total": int(sum(completion)),
                "total": int(sum(total)),
                "mean_total": round(mean(total), 1) if total else 0.0,
                # 按工具拆分的"决策 Token"（各步之和，口径见上）
                "by_tool": {
                    name: {
                        **bucket,
                        "share": round(bucket["tokens"] / tokens_grand_total, 4)
                        if tokens_grand_total else 0.0,
                    }
                    for name, bucket in sorted(
                        token_by_tool.items(), key=lambda item: item[1]["tokens"], reverse=True
                    )
                },
            },
            "latency_ms": {
                "mean": round(mean(latency), 1),
                "median": round(median(latency), 1),
                "max": round(max(latency), 1),
                "min": round(min(latency), 1),
            },
            "tools": {
                "calls_total": calls_total,
                "failures_total": failures_total,
                "success_rate": round(1 - failures_total / calls_total, 4) if calls_total else 1.0,
                "avg_calls_per_run": round(mean(tool_calls), 2) if tool_calls else 0.0,
                "used_tools": dict(tool_counter.most_common()),
            },
            "stop_reasons": {
                reason: {
                    "count": cnt,
                    "label": STOP_REASON_LABELS.get(reason, reason),
                }
                for reason, cnt in stop_counter.items()
            },
            "citations": {
                "total": int(sum(citations)),
                "avg_per_run": round(mean(citations), 2) if citations else 0.0,
            },
            "degraded": int(sum(1 for r in self._results if r.get("degraded"))),
        }

    def summary_text(self) -> str:
        """人类可读的指标摘要（CLI / 日志用）。"""
        report = self.report()
        if report["count"] == 0:
            return "（暂无数据）"
        tokens = report["tokens"]
        latency = report["latency_ms"]
        tools = report["tools"]
        reasons = "、".join(
            f"{v['label']} {v['count']}" for v in report["stop_reasons"].values()
        )
        return (
            f"共 {report['count']} 次问答：累计 Token {tokens['total']}（均值 {tokens['mean_total']}），"
            f"平均延迟 {latency['mean']} ms\n"
            f"工具调用 {tools['calls_total']} 次，成功率 {tools['success_rate']:.1%}；"
            f"停止原因：{reasons}"
        )

    def to_dict(self) -> Dict[str, Any]:
        return {"results": list(self._results), "report": self.report()}
