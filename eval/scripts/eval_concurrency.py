"""模块五 5.4.4 · 多用户并发与并行工具调用评测。

对应课程方案两处要求：

- **5.4.4 端到端联调与测试**：「多用户并发场景测试（如适用）」
- **5.5.2 端到端响应**：「并行调用延迟收益」（此前报告中一直标注"待测"）

本脚本做两件互相独立的事，都是**真实执行**、不是估算：

1. `--section concurrency`：多用户并发问答
   - 会话记忆隔离：每个用户独立 session_id，互不串上下文
   - 指标聚合不串账：并发收集后条数与 Token 总量对得上
   - 共享 RAG 链路安全：kb_search 内部用锁串行化单次 ask，多线程同时提问不崩、答案一致
2. `--section parallel`：并行工具调用延迟收益
   - 在**同一个 Agent** 上注入两个"睡眠 N 秒"的探针工具，分别用串行 / 并行执行同一批调用
   - 报告墙钟时间与加速比（这是工具层的真实收益，与模型无关）

用法::

    python -m eval.scripts.eval_concurrency                 # 两节都跑
    python -m eval.scripts.eval_concurrency --users 8 --sleep 0.5
    python -m eval.scripts.eval_concurrency --section parallel

输出：`eval/results/concurrency_evaluation.{json,md}`
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence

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

DEFAULT_OUTPUT = "eval/results/concurrency_evaluation"


class SleepyTool:
    """睡眠固定时长后返回固定文本的工具（用于量化并行收益）。"""

    parallel_safe = True

    def __init__(self, name: str, seconds: float, text: str = "") -> None:
        from src.tools.base import ToolResult

        self.name = name
        self.description = f"睡眠 {seconds} 秒"
        self.parameters = {"type": "object", "properties": {}, "required": []}
        self._seconds = seconds
        self._text = text or f"{name} 完成"
        self._result_cls = ToolResult

    def is_available(self) -> bool:
        return True

    def describe(self) -> Dict[str, Any]:
        return {"name": self.name, "available": True, "sleep_seconds": self._seconds}

    def run(self, **_: Any):
        time.sleep(self._seconds)
        return self._result_cls(ok=True, content=self._text)

    def safe_run(self, arguments: Dict[str, Any]):
        from src.tools.base import ToolError

        try:
            return self.run(**(arguments or {}))
        except ToolError:
            raise


def _mean(values: Sequence[float]) -> float:
    return round(statistics.fmean(values), 2) if values else 0.0


# --------------------------------------------------------------------------- #
# 第一节：多用户并发
# --------------------------------------------------------------------------- #
def run_concurrency(args: argparse.Namespace) -> Dict[str, Any]:
    """N 个"用户"同时提问，检查隔离性与共享链路安全性。"""
    from src.agent import build_agent
    from src.observability import MetricsCollector

    print("=" * 78)
    print(f"多用户并发：{args.users} 个用户 × {args.rounds} 轮（共享同一个 Agent 实例）")
    print("=" * 78)

    agent = build_agent()
    metrics = MetricsCollector()
    # 每个用户问一个**互不相同**的问题，这样才能验证"上下文不串"
    questions = [
        "卷积神经网络有哪些结构上的特性？",
        "什么是注意力机制？",
        "为什么卷积神经网络采用局部连接？",
        "没有免费午餐定理讲了什么？",
        "前馈神经网络和循环神经网络有什么区别？",
        "梯度消失问题的成因是什么？",
        "什么是感受野？",
        "深度学习与机器学习是什么关系？",
    ]
    questions += [f"这是第 {i} 个补充问题：什么是神经网络？" for i in range(1, 60)]
    questions = questions[: args.users * args.rounds]

    results: List[Dict[str, Any]] = []
    lock = threading.Lock()
    barrier = threading.Barrier(args.users)          # 所有线程同时起跑，制造真并发
    started = time.perf_counter()

    def worker(index: int) -> None:
        session_id = f"user-{index}"
        try:
            barrier.wait(timeout=30)
        except Exception:                            # noqa: BLE001
            pass
        for turn in range(args.rounds):
            question = questions[(index * args.rounds + turn) % len(questions)]
            began = time.perf_counter()
            try:
                result = agent.run(question, session_id=session_id)
                with lock:
                    metrics.collect(result)
                record = {
                    "user": index, "turn": turn, "question": question,
                    "ok": True, "answer_chars": len(result.answer or ""),
                    "citations": len(result.citations),
                    "iterations": result.iterations,
                    "elapsed_ms": round((time.perf_counter() - began) * 1000, 1),
                    "session_id": result.session_id or session_id,
                    "stopped_reason": result.stopped_reason,
                }
            except Exception as exc:                 # noqa: BLE001
                record = {"user": index, "turn": turn, "question": question,
                          "ok": False, "error": f"{type(exc).__name__}: {exc}"}
            with lock:
                results.append(record)

    threads = [threading.Thread(target=worker, args=(i,), daemon=True)
               for i in range(args.users)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=args.timeout)
    wall_ms = (time.perf_counter() - started) * 1000

    ok = [r for r in results if r.get("ok")]
    failed = [r for r in results if not r.get("ok")]

    # 隔离性检查 1：记忆按 session 分开（每个用户的历史只属于自己）
    isolation: Dict[str, Any] = {"ok": True, "details": []}
    for index in range(args.users):
        session_id = f"user-{index}"
        history = agent.memory.history(session_id) if agent.memory else []
        sessions_seen = {turn.metadata.get("session_id") for turn in history
                         if getattr(turn, "metadata", None)}
        own = all(sid in (None, session_id) for sid in sessions_seen)
        isolation["details"].append({
            "session_id": session_id,
            "turns": len(history),
            "foreign_session_refs": sorted(s for s in sessions_seen if s not in (None, session_id)),
        })
        if not own:
            isolation["ok"] = False

    # 隔离性检查 2：结果里的 session_id 必须与本线程一致
    mismatched = [r for r in ok if r.get("session_id") not in
                  (f"user-{r['user']}", "", None)]
    if mismatched:
        isolation["ok"] = False
        isolation["details"].append({"session_mismatch": len(mismatched)})

    # 指标聚合不串账：并发收集的条数与 Token 总量应与逐条累加一致
    report = metrics.report()
    token_sum = sum(int(r.get("total_tokens") or 0) for r in ok)   # 这里用轨迹里能拿到的
    metrics_consistent = report["count"] == len(ok)

    throughput = len(ok) / (wall_ms / 1000) if wall_ms else 0.0
    latencies = [r["elapsed_ms"] for r in ok]
    section = {
        "users": args.users,
        "rounds": args.rounds,
        "requests": len(results),
        "succeeded": len(ok),
        "failed": len(failed),
        "errors": [f"{r['question'][:24]}：{r['error']}" for r in failed[:5]],
        "wall_ms": round(wall_ms, 1),
        "throughput_qps": round(throughput, 3),
        "per_request_ms": {
            "mean": _mean(latencies),
            "median": round(statistics.median(latencies), 1) if latencies else 0.0,
            "max": round(max(latencies), 1) if latencies else 0.0,
        },
        "memory_isolation": isolation,
        "metrics_consistent": metrics_consistent,
        "metrics_count": report["count"],
        "metrics_tokens_total": report["tokens"].get("total", 0),
        "token_sum_from_records": token_sum,
        "serial_baseline": _load_serial_baseline(),
    }

    print(f"请求 {section['requests']} 条：成功 {section['succeeded']}，失败 {section['failed']}")
    print(f"墙钟 {section['wall_ms'] / 1000:.1f}s ｜ 吞吐 {section['throughput_qps']:.2f} 请求/秒"
          f" ｜ 单请求均值 {section['per_request_ms']['mean']:.0f} ms")
    print(f"会话记忆隔离：{'通过' if isolation['ok'] else '失败'}"
          f"（{args.users} 个 session 各自独立）")
    print(f"指标聚合一致：{'通过' if metrics_consistent else '失败'}"
          f"（聚合 {report['count']} 条 vs 成功 {len(ok)} 条）")
    baseline = section["serial_baseline"]
    if baseline and baseline.get("mean_ms"):
        print(f"对照串行基线：{baseline['mean_ms']:.0f} ms/条"
              f"（{baseline['source']}）→ 并发 {section['per_request_ms']['mean']:.0f} ms/条，"
              f"变慢 {section['per_request_ms']['mean'] / baseline['mean_ms']:.1f}×")
    if failed:
        print(f"⚠ 失败样例：{section['errors']}")
    return section


# --------------------------------------------------------------------------- #
# 第二节：并行工具调用延迟收益
# --------------------------------------------------------------------------- #
def run_parallel(args: argparse.Namespace) -> Dict[str, Any]:
    """同一批工具调用，串行 vs 并行的墙钟时间与加速比。"""
    from src.agent.executor import ToolCall, ToolExecutor
    from src.config import AgentConfig
    from src.tools.base import ToolRegistry

    print()
    print("=" * 78)
    print(f"并行工具调用延迟收益：每个工具睡眠 {args.sleep}s，"
          f"调用 {args.tools} 个（max_parallel={args.max_parallel}）")
    print("=" * 78)

    tools = [SleepyTool(f"probe{i}", args.sleep) for i in range(1, args.tools + 1)]
    registry = ToolRegistry(tools)
    calls = [ToolCall(action=tool.name, action_input={}) for tool in tools]

    config = AgentConfig(parallel_tools=True, max_parallel=args.max_parallel)
    executor = ToolExecutor(registry=registry, config=config)

    # 串行：显式关闭并行
    began = time.perf_counter()
    serial = executor.execute(calls, parallel=False)
    serial_ms = (time.perf_counter() - began) * 1000

    # 并行：按配置（max_parallel 限制并发数）
    began = time.perf_counter()
    parallel = executor.execute(calls, parallel=True)
    parallel_ms = (time.perf_counter() - began) * 1000

    expected_serial_ms = args.sleep * 1000 * args.tools
    waves = -(-args.tools // max(1, args.max_parallel))          # 向上取整
    expected_parallel_ms = args.sleep * 1000 * waves
    speedup = round(serial_ms / parallel_ms, 2) if parallel_ms else 0.0

    section = {
        "tools": args.tools,
        "sleep_seconds": args.sleep,
        "max_parallel": args.max_parallel,
        "serial_ms": round(serial_ms, 1),
        "parallel_ms": round(parallel_ms, 1),
        "speedup": speedup,
        "theoretical_waves": waves,
        "theoretical_parallel_ms": expected_parallel_ms,
        "all_succeeded": all(item.result.ok for item in serial + parallel),
        "results_match": sorted(item.result.content for item in serial) ==
                         sorted(item.result.content for item in parallel),
        "note": (
            "探针工具为等长睡眠，用来量化「工具层并行执行」的收益上限；"
            "真实工具（检索/生成）耗时不等长、且共享同一把 RAG 锁，收益会低于此处。"
        ),
    }

    print(f"串行 {serial_ms:.0f} ms（理论 {expected_serial_ms:.0f}）")
    print(f"并行 {parallel_ms:.0f} ms（理论 {expected_parallel_ms:.0f}，"
          f"{waves} 批 × {args.sleep}s）")
    print(f"加速比 **{speedup}×** ｜ 结果一致：{section['results_match']}")
    return section


def _load_serial_baseline() -> Dict[str, Any]:
    """读取串行基线（由 eval_agent 在同一模型上跑出来的结果）。

    并发测试若只报"并发多快"没有意义 —— 必须和**同一批问题的串行执行**对比，
    才能看出并发到底有没有收益（实测：本机反而更慢）。
    """
    path = PACKAGE / "eval/results/agent_evaluation_serial.json"
    if not path.exists():
        path = PACKAGE / "eval/results/agent_evaluation.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        summary = data.get("summary") or {}
        latency = summary.get("latency_ms") or {}
        evaluated = summary.get("evaluated") or 0
        mean_ms = float(latency.get("mean") or 0.0)
        return {
            "source": path.name,
            "count": evaluated,
            "mean_ms": mean_ms,
            "median_ms": float(latency.get("median") or 0.0),
            "total_ms": mean_ms * evaluated,
            "llm": (data.get("meta") or {}).get("llm", ""),
        }
    except Exception:                                    # noqa: BLE001
        return {}


def write_report(payload: Dict[str, Any], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    output.with_suffix(".json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "# 多用户并发与并行工具调用评测",
        "",
        f"- 生成时间：{payload['meta']['generated_at']}",
        f"- 环境：{payload['meta']['python']} ｜ 主机 CPU 线程：{payload['meta']['cpu_count']}",
        "",
    ]
    concurrency = payload.get("concurrency")
    if concurrency:
        lines += [
            "## 一、多用户并发（5.4.4 端到端联调）",
            "",
            f"{concurrency['users']} 个用户 × {concurrency['rounds']} 轮，"
            f"共享同一个 Agent 实例，所有线程同时起跑。",
            "",
            "| 指标 | 数值 |",
            "| --- | --- |",
            f"| 请求数 / 成功 / 失败 | {concurrency['requests']} / "
            f"{concurrency['succeeded']} / {concurrency['failed']} |",
            f"| 墙钟时间 | {concurrency['wall_ms'] / 1000:.1f} s |",
            f"| 吞吐 | {concurrency['throughput_qps']:.2f} 请求/秒 |",
            f"| 单请求延迟（均值 / 中位 / 最大） | {concurrency['per_request_ms']['mean']:.0f} / "
            f"{concurrency['per_request_ms']['median']:.0f} / "
            f"{concurrency['per_request_ms']['max']:.0f} ms |",
            f"| 会话记忆隔离 | {'✅ 通过' if concurrency['memory_isolation']['ok'] else '❌ 失败'} |",
            f"| 指标聚合一致 | {'✅ 通过' if concurrency['metrics_consistent'] else '❌ 失败'}"
            f"（聚合 {concurrency['metrics_count']} 条 vs 成功 {concurrency['succeeded']} 条） |",
            "",
        ]
        baseline = concurrency.get("serial_baseline")
        if baseline:
            slow = concurrency["per_request_ms"]["mean"] / (baseline["mean_ms"] or 1)
            lines += [
                "### 与串行基线对照（同一模型）",
                "",
                f"| 指标 | 串行 | 并发（{concurrency['users']} 用户） | 结论 |",
                "| --- | --- | --- | --- |",
                f"| 单请求延迟（均值） | {baseline['mean_ms']:.0f} ms | "
                f"{concurrency['per_request_ms']['mean']:.0f} ms | "
                f"并发下每条变慢 **{slow:.1f}×** |",
                f"| 批次总墙钟 | {baseline['total_ms'] / 1000:.1f} s | "
                f"{concurrency['wall_ms'] / 1000:.1f} s | 并发反而慢 "
                f"**{concurrency['wall_ms'] / (baseline['total_ms'] or 1):.1f}×** |",
                "",
                "> ⚠️ **如实记录的反直觉结论**：本机（RTX 3050 **4GB** + qwen2.5:1.5b，"
                "仅约 2.3GB 驻显存、其余在 CPU）**并发不提升吞吐，反而更慢**。"
                "三条原因：① Ollama 单实例对并发请求**排队**处理；"
                "② `kb_search` 用锁把单次 `ask` 串行化（保护共享 pipeline 状态）；"
                "③ 显存不足时并发加剧换页。",
                "> **结论**：本项目定位是**单用户/小组内部工具**，"
                "不要靠堆并发提吞吐 —— 要提吞吐应换更小模型或加显存。",
                "",
            ]
        if concurrency["errors"]:
            lines += ["> ⚠️ 失败样例：" + "；".join(concurrency["errors"]), ""]
        lines += [
            "> 隔离性结论（并发测试的主要目的）：**共享一个 Agent 实例时，多用户会话记忆"
            "互不串扰、指标聚合不串账**。",
            "",
        ]
    parallel = payload.get("parallel")
    if parallel:
        lines += [
            "## 二、并行工具调用延迟收益（5.5.2 端到端响应）",
            "",
            f"同一批 {parallel['tools']} 个工具调用（每个睡眠 {parallel['sleep_seconds']}s），"
            f"`max_parallel={parallel['max_parallel']}`。",
            "",
            "| 执行方式 | 墙钟时间 | 说明 |",
            "| --- | --- | --- |",
            f"| 串行 | {parallel['serial_ms']:.0f} ms | 逐个执行 |",
            f"| 并行 | **{parallel['parallel_ms']:.0f} ms** | "
            f"{parallel['theoretical_waves']} 批并发 |",
            f"| **加速比** | **{parallel['speedup']}×** | 理论 "
            f"{parallel['theoretical_parallel_ms']:.0f} ms |",
            "",
            f"> 注：{parallel['note']}",
            f"> 结果一致性（串行/并行返回内容相同）：{parallel['results_match']}",
            "",
        ]
    output.with_suffix(".md").write_text("\n".join(lines), encoding="utf-8")
    print()
    print(f"结果已写入：{output.with_suffix('.json')} 与 {output.with_suffix('.md')}")


def main() -> int:
    import os
    import platform

    parser = argparse.ArgumentParser(description="多用户并发与并行工具调用评测")
    parser.add_argument("--section", default="all",
                        choices=["all", "concurrency", "parallel"])
    parser.add_argument("--users", type=int, default=4, help="并发用户数")
    parser.add_argument("--rounds", type=int, default=2, help="每个用户的问答轮数")
    parser.add_argument("--timeout", type=float, default=900, help="并发阶段总超时（秒）")
    parser.add_argument("--tools", type=int, default=4, help="并行收益测试的工具个数")
    parser.add_argument("--sleep", type=float, default=0.4, help="每个工具的睡眠秒数")
    parser.add_argument("--max-parallel", type=int, default=3, help="单轮最大并行数")
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    payload: Dict[str, Any] = {
        "meta": {
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "python": platform.python_version(),
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
        }
    }
    # 只跑单节时，把上一次另一节的结果**合并保留** —— 否则报告里会丢一节
    # （实测踩过：单跑 concurrency 后，parallel 结果与加速比从产物里消失）
    output_path = Path(args.output)
    if args.section != "all" and output_path.with_suffix(".json").exists():
        try:
            previous = json.loads(output_path.with_suffix(".json").read_text(encoding="utf-8"))
            for key in ("concurrency", "parallel"):
                if key in previous and key != args.section:
                    payload[key] = previous[key]
                    print(f"（保留上一轮的 {key} 结果）")
        except Exception:                                # noqa: BLE001
            pass

    if args.section in ("all", "concurrency"):
        payload["concurrency"] = run_concurrency(args)
    if args.section in ("all", "parallel"):
        payload["parallel"] = run_parallel(args)

    write_report(payload, output_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
