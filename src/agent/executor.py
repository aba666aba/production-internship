"""模块三 · 工具执行器（方案 5.3.3：并行调用 + 错误恢复 + 死循环终止）。

执行器负责 ReAct 循环里"把 Action 变成 Observation"这一段，集中处理四件麻烦事：

1. **并行调用** —— 一轮里模型可能给出多个互不依赖的工具调用
   （例如"同时查两篇论文的方法"），串行会白等两倍时间。
2. **超时控制** —— 任一工具卡住不能拖死整个 Agent。实现方式：
   把工具调用放进独立线程并 ``join(timeout)``；
   超时后如实返回"超时"结果，并允许重试或切换替代工具。
   （局限：Python 无法强杀线程，超时后该线程可能仍在后台跑完 —— 因为工具
   本身是只读的检索/计算，不会破坏状态；这一点在文档里如实说明。）
3. **重试与替代工具** —— 可重试的失败（超时、网络抖动）按 ``max_retries``
   退避重试；仍失败则按配置切换到替代工具（如 ``kb_search`` → ``keyword_extract``），
   保证 Agent 手里总有可用的 Observation，而不是直接崩掉。
4. **死循环防护** —— 同一「工具名 + 参数」被反复调用（小模型常见）时立刻判定
   循环，由循环层强制终止并提示用户。
"""

from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from src.config import AgentConfig
from src.tools.base import ToolRegistry, ToolResult


@dataclass
class ToolCall:
    """一次工具调用请求（对应模型给出的 ``action`` + ``action_input``）。"""

    action: str = ""
    action_input: Any = None
    thought: str = ""
    index: int = 0

    def arguments(self) -> Dict[str, Any]:
        payload = self.action_input
        if payload is None:
            return {}
        if isinstance(payload, Mapping):
            return dict(payload)
        return {"arguments": payload}

    def signature(self) -> str:
        """调用指纹：工具名 + 规范化参数（用于死循环检测）。"""
        try:
            args = json.dumps(self.arguments(), ensure_ascii=False, sort_keys=True)
        except TypeError:
            args = str(self.action_input)
        return f"{self.action}::{args}"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "action": self.action,
            "action_input": self.action_input,
            "thought": self.thought,
            "index": self.index,
        }


@dataclass
class ToolExecution:
    """一次工具调用的执行记录（含耗时、尝试次数、是否并行、是否走了替代工具）。"""

    call: ToolCall
    result: ToolResult
    attempts: int = 1
    elapsed_ms: float = 0.0
    parallel: bool = False
    timed_out: bool = False
    fallback_from: str = ""

    @property
    def ok(self) -> bool:
        return self.result.ok

    @property
    def observation(self) -> str:
        return self.result.content if self.result.ok else (self.result.error or "工具调用失败")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "call": self.call.to_dict(),
            "tool": self.result.tool,
            "ok": self.result.ok,
            "error": self.result.error,
            "observation": self.observation,
            "metadata": self.result.metadata,
            "attempts": self.attempts,
            "elapsed_ms": round(self.elapsed_ms, 1),
            "parallel": self.parallel,
            "timed_out": self.timed_out,
            "fallback_from": self.fallback_from,
        }


class RepeatedCallGuard:
    """死循环检测：同一「工具 + 参数」重复次数达到阈值即判定为循环。"""

    def __init__(self, max_repeats: int = 2) -> None:
        self.max_repeats = max(1, int(max_repeats))
        self._counts: Dict[str, int] = {}
        self._observations: Dict[str, str] = {}
        self._lock = threading.Lock()

    def observe(self, call: ToolCall, observation: str = "") -> int:
        signature = call.signature()
        with self._lock:
            self._counts[signature] = self._counts.get(signature, 0) + 1
            if observation:
                self._observations[signature] = observation[:200]
            return self._counts[signature]

    def is_repeating(self, call: ToolCall) -> bool:
        with self._lock:
            return self._counts.get(call.signature(), 0) >= self.max_repeats

    def looping_signature(self) -> str:
        with self._lock:
            for signature, count in self._counts.items():
                if count >= self.max_repeats:
                    return signature
        return ""

    def describe(self) -> str:
        signature = self.looping_signature()
        if not signature:
            return ""
        call, _, args = signature.partition("::")
        return f"检测到重复调用：{call}（参数 {args}）连续出现 ≥{self.max_repeats} 次"

    def counts(self) -> Dict[str, int]:
        with self._lock:
            return dict(self._counts)

    def reset(self) -> None:
        with self._lock:
            self._counts.clear()
            self._observations.clear()


_RETRYABLE_HINTS = ("超时", "timeout", "timed out", "连接", "connection", "网络", "network", "暂时")


class ToolExecutor:
    """按配置执行工具调用，并把所有失败都转成可读的 Observation。"""

    def __init__(
        self,
        registry: ToolRegistry,
        *,
        config: Optional[AgentConfig] = None,
        max_parallel: Optional[int] = None,
    ) -> None:
        self.registry = registry
        self.config = config or AgentConfig()
        self.max_parallel = max(1, int(max_parallel or self.config.max_parallel))

    # ------------------------------------------------------------------ #
    # 对外入口
    # ------------------------------------------------------------------ #
    def execute(
        self,
        calls: Sequence[ToolCall],
        *,
        context: Optional[Mapping[str, Any]] = None,
        parallel: Optional[bool] = None,
        guard: Optional[RepeatedCallGuard] = None,
    ) -> List[ToolExecution]:
        """执行一批工具调用。

        Args:
            calls: 本轮要执行的调用（顺序即模型给出的顺序）。
            context: 运行时上下文，用于补齐 ``context_parameters``（如 session_id）。
            parallel: 是否并行；缺省遵循 ``config.parallel_tools``。
            guard: 死循环检测器；传入时记录每次调用。
        """
        pending = [call for call in calls if call.action]
        if not pending:
            return []

        allow_parallel = self.config.parallel_tools if parallel is None else bool(parallel)
        runnable = [call for call in pending if self._is_parallel_safe(call)]
        runnable_ids = {id(call) for call in runnable}
        keep_serial = [call for call in pending if id(call) not in runnable_ids]

        executions: List[ToolExecution] = []
        if allow_parallel and len(runnable) > 1:
            executions.extend(self._execute_parallel(runnable, context=context, guard=guard))
        else:
            for call in runnable:
                executions.append(self._execute_one(call, context=context, guard=guard, parallel=False))
        for call in keep_serial:
            executions.append(self._execute_one(call, context=context, guard=guard, parallel=False))

        order = {id(call): position for position, call in enumerate(pending)}
        executions.sort(key=lambda item: order.get(id(item.call), 0))
        return executions

    def execute_single(
        self, call: ToolCall, *, context: Optional[Mapping[str, Any]] = None
    ) -> ToolExecution:
        return self._execute_one(call, context=context, guard=None, parallel=False)

    # ------------------------------------------------------------------ #
    # 内部实现
    # ------------------------------------------------------------------ #
    def _is_parallel_safe(self, call: ToolCall) -> bool:
        tool = self.registry.get(call.action)
        if tool is None:
            return True                      # 未知工具的错误处理很快，无需串行
        return bool(getattr(tool, "parallel_safe", True))

    def _execute_parallel(
        self,
        calls: Sequence[ToolCall],
        *,
        context: Optional[Mapping[str, Any]],
        guard: Optional[RepeatedCallGuard],
    ) -> List[ToolExecution]:
        """一批工具调用各起一个线程并行执行，再按预算超时收集结果。

        收集用 ``id(call)`` 作键：``ToolCall`` 是 dataclass，若两轮出现完全相同的
        调用，按值比较会把它们混为一谈，按身份则不会。
        """
        collected: Dict[int, ToolExecution] = {}
        batches = [
            calls[start:start + self.max_parallel]
            for start in range(0, len(calls), self.max_parallel)
        ]
        for batch in batches:
            threads: List[Tuple[ToolCall, threading.Thread]] = []
            for call in batch:
                def worker(
                    target: ToolCall = call,
                    box: Dict[int, ToolExecution] = collected,
                ) -> None:
                    box[id(target)] = self._execute_one(
                        target, context=context, guard=guard, parallel=True
                    )

                thread = threading.Thread(target=worker, name=f"tool-{call.action}", daemon=True)
                thread.start()
                threads.append((call, thread))

            budget = self._call_wait_budget()
            deadline = time.monotonic() + budget
            for call, thread in threads:
                # 整批**共享**一个等待预算：早完成的线程会把时间让给其他线程。
                # 若每个线程各自 join(budget)，max_parallel=3 时最坏等待会变成 3×budget，
                # 与"这一批工具总共最多等 budget 秒"的设计意图不符。
                remaining = max(0.0, deadline - time.monotonic())
                thread.join(timeout=remaining)
                if thread.is_alive():
                    collected[id(call)] = ToolExecution(
                        call=call,
                        result=ToolResult.failure(
                            call.action,
                            f"并行执行超时（等待 {budget:.1f}s 仍未返回）",
                            content="该工具调用未在预算时间内完成，已跳过。",
                            retryable=True,
                        ),
                        attempts=1,
                        elapsed_ms=budget * 1000,
                        parallel=True,
                        timed_out=True,
                    )
        return [collected[id(call)] for call in calls if id(call) in collected]

    def _execute_one(
        self,
        call: ToolCall,
        *,
        context: Optional[Mapping[str, Any]],
        guard: Optional[RepeatedCallGuard],
        parallel: bool,
    ) -> ToolExecution:
        started = time.perf_counter()
        tool = self.registry.get(call.action)
        if tool is None:
            result = ToolResult.failure(
                call.action,
                f"工具名不存在，可用工具：{self.registry.names()}",
                content="请从可用工具中选择，或直接给出最终答案。",
            )
            if guard is not None:
                guard.observe(call, result.error)
            return ToolExecution(
                call=call, result=result, attempts=1,
                elapsed_ms=(time.perf_counter() - started) * 1000, parallel=parallel,
            )

        arguments = call.arguments()
        for key in getattr(tool, "context_parameters", ()) or ():
            if key not in arguments and context and key in context:
                arguments[key] = context[key]

        attempts = 0
        timed_out = False
        result = ToolResult.failure(call.action, "工具未执行")
        max_attempts = max(1, int(self.config.max_retries) + 1)
        while attempts < max_attempts:
            attempts += 1
            result, timed_out = self._invoke_with_timeout(tool, arguments)
            if result.ok:
                break
            if attempts >= max_attempts or not self._retryable(result, timed_out):
                break
            time.sleep(min(0.2 * attempts, 1.0))       # 轻微退避，避免忙等

        fallback_from = ""
        if not result.ok:
            fallback_name = (self.config.fallback_tools or {}).get(call.action, "")
            if fallback_name and fallback_name != call.action:
                fallback_tool = self.registry.get(fallback_name)
                if fallback_tool is not None and fallback_tool.is_available():
                    fallback_call = ToolCall(
                        action=fallback_name,
                        action_input=self._fallback_arguments(call, fallback_tool),
                        thought=f"{call.action} 失败，改用替代工具 {fallback_name}",
                        index=call.index,
                    )
                    fallback_result, _ = self._invoke_with_timeout(fallback_tool, fallback_call.arguments())
                    if fallback_result.ok:
                        fallback_from = call.action
                        result = fallback_result

        if guard is not None:
            guard.observe(call, result.content or result.error)

        execution = ToolExecution(
            call=call,
            result=result,
            attempts=attempts,
            elapsed_ms=(time.perf_counter() - started) * 1000,
            parallel=parallel,
            timed_out=timed_out,
            fallback_from=fallback_from,
        )
        return execution

    def _invoke_with_timeout(self, tool: Any, arguments: Mapping[str, Any]) -> Tuple[ToolResult, bool]:
        """在独立线程里执行工具并施加超时；超时返回失败结果。"""
        timeout = float(self.config.tool_timeout or 0)
        holder: Dict[str, Any] = {}

        def worker() -> None:
            try:
                holder["result"] = tool.safe_run(dict(arguments))
            except Exception as exc:                 # noqa: BLE001 - 双保险
                holder["result"] = ToolResult.failure(tool.name, f"{type(exc).__name__}: {exc}")

        if timeout <= 0:
            worker()
            return holder.get("result") or ToolResult.failure(tool.name, "工具未返回结果"), False

        thread = threading.Thread(target=worker, name=f"invoke-{tool.name}", daemon=True)
        thread.start()
        thread.join(timeout=timeout)
        if thread.is_alive():
            return (
                ToolResult.failure(
                    tool.name,
                    f"工具执行超时（>{timeout:.0f}s），已放弃等待",
                    content="可以换一种更省时的调用方式，或改用其他工具。",
                    retryable=True,
                ),
                True,
            )
        return holder.get("result") or ToolResult.failure(tool.name, "工具未返回结果"), False

    def _call_wait_budget(self) -> float:
        timeout = float(self.config.tool_timeout or 30)
        return timeout * (max(1, int(self.config.max_retries) + 1)) + 2.0

    @staticmethod
    def _retryable(result: ToolResult, timed_out: bool) -> bool:
        if timed_out:
            return True
        if result.metadata.get("retryable"):
            return True
        lowered = f"{result.error}".lower()
        return any(hint in result.error or hint in lowered for hint in _RETRYABLE_HINTS)

    @staticmethod
    def _fallback_arguments(call: ToolCall, fallback_tool: Any) -> Dict[str, Any]:
        """替代工具的参数尽量复用原调用。

        顺序：① 同名参数直接搬过去；② 用替代工具的**参数别名**映射
        （``query`` → ``question``）；③ 都没有时退到"唯一必填参数 / 主参数"，
        把原调用里的第一个字符串塞进去。这样 "kb_search(query=...)"
        失败后能正确落到 "keyword_extract(question=...)"。
        """
        from src.tools.base import GENERIC_ALIASES

        original = call.arguments()
        properties = fallback_tool.parameters.get("properties") or {}
        tool_aliases = dict(getattr(fallback_tool, "aliases", None) or {})
        aliases = {**GENERIC_ALIASES, **tool_aliases}

        mapped: Dict[str, Any] = {key: value for key, value in original.items() if key in properties}
        for key, value in original.items():
            canonical = aliases.get(key, key)
            if canonical in properties and canonical not in mapped:
                mapped[canonical] = value
        if mapped:
            return mapped

        required = fallback_tool.required_parameters()
        target = getattr(fallback_tool, "primary_parameter", "") or (
            required[0] if len(required) == 1 else ""
        )
        if target and target in properties:
            for value in original.values():
                if isinstance(value, str) and value.strip():
                    return {target: value}
        return {}

    def stats(self) -> Dict[str, Any]:
        return {
            "tools": self.registry.names(),
            "tool_timeout": self.config.tool_timeout,
            "max_retries": self.config.max_retries,
            "parallel_tools": self.config.parallel_tools,
            "max_parallel": self.max_parallel,
            "fallback_tools": dict(self.config.fallback_tools or {}),
        }
