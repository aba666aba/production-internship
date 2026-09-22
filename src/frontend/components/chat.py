"""模块四 · 对话窗口组件（前端）。

职责：

- :func:`render_history` —— 把某会话的历史消息渲染成聊天气泡；
- :func:`stream_agent`  —— 消费 ``ReActAgent.stream()`` 事件流，实时刷新
  右侧轨迹树，并在 ``done`` 后以打字机效果渲染答案与引用。

打字机效果：Agent 的最终答案是完整字符串（非逐 Token），这里对前若干字符
做逐字动画、其余一次性补齐，兼顾「演示观感」与「长答案不拖时间」。
"""

from __future__ import annotations

import time
from typing import Any, Optional

import streamlit as st

from src.agent import AgentResult, ReActAgent
from src.frontend.components.trace import (
    build_citations_markdown,
    build_trace_markdown,
)
from src.observability import MetricsCollector, TraceRecorder

# 打字机动画的最大字符数（超过则剩余部分直接补齐）
_ANIMATE_CHARS = 400
# 每字间隔（秒），过小则无动画感，过大则拖慢
_ANIMATE_DELAY = 0.004


def render_history(agent: Optional[ReActAgent], session_id: str) -> None:
    """渲染指定会话的历史消息（从 Agent 记忆读取，保证与上下文一致）。"""
    if agent is None or agent.memory is None:
        return
    turns = agent.memory.history(session_id)
    for turn in turns:
        role = "user" if turn.role == "user" else "assistant"
        with st.chat_message(role):
            st.markdown(turn.content or "（空消息）")


def stream_agent(
    agent: ReActAgent,
    prompt: str,
    session_id: str,
    *,
    recorder: Optional[TraceRecorder] = None,
    metrics: Optional[MetricsCollector] = None,
    trace_slot: Any = None,
    answer_slot: Any = None,
) -> Optional[AgentResult]:
    """流式执行一次 Agent 问答，实时渲染轨迹树 + 打字机答案。

    Args:
        agent: 已装配的 ReActAgent。
        prompt: 用户问题。
        session_id: 会话 ID（记忆隔离依据）。
        recorder: 轨迹记录器（可选，done 时写入）。
        metrics: 指标收集器（可选，done 时累积）。
        trace_slot: 右侧轨迹树的占位容器（``st.empty()``）。
        answer_slot: 助手气泡内的答案占位容器。

    Returns:
        最终的 ``AgentResult``；异常时为 None。
    """
    route: Optional[dict] = None
    steps_by_index: dict[int, dict] = {}
    pending_thought = ""
    final_result: Optional[AgentResult] = None

    if trace_slot is not None:
        trace_slot.info("🔄 Agent 推理中…")

    try:
        for event in agent.stream(prompt, session_id):
            if event.kind == "route":
                route = event.data
            elif event.kind == "thought":
                pending_thought = event.text
                if event.step is not None:
                    steps_by_index[event.step.index] = event.step.to_dict()
            elif event.kind == "action":
                if event.data:
                    index = len(steps_by_index) + 1
                    steps_by_index[index] = {
                        "index": index,
                        "thought": pending_thought,
                        "action": event.data.get("action", ""),
                        "action_input": event.data.get("action_input"),
                        "observation": "",
                        "error": "",
                        "ok": True,
                        "elapsed_ms": 0.0,
                    }
            elif event.kind in ("observation", "error"):
                if event.step is not None:
                    steps_by_index[event.step.index] = event.step.to_dict()
                    pending_thought = ""
            elif event.kind == "done":
                final_result = event.result
                break

            # 实时刷新轨迹树（按 index 排序，保证顺序稳定）
            if trace_slot is not None:
                steps = sorted(steps_by_index.values(), key=lambda s: int(s.get("index", 0)))
                trace_slot.markdown(build_trace_markdown(steps, route=route))
    except Exception as exc:                      # noqa: BLE001 —— 流式异常不能让页面崩
        if answer_slot is not None:
            answer_slot.error(f"Agent 推理异常：{exc}")
        return None

    if final_result is None:
        return None

    if recorder is not None:
        recorder.record(final_result)
    if metrics is not None:
        metrics.collect(final_result)

    # 用完整、权威的 result.steps 渲染最终轨迹树（覆盖实时中间态）
    if trace_slot is not None:
        final_steps = [step.to_dict() for step in final_result.steps]
        trace_slot.markdown(build_trace_markdown(final_steps, route=final_result.route))

    # 打字机渲染答案 + 引用
    answer = final_result.answer or ""
    if answer_slot is not None:
        animated = answer[:_ANIMATE_CHARS]
        rest = answer[_ANIMATE_CHARS:]
        rendered = ""
        for char in animated:
            rendered += char
            answer_slot.markdown(rendered + "▌")
            time.sleep(_ANIMATE_DELAY)
        rendered += rest
        answer_slot.markdown(rendered)

        if final_result.citations:
            footnote = build_citations_markdown(
                [c.to_dict() for c in final_result.citations]
            )
            answer_slot.markdown(rendered + "\n\n---\n\n" + footnote)

    return final_result
