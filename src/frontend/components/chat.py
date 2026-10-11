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
_ANIMATE_CHARS = 160
# 每字间隔（秒），过小则无动画感，过大则拖慢
_ANIMATE_DELAY = 0.004
# 每多少字刷新一次：逐字调用 st.markdown 会产生几百次元件更新，长答案时明显拖慢
_ANIMATE_STEP = 4


def citation_dicts(citations: Any) -> list:
    """把引用统一成 dict。

    ``AgentResult.citations`` 声明为 ``List[Citation]``，但缓存命中、评测回传等
    路径上可能是 dict；直接 ``c.to_dict()`` 会在这种输入上抛 ``AttributeError``，
    导致整个答案连同引用一起渲染失败。
    """
    result = []
    for citation in citations or []:
        if isinstance(citation, dict):
            result.append(dict(citation))
            continue
        to_dict = getattr(citation, "to_dict", None)
        result.append(dict(to_dict()) if callable(to_dict) else {"label": str(citation)})
    return result


def render_history(agent: Optional[ReActAgent], session_id: str) -> None:
    """渲染指定会话的历史消息（从 Agent 记忆读取，保证与上下文一致）。"""
    if agent is None or agent.memory is None:
        return
    turns = agent.memory.history(session_id)
    for turn in turns:
        role = "user" if turn.role == "user" else "assistant"
        with st.chat_message(role):
            st.markdown(turn.content or "（空消息）")


def render_last_turn() -> None:
    """渲染最近一轮问答（用户消息 + 答案 + 引用）。

    为什么需要单独记一份：流式结束后会 rerun 一次（好让右栏轨迹面板读到刚写入的
    ``last_trace``、把"暂无推理轨迹"的占位提示替换掉），而 rerun 时 ``st.chat_input``
    的值已被消费，脚本不会再走"提交"分支 —— 没有这里的恢复，整轮内容会消失，
    中栏只剩标题与下拉框（实测踩过：加了 rerun 之后既有测试立刻变红）。
    """
    turns = st.session_state.get("turns") or []
    if not turns:
        return
    turn = turns[-1]
    with st.chat_message("user"):
        st.markdown(turn.get("question", ""))
    with st.chat_message("assistant"):
        answer = turn.get("answer") or ""
        st.markdown(answer if answer.strip() else "_（本轮没有返回答案，详见右栏轨迹）_")
        if turn.get("citations"):
            st.markdown(build_citations_markdown(turn["citations"]))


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
    saw_done = False

    if trace_slot is not None:
        trace_slot.info("🔄 Agent 推理中…")

    def _show_progress() -> None:
        """轨迹树就绪后在**中栏**提示"模型正在写答案"。

        为什么需要：探索阶段（Thought/Action/Observation）完成后，模型还要花
        几十秒输出最终答案，而 ``done`` 事件到达前中栏是**完全空白**的 ——
        用户看到的就是「右侧有思考、中间没回答」，会以为系统卡死。
        """
        if answer_slot is None or not steps_by_index:
            return
        answer_slot.markdown("_⏳ 已收集到资料，模型正在生成最终答案…_")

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
                saw_done = True
                break

            # 实时刷新轨迹树（按 index 排序，保证顺序稳定）+ 中栏"生成中"提示
            if trace_slot is not None:
                steps = sorted(steps_by_index.values(), key=lambda s: int(s.get("index", 0)))
                trace_slot.markdown(build_trace_markdown(steps, route=route))
            _show_progress()
    except Exception as exc:                      # noqa: BLE001 —— 流式异常不能让页面崩
        if answer_slot is not None:
            answer_slot.error(f"Agent 推理异常：{exc}")
        return None

    if final_result is None:
        # 事件流结束了却没给最终结果：必须在界面上说清楚，否则就是"中间永远空白"
        if answer_slot is not None:
            detail = "已收到推理轨迹，但未收到最终答案事件" if saw_done or steps_by_index \
                else "Agent 没有返回任何内容"
            answer_slot.warning(
                f"⚠️ {detail}（会话 {session_id}）。请重试；若反复出现，"
                "请查看右栏轨迹树中的 Error 步骤，或运行 `python scripts/verify_agent.py` 自检。"
            )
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
        if not answer.strip():
            # 空答案绝不能"什么都不画"：中栏会永久空白，用户只能看到右栏的思考轨迹
            reason = final_result.stopped_reason or "未知"
            notice = "；".join(final_result.notices[-2:]) if final_result.notices else ""
            answer_slot.warning(
                f"⚠️ 本次没有得到答案（停止原因：`{reason}`，迭代 {final_result.iterations} 轮"
                f"{('，' + notice) if notice else ''}）。"
                "可换个更具体的问法重试，或查看右栏轨迹树定位是哪一步出的问题。"
            )
            return final_result

        animated = answer[:_ANIMATE_CHARS]
        rest = answer[_ANIMATE_CHARS:]
        rendered = ""
        for position in range(0, len(animated), _ANIMATE_STEP):
            rendered = animated[: position + _ANIMATE_STEP]
            answer_slot.markdown(rendered + "▌")
            time.sleep(_ANIMATE_DELAY * _ANIMATE_STEP)
        rendered += rest
        answer_slot.markdown(rendered)

        if final_result.citations:
            footnote = build_citations_markdown(
                citation_dicts(final_result.citations)
            )
            answer_slot.markdown(rendered + "\n\n---\n\n" + footnote)

    return final_result
