"""模块四 · Agent 推理轨迹树渲染（前端组件）。

把 ``AgentResult.steps``（Thought → Action → Observation）渲染成右侧面板的
Markdown 轨迹树，也提供**实时事件流**的中间态渲染。纯字符串函数，不依赖
Streamlit，因此可被评测脚本复用、可单测。
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, Sequence

# 单条 Observation / 工具结果在轨迹树里的展示上限（太长会淹没决策过程）
_OBS_LIMIT = 300
_THOUGHT_LIMIT = 200


def _truncate(text: str, limit: int) -> str:
    text = (text or "").strip()
    if len(text) <= limit:
        return text
    return text[:limit].rstrip() + f"…（原文 {len(text)} 字符）"


def format_action_input(action_input: Any) -> str:
    """把工具参数渲染成可读字符串（None → 空串，dict/list → JSON）。"""
    if action_input is None:
        return ""
    if isinstance(action_input, str):
        return action_input
    try:
        return json.dumps(action_input, ensure_ascii=False)
    except (TypeError, ValueError):
        return str(action_input)


def build_trace_markdown(
    steps: Sequence[Dict[str, Any]],
    *,
    route: Optional[Dict[str, Any]] = None,
) -> str:
    """把一组 ``AgentStep`` 字典渲染成结构化的 Markdown 轨迹树。

    Args:
        steps: ``AgentStep.to_dict()`` 列表（前端实时累积或来自 ``AgentResult.steps``）。
        route: 路由决策（``AgentResult.route``），有则显示在最上方。
    """
    if not steps and not route:
        return "（暂无推理轨迹 —— 提交问题后，Agent 的思考过程会显示在这里）"

    lines: List[str] = []
    if route:
        qtype = route.get("question_type") or "未知类型"
        tool = route.get("tool") or "直接回答"
        confidence = route.get("confidence")
        conf = f"（置信度 {confidence:.2f}）" if isinstance(confidence, (int, float)) else ""
        lines.append(f"**路由**：{qtype} → `{tool}`{conf}")

    for step in steps:
        lines.append("")
        index = step.get("index", 0)
        parallel = step.get("parallel_group", 0)
        header = f"**第 {index} 步**"
        if parallel:
            header += f"（并行组 {parallel}）"
        lines.append(header)

        thought = _truncate(step.get("thought", ""), _THOUGHT_LIMIT)
        if thought:
            lines.append(f"> 💭 **Thought**：{thought}")

        action = step.get("action", "")
        if action:
            action_input = format_action_input(step.get("action_input"))
            args = f" `{action_input}`" if action_input else ""
            fallback = step.get("fallback_from", "")
            if fallback:
                lines.append(f"> 🔧 **Action**：`{action}`{args}（替代 {fallback}）")
            else:
                lines.append(f"> 🔧 **Action**：`{action}`{args}")

        observation = _truncate(step.get("observation", ""), _OBS_LIMIT)
        if observation:
            lines.append(f"> 👁 **Observation**：{observation}")

        error = step.get("error", "")
        if error:
            lines.append(f"> ⚠️ **Error**：{_truncate(error, _OBS_LIMIT)}")

        elapsed = step.get("elapsed_ms")
        attempts = step.get("attempts", 1)
        if elapsed:
            attempt_note = f"，{attempts} 次尝试" if attempts and attempts > 1 else ""
            lines.append(f"> ⏱ 耗时 {elapsed:.0f} ms{attempt_note}")

    return "\n".join(lines)


def build_result_summary(result: Dict[str, Any]) -> str:
    """从 ``AgentResult.to_dict()`` 渲染一段结果摘要（Token / 迭代 / 停止原因）。"""
    tokens = result.get("total_tokens", 0)
    iterations = result.get("iterations", 0)
    stopped = result.get("stopped_reason", "done")
    elapsed = result.get("elapsed_ms", 0.0)
    tool_calls = result.get("tool_calls", 0)
    tool_failures = result.get("tool_failures", 0)
    llm = result.get("llm", "")

    lines = [
        f"**Token**：{tokens}（Prompt + Completion）",
        f"**迭代**：{iterations} 轮 ｜ **停止原因**：`{stopped}`",
        f"**工具调用**：{tool_calls} 次 ｜ 失败 {tool_failures} 次",
        f"**耗时**：{elapsed:.0f} ms",
    ]
    if llm:
        lines.append(f"**模型**：{llm}")
    return "\n".join(lines)


def build_citations_markdown(citations: Sequence[Dict[str, Any]]) -> str:
    """把引用列表渲染成可点击的 Markdown（前端在答案下方展示）。"""
    if not citations:
        return ""
    lines = ["**参考文献**："]
    for citation in citations:
        index = citation.get("index")
        label = citation.get("label") or citation.get("source", "")
        snippet = _truncate(citation.get("snippet", ""), 80)
        lines.append(f"- [{index}] {label}" + (f"：{snippet}" if snippet else ""))
    return "\n".join(lines)
