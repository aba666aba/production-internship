"""模块三 · 手写 ReAct 核心循环（方案 5.3.1）。

设计目标（对应方案 5.3.1 的三个要求）
------------------------------------
1. **手写 Thought → Action → Observation 循环**，不使用 LangChain 的高层封装
   （``AgentExecutor`` 之类），目的是把决策过程完全掌握在自己手里：
   Prompt 结构、解析容错、终止条件、Token 统计都要能改、能测、能解释。
2. **循环终止条件**：模型给出 ``final_answer`` / 达到最大迭代次数 /
   检测到重复调用（死循环）/ 模型调用异常 —— 四种都会写进
   :attr:`AgentResult.stopped_reason`，前端与评测脚本据此统计。
3. **System Prompt 结构**：角色定义 + 可用工具描述 + 输出格式约束 + 行为规则，
   见 :func:`build_system_prompt`。

为什么让模型输出 JSON 而不是纯文本 "Action: xxx"
------------------------------------------------
纯文本 ReAct 格式（``Action: kb_search`` + ``Action Input: {...}``）解析歧义多：
模型会在参数里换行、加解释、忘记闭合引号。本实现**以 JSON 为主协议**，
同时保留对经典文本格式的容错解析（:func:`parse_model_output`），
因为 1.5B 这类小模型偶尔会退化成文本格式 —— 容错比严格要求更实用。

Token 统计口径
--------------
``AgentResult.prompt_tokens/completion_tokens`` 累计**每一次** LLM 调用的用量
（含最后的收尾调用），因此可以直接用于方案 RQ2 的实验：
"固定走 RAG" vs "Agent 自主路由" 的 Token 对比。路由短路时该值为 0。
"""

from __future__ import annotations

import json
import re
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

from src.agent.executor import (
    RepeatedCallGuard,
    ToolCall,
    ToolExecution,
    ToolExecutor,
)
from src.agent.memory import ConversationMemory
from src.agent.router import RoutingDecision, ToolRouter
from src.config import AgentConfig, MemoryConfig
from src.models import Citation
from src.text_utils import estimate_tokens
from src.tools.base import ToolRegistry, ToolResult

# --------------------------------------------------------------------------- #
# 数据模型
# --------------------------------------------------------------------------- #
STOP_REASONS = ("done", "max_iterations", "loop_detected", "error", "routed", "empty_question")


@dataclass
class AgentStep:
    """一步 ReAct 轨迹（供前端轨迹树与可观测层消费）。"""

    index: int = 0
    thought: str = ""
    action: str = ""
    action_input: Any = None
    observation: str = ""
    error: str = ""
    ok: bool = True
    elapsed_ms: float = 0.0
    attempts: int = 1
    parallel_group: int = 0
    fallback_from: str = ""
    source: str = "llm"          # llm | router | finalize
    completion_tokens: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)   # 工具返回的结构化信息（引用等）

    @property
    def is_tool_call(self) -> bool:
        return bool(self.action)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "index": self.index,
            "thought": self.thought,
            "action": self.action,
            "action_input": self.action_input,
            "observation": self.observation,
            "error": self.error,
            "ok": self.ok,
            "elapsed_ms": round(self.elapsed_ms, 1),
            "attempts": self.attempts,
            "parallel_group": self.parallel_group,
            "fallback_from": self.fallback_from,
            "source": self.source,
            "completion_tokens": self.completion_tokens,
            "metadata": self.metadata,
        }


@dataclass
class AgentResult:
    """一次 Agent 问答的完整结果。"""

    question: str = ""
    answer: str = ""
    steps: List[AgentStep] = field(default_factory=list)
    iterations: int = 0
    stopped_reason: str = "done"
    session_id: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    elapsed_ms: float = 0.0
    route: Optional[Dict[str, Any]] = None
    citations: List[Citation] = field(default_factory=list)
    degraded: bool = False
    notices: List[str] = field(default_factory=list)
    tool_calls: int = 0
    tool_failures: int = 0
    trace_id: str = ""
    llm: str = ""

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    @property
    def used_tools(self) -> List[str]:
        seen: List[str] = []
        for step in self.steps:
            if step.action and step.action not in seen:
                seen.append(step.action)
        return seen

    def to_dict(self) -> Dict[str, Any]:
        return {
            "trace_id": self.trace_id,
            "question": self.question,
            "answer": self.answer,
            "steps": [step.to_dict() for step in self.steps],
            "iterations": self.iterations,
            "stopped_reason": self.stopped_reason,
            "session_id": self.session_id,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "elapsed_ms": round(self.elapsed_ms, 1),
            "route": self.route,
            "citations": [c.to_dict() for c in self.citations],
            "degraded": self.degraded,
            "notices": list(self.notices),
            "tool_calls": self.tool_calls,
            "tool_failures": self.tool_failures,
            "used_tools": self.used_tools,
            "llm": self.llm,
        }

    def to_json(self, **kwargs: Any) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, **kwargs)

    def trace_text(self) -> str:
        """人类可读的推理轨迹（打印/日志/PPT 里贴图用）。"""
        lines = [f"问题：{self.question}"]
        if self.route:
            lines.append(f"路由：{self.route.get('question_type')} → {self.route.get('tool') or '直接回答'}"
                         f"（{self.route.get('confidence')}）")
        for step in self.steps:
            lines.append(f"\n[第 {step.index} 步]{'（并行组 ' + str(step.parallel_group) + '）' if step.parallel_group else ''}")
            if step.thought:
                lines.append(f"  Thought     : {step.thought}")
            if step.action:
                lines.append(f"  Action      : {step.action} {json.dumps(step.action_input, ensure_ascii=False)}")
            if step.observation:
                lines.append(f"  Observation : {step.observation}")
            if step.error:
                lines.append(f"  Error       : {step.error}")
        lines.append(f"\n最终答案：{self.answer}")
        lines.append(
            f"（停止原因={self.stopped_reason}，迭代={self.iterations}，"
            f"Token={self.total_tokens}，工具调用={self.tool_calls}，失败={self.tool_failures}，"
            f"耗时={self.elapsed_ms:.0f}ms）"
        )
        return "\n".join(lines)


@dataclass
class AgentEvent:
    """流式事件（前端打字机效果与轨迹树逐步渲染用）。"""

    kind: str                        # route | thought | action | observation | notice | error | done
    text: str = ""
    data: Optional[Dict[str, Any]] = None
    step: Optional[AgentStep] = None
    result: Optional[AgentResult] = None

    def to_dict(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = {"kind": self.kind, "text": self.text}
        if self.data is not None:
            payload["data"] = self.data
        if self.step is not None:
            payload["step"] = self.step.to_dict()
        if self.result is not None:
            payload["result"] = self.result.to_dict()
        return payload


# --------------------------------------------------------------------------- #
# 输出解析（JSON 为主，经典 ReAct 文本格式为兜底）
# --------------------------------------------------------------------------- #
@dataclass
class ParsedOutput:
    """模型一次输出的解析结果。"""

    kind: str = "invalid"            # action | final | invalid
    thought: str = ""
    calls: List[ToolCall] = field(default_factory=list)
    final_answer: str = ""
    raw: str = ""
    error: str = ""
    format: str = ""                 # json | text | raw

    @property
    def first_action(self) -> str:
        return self.calls[0].action if self.calls else ""


_FENCE_RE = re.compile(r"```(?:json|JSON)?\s*(.*?)```", re.DOTALL)
_THOUGHT_RE = re.compile(r"(?:Thought|思考|推理)\s*[:：]\s*(.+?)(?=\n\s*(?:Action|行动|Action\s*Input|行动输入|Final\s*Answer|最终答案)\s*[:：]|\Z)", re.DOTALL | re.IGNORECASE)
_ACTION_RE = re.compile(r"(?:Action|行动|工具)\s*[:：]\s*([A-Za-z_][A-Za-z0-9_]*)", re.IGNORECASE)
_ACTION_INPUT_RE = re.compile(r"(?:Action\s*Input|行动输入|参数|输入)\s*[:：]\s*(.+?)(?=\n\s*(?:Thought|思考|Action|行动|Observation|观察|Final\s*Answer|最终答案)\s*[:：]|\Z)", re.DOTALL | re.IGNORECASE)
_FINAL_RE = re.compile(r"(?:Final\s*Answer|最终答案|答案)\s*[:：]\s*(.+)", re.DOTALL | re.IGNORECASE)

_FINAL_KEYS = ("final_answer", "final", "answer", "最终答案")
_THOUGHT_KEYS = ("thought", "reasoning", "思考", "推理", "think")
_INPUT_KEYS = ("action_input", "arguments", "args", "input", "parameters", "参数")
_ACTION_KEYS = ("action", "tool", "tool_name", "行动", "工具")
# 看起来是 JSON / 协议片段的文本，不能当作"模型直接给出的答案"
_JSON_LIKE_RE = re.compile(r"^\s*[\[{]")


def _clean_final_answer(text: str) -> str:
    """清理最终答案：若模型把答案又包了一层 JSON，就把里面的字段取出来。

    小模型（1.5B 这类）经常在结束轮仍输出 ``{"final_answer": "..."}``，
    甚至带上 ``"thought"``，直接把整段 JSON 展示给用户是不可接受的。
    """
    candidate = (text or "").strip()
    if not candidate.startswith("{"):
        return candidate
    for chunk in _iter_json_objects(candidate):
        try:
            payload = json.loads(chunk)
        except ValueError:
            continue
        if not isinstance(payload, Mapping):
            continue
        inner = _first_value(payload, _FINAL_KEYS)
        if isinstance(inner, str) and inner.strip():
            return inner.strip()
    return candidate


def _strip_fences(text: str) -> str:
    match = _FENCE_RE.search(text)
    if match and match.group(1).strip():
        return match.group(1).strip()
    return text


def _iter_json_objects(text: str) -> Iterator[str]:
    """扫描文本里所有"括号配平"的 JSON 对象候选（忽略字符串内的括号）。"""
    depth = 0
    start = -1
    in_string = False
    escaped = False
    for index, char in enumerate(text):
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "{":
            if depth == 0:
                start = index
            depth += 1
        elif char == "}":
            if depth > 0:
                depth -= 1
                if depth == 0 and start >= 0:
                    yield text[start:index + 1]
                    start = -1


def _first_value(payload: Mapping[str, Any], keys: Sequence[str]) -> Any:
    for key in keys:
        if key in payload and payload[key] not in (None, ""):
            return payload[key]
    # 容错：忽略大小写
    lowered = {str(k).lower(): v for k, v in payload.items()}
    for key in keys:
        value = lowered.get(key.lower())
        if value not in (None, ""):
            return value
    return None


def _calls_from_payload(payload: Mapping[str, Any], thought: str) -> List[ToolCall]:
    """从 JSON 里解析出一到多个工具调用（支持 actions 数组的并行调用）。"""
    calls: List[ToolCall] = []

    parallel = _first_value(payload, ("actions", "tool_calls", "calls"))
    if isinstance(parallel, Sequence) and not isinstance(parallel, (str, bytes)):
        for index, item in enumerate(parallel):
            if isinstance(item, Mapping):
                name = _first_value(item, _ACTION_KEYS) or ""
                raw_input = _first_value(item, _INPUT_KEYS)
                if name:
                    calls.append(
                        ToolCall(
                            action=str(name).strip(),
                            action_input=raw_input,
                            thought=thought,
                            index=index,
                        )
                    )
        if calls:
            return calls

    name = _first_value(payload, _ACTION_KEYS)
    if isinstance(name, str) and name.strip():
        calls.append(
            ToolCall(
                action=name.strip(),
                action_input=_first_value(payload, _INPUT_KEYS),
                thought=thought,
                index=0,
            )
        )
    return calls


def parse_model_output(text: str) -> ParsedOutput:
    """把模型输出解析成"下一步动作"或"最终答案"。

    解析顺序：

    1. 去掉 Markdown 代码围栏，扫描所有括号配平的 JSON 对象，逐个 ``json.loads``；
    2. JSON 里若含 ``final_answer`` → 判定结束；含 ``action``/``actions`` → 判定工具调用；
    3. 退回经典 ReAct 文本格式（``Thought: / Action: / Action Input:``）——
       放在第 4 步之前，因为文本格式里常内嵌参数对象 ``{"query": …}``；
    4. 有合法 JSON 但既无动作也无答案（如小模型只输出 ``{"thought": …}``）→ 判为 invalid，
       把错误反馈回去让它补齐，**绝不把这段 JSON 当成答案展示给用户**；
    5. 没有动作语法且不像协议片段 → 视为模型直接给出了答案（小模型常见）；
    6. 否则判为 invalid，并给出可反馈给模型的错误说明。
    """
    raw = text or ""
    if not raw.strip():
        return ParsedOutput(kind="invalid", raw=raw, error="模型返回了空内容")

    candidate_text = _strip_fences(raw)

    saw_json = False
    for chunk in _iter_json_objects(candidate_text):
        try:
            payload = json.loads(chunk)
        except ValueError:
            continue
        if not isinstance(payload, Mapping):
            continue
        saw_json = True

        thought = str(_first_value(payload, _THOUGHT_KEYS) or "").strip()
        final = _first_value(payload, _FINAL_KEYS)
        calls = _calls_from_payload(payload, thought)

        if final and not calls:
            return ParsedOutput(
                kind="final",
                thought=thought,
                final_answer=_clean_final_answer(str(final)),
                raw=raw,
                format="json",
            )
        if calls:
            return ParsedOutput(kind="action", thought=thought, calls=calls, raw=raw, format="json")

    # ---- 经典文本格式兜底（放在"缺字段 JSON"判断之前：文本格式里常内嵌
    #      {"query": ...} 这种参数对象，先按文本格式解析才不会被误判）----
    answer_match = _FINAL_RE.search(candidate_text)
    action_match = _ACTION_RE.search(candidate_text)
    if answer_match and not action_match:
        thought_match = _THOUGHT_RE.search(candidate_text)
        return ParsedOutput(
            kind="final",
            thought=thought_match.group(1).strip() if thought_match else "",
            final_answer=_clean_final_answer(answer_match.group(1).strip()),
            raw=raw,
            format="text",
        )
    if action_match:
        thought_match = _THOUGHT_RE.search(candidate_text)
        input_match = _ACTION_INPUT_RE.search(candidate_text)
        action_input: Any = None
        if input_match:
            payload_text = input_match.group(1).strip()
            try:
                action_input = json.loads(payload_text)
            except ValueError:
                action_input = {"query": payload_text.strip("` \n")}
        return ParsedOutput(
            kind="action",
            thought=thought_match.group(1).strip() if thought_match else "",
            calls=[ToolCall(action=action_match.group(1).strip(), action_input=action_input)],
            raw=raw,
            format="text",
        )

    if saw_json:
        # 是合法 JSON，但没有 action / final_answer（常见于小模型"只写了思考"）。
        # 必须放在文本格式判断之后，且不能退化成"把 JSON 当答案"。
        return ParsedOutput(
            kind="invalid",
            raw=raw,
            error=(
                "输出是合法 JSON，但既没有 action 也没有 final_answer。"
                '若还需要工具请输出 {"thought": "...", "action": "工具名", "action_input": {...}}；'
                '若已能回答请输出 {"thought": "...", "final_answer": "..."}。'
            ),
        )

    # ---- 没有任何动作语法：当作模型直接作答（只提示一次，不反复重试）----
    if _JSON_LIKE_RE.match(candidate_text) or '"thought"' in candidate_text:
        # 看起来仍是 JSON/协议片段，不能当成答案展示给用户
        return ParsedOutput(
            kind="invalid",
            raw=raw,
            error=(
                "输出像是 JSON/推理片段，但没有可用的 action 或 final_answer。"
                "请只输出一个 JSON 对象：调用工具用 action，结束用 final_answer。"
            ),
        )
    if not re.search(r"(action|行动|工具调用)", candidate_text, re.IGNORECASE):
        return ParsedOutput(
            kind="final",
            final_answer=_clean_final_answer(candidate_text.strip()),
            raw=raw,
            format="raw",
        )

    return ParsedOutput(
        kind="invalid",
        raw=raw,
        error=(
            "输出既不是合法 JSON 动作，也无法解析出 Action/Final Answer。"
            '请严格输出 {"thought": "...", "action": "工具名", "action_input": {...}} '
            '或 {"thought": "...", "final_answer": "..."}'
        ),
    )


# --------------------------------------------------------------------------- #
# Prompt 构造（方案 5.3.1 的"System Prompt 结构设计"）
# --------------------------------------------------------------------------- #
def build_system_prompt(
    tools_block: str,
    *,
    config: Optional[AgentConfig] = None,
    extra_rules: str = "",
) -> str:
    """构造 ReAct 的 System Prompt：角色 + 工具 + 输出格式 + 行为规则。"""
    cfg = config or AgentConfig()
    rules = [
        "1. 每次只输出一个 JSON 对象，不要输出 JSON 以外的任何文字、不要用 Markdown 代码块包裹。",
        "2. 需要外部信息（论文内容、元信息、计算、时间）时必须调用工具，禁止凭记忆编造。",
        "3. 涉及论文内容的问题优先用 kb_search；引用回答中的 [n] 标记要原样保留。",
        "4. 如果一个问题需要多份互不依赖的资料，用 actions 数组一次性并行请求。",
        "5. 工具返回失败时，先看错误原因改正参数；同一调用不要重复两次以上。",
        f"6. 最多推理 {cfg.max_iterations} 轮；信息足够时必须尽早给出 final_answer。",
        "7. final_answer 要直接回答用户问题，并说明所依据的资料（含文档名/页码）。",
    ]
    if extra_rules:
        rules.append(extra_rules)
    return (
        "你是「智能科研助理」的决策中枢（ReAct Agent），负责通过工具调用回答用户的科研问题。\n\n"
        "## 一、你的角色\n"
        "你面对的是一个本地论文知识库。你不知道库里的内容，必须靠工具获取事实；\n"
        "你的价值在于：选择合适的工具、把多步结果综合成有依据的答案。\n\n"
        "## 二、可用工具\n"
        f"{tools_block}\n\n"
        "## 三、输出格式（严格遵守）\n"
        "调用工具：\n"
        '{"thought": "推理过程", "action": "工具名", "action_input": {"参数名": "参数值"}}\n'
        "并行调用多个工具：\n"
        '{"thought": "推理过程", "actions": [{"action": "工具名A", "action_input": {...}}, '
        '{"action": "工具名B", "action_input": {...}}]}\n'
        "结束并回答：\n"
        '{"thought": "推理过程", "final_answer": "给用户的最终答案"}\n\n'
        "## 四、行为规则\n"
        + "\n".join(rules)
    )


def render_scratchpad(steps: Sequence[AgentStep], *, max_chars: int = 6000) -> str:
    """把历史步骤渲染成 Prompt 里的"已有推理记录"（从尾部保留，避免挤掉当前问题）。"""
    if not steps:
        return "（暂无，这是第一步）"
    blocks: List[str] = []
    for step in steps:
        lines = [f"--- 第 {step.index} 步 ---"]
        if step.thought:
            lines.append(f"Thought: {step.thought}")
        if step.action:
            lines.append(f"Action: {step.action}")
            lines.append(f"Action Input: {json.dumps(step.action_input, ensure_ascii=False)}")
        if step.error:
            lines.append(f"Observation(失败): {step.error}")
        elif step.observation:
            lines.append(f"Observation: {step.observation}")
        blocks.append("\n".join(lines))

    text = "\n".join(blocks)
    if max_chars and len(text) > max_chars:
        text = "（较早的步骤已省略）\n" + text[-max_chars:]
    return text


def render_memory_context(context: Sequence[Mapping[str, str]]) -> str:
    """把记忆上下文渲染成 Prompt 段落。"""
    if not context:
        return "（无历史对话）"
    lines: List[str] = []
    for message in context:
        role = message.get("role", "user")
        content = (message.get("content") or "").strip()
        if not content:
            continue
        label = {"user": "用户", "assistant": "助手", "system": "摘要", "tool": "工具"}.get(role, role)
        lines.append(f"{label}：{content}")
    return "\n".join(lines) if lines else "（无历史对话）"


# --------------------------------------------------------------------------- #
# ReAct Agent
# --------------------------------------------------------------------------- #
class ReActAgent:
    """手写 ReAct 循环 + 路由 + 执行器 + 记忆的组装体。

    用法::

        from src.agent import ReActAgent, build_agent

        agent = build_agent()                       # 自动装配工具/模型/记忆
        result = agent.run("ViT 用了多大的 patch？", session_id="u1")
        print(result.answer)
        print(result.trace_text())                  # 完整 Thought→Action→Observation
    """

    def __init__(
        self,
        llm: Optional[Any] = None,
        tools: Optional[ToolRegistry] = None,
        config: Optional[AgentConfig] = None,
        *,
        router: Optional[ToolRouter] = None,
        memory: Optional[ConversationMemory] = None,
        executor: Optional[ToolExecutor] = None,
        system_prompt: Optional[str] = None,
    ) -> None:
        self.config = config or AgentConfig()
        self.llm = llm if llm is not None else self._default_llm()
        self.tools = tools if tools is not None else ToolRegistry.default()
        self.router = router if router is not None else (
            ToolRouter(self.tools,
                       enable_shortcut=True,
                       shortcut_confidence=self.config.routing_shortcut_confidence)
            if self.config.enable_routing else None
        )
        self.memory = memory
        self.executor = executor or ToolExecutor(self.tools, config=self.config)
        self._system_prompt = system_prompt

    # ------------------------------------------------------------------ #
    @staticmethod
    def _default_llm() -> Any:
        from src.generation import build_llm_client

        return build_llm_client()

    @property
    def system_prompt(self) -> str:
        return self._system_prompt or build_system_prompt(self.tools.prompt_block(), config=self.config)

    def describe(self) -> Dict[str, Any]:
        """自检信息（供前端"系统状态"面板与脚本验证）。"""
        return {
            "llm": getattr(self.llm, "name", type(self.llm).__name__),
            "llm_available": bool(getattr(self.llm, "is_available", lambda: True)()),
            "tools": self.tools.names(),
            "tools_available": self.tools.available_names(),
            "config": {
                "max_iterations": self.config.max_iterations,
                "tool_timeout": self.config.tool_timeout,
                "max_retries": self.config.max_retries,
                "parallel_tools": self.config.parallel_tools,
                "enable_routing": self.config.enable_routing,
            },
            "router": bool(self.router),
            "memory": bool(self.memory),
        }

    # ------------------------------------------------------------------ #
    # 对外入口
    # ------------------------------------------------------------------ #
    def run(
        self,
        question: str,
        session_id: str = "",
        *,
        on_event: Optional[Callable[[AgentEvent], None]] = None,
    ) -> AgentResult:
        """同步执行一次完整的 Agent 问答。"""
        result: Optional[AgentResult] = None
        for event in self.iter_run(question, session_id):
            if on_event is not None:
                on_event(event)
            if event.kind == "done":
                result = event.result
        if result is None:                            # pragma: no cover - 兜底
            result = AgentResult(question=question, answer="（Agent 未产生结果）",
                                 stopped_reason="error", degraded=True)
        return result

    def stream(self, question: str, session_id: str = "") -> Iterator[AgentEvent]:
        """流式执行（前端可据此逐步渲染轨迹树与打字机效果）。"""
        return self.iter_run(question, session_id)

    # ------------------------------------------------------------------ #
    def iter_run(self, question: str, session_id: str = "") -> Iterator[AgentEvent]:
        started = time.perf_counter()
        question = (question or "").strip()
        trace_id = uuid.uuid4().hex[:12]
        steps: List[AgentStep] = []
        notices: List[str] = []
        prompt_tokens = 0
        completion_tokens = 0
        iterations = 0
        degraded = False
        answer = ""
        stopped = "done"
        route_payload: Optional[Dict[str, Any]] = None
        guard = RepeatedCallGuard(self.config.max_repeat_calls)
        loop_warned = False
        llm_name = getattr(self.llm, "name", type(self.llm).__name__)

        # ---- 0. 空问题 ----
        if not question:
            result = AgentResult(
                question="", answer="请输入你的问题。", stopped_reason="empty_question",
                session_id=session_id, trace_id=trace_id, llm=llm_name,
                elapsed_ms=(time.perf_counter() - started) * 1000,
            )
            yield AgentEvent(kind="done", text=result.answer, result=result)
            return

        # ---- 1. 记忆：取出该会话上下文（会话隔离 + 滑动窗口）----
        memory_context: List[Dict[str, str]] = []
        if self.memory is not None:
            memory_context = self.memory.get_context(session_id)
            self.memory.add_question(session_id, question, trace_id=trace_id)

        # ---- 2. 路由（零 Token）----
        decision: Optional[RoutingDecision] = None
        if self.router is not None:
            decision = self.router.route(question)
            route_payload = decision.to_dict()
            yield AgentEvent(
                kind="route",
                text=self.router.prompt_hint(decision),
                data=route_payload,
            )

        context = {"session_id": session_id, "question": question, "trace_id": trace_id}

        # ---- 3. 路由短路：置信度足够高时跳过 LLM 推理（省 Token 的关键）----
        if decision is not None and self.router is not None and self.router.shortcut_allowed(decision):
            iterations = 0
            call = ToolCall(
                action=decision.tool,
                action_input=self._shortcut_arguments(decision, question),
                thought=f"路由命中：{decision.reason}",
            )
            yield AgentEvent(kind="action", text=f"路由直接调用 {call.action}（跳过模型推理）",
                             data=call.to_dict())
            execution = self.executor.execute_single(call, context=context)
            step = self._step_from_execution(execution, index=1, thought=call.thought, source="router")
            steps.append(step)
            yield AgentEvent(kind="observation", text=step.observation or step.error, step=step)

            if execution.ok:
                answer = execution.observation
                stopped = "routed"
                notices.append(
                    f"该问题由规则路由直接交给 {call.action} 处理，未消耗推理 Token"
                    f"（置信度 {decision.confidence:.2f}）。"
                )
            else:
                degraded = True
                notices.append(
                    f"路由直连 {call.action} 失败（{execution.result.error}），已回退到 ReAct 推理。"
                )
                steps.clear()          # 失败的那一步不进最终轨迹，改由模型重新规划

        # ---- 4. 主循环：Thought → Action → Observation ----
        if stopped != "routed":
            for iteration in range(1, self.config.max_iterations + 1):
                iterations = iteration
                messages = self._build_messages(question, steps, memory_context, decision, iteration)
                try:
                    output = self.llm.generate(
                        messages,
                        temperature=self.config.temperature,
                        max_tokens=self.config.max_tokens,
                    )
                except Exception as exc:              # noqa: BLE001 - 模型异常必须可降级
                    stopped = "error"
                    degraded = True
                    answer = self._friendly_llm_error(exc, steps)
                    notices.append(f"模型调用失败：{exc}")
                    yield AgentEvent(kind="error", text=answer)
                    break

                prompt_tokens += int(getattr(output, "prompt_tokens", 0) or 0)
                completion_tokens += int(getattr(output, "completion_tokens", 0) or 0)

                parsed = parse_model_output(getattr(output, "text", "") or "")

                # 4.1 最终答案
                if parsed.kind == "final":
                    answer = parsed.final_answer.strip()
                    step = AgentStep(
                        index=len(steps) + 1, thought=parsed.thought, action="",
                        observation="", ok=True, source="llm",
                        completion_tokens=int(getattr(output, "completion_tokens", 0) or 0),
                    )
                    steps.append(step)
                    yield AgentEvent(kind="thought", text=parsed.thought or answer, step=step)
                    stopped = "done"
                    break

                # 4.2 解析失败：把错误作为 Observation 反馈给模型，让它自我修正
                if parsed.kind == "invalid":
                    step = AgentStep(
                        index=len(steps) + 1, thought=parsed.thought, action="",
                        observation="", error=parsed.error, ok=False, source="llm",
                        completion_tokens=int(getattr(output, "completion_tokens", 0) or 0),
                    )
                    steps.append(step)
                    yield AgentEvent(kind="error", text=parsed.error, step=step)
                    continue

                # 4.3 工具调用（可能多个 → 并行）
                calls = parsed.calls
                if parsed.thought:
                    yield AgentEvent(kind="thought", text=parsed.thought)

                if calls and all(guard.is_repeating(call) for call in calls):
                    # 先给一次纠正机会：小模型常原样重发上一次调用，直接终止会白白
                    # 丢掉已经拿到的资料。只有"提醒之后仍然重复"才判定死循环。
                    if not loop_warned and iteration < self.config.max_iterations:
                        loop_warned = True
                        warning = self._loop_warning(calls)
                        step = AgentStep(
                            index=len(steps) + 1, thought="", action="", observation="",
                            error=warning, ok=False, source="llm",
                        )
                        steps.append(step)
                        notices.append(warning)
                        yield AgentEvent(kind="error", text=warning, step=step)
                        continue
                    stopped = "loop_detected"
                    degraded = True
                    notices.append(guard.describe() or "检测到重复调用，已强制终止")
                    answer = self._fallback_answer(steps, reason="检测到重复调用，已强制终止")
                    yield AgentEvent(kind="error", text=notices[-1])
                    break

                parallel_group = iteration if len(calls) > 1 else 0
                for call in calls:
                    yield AgentEvent(
                        kind="action",
                        text=f"调用工具 {call.action}",
                        data=call.to_dict(),
                    )
                executions = self.executor.execute(calls, context=context, guard=guard)
                for execution in executions:
                    step = self._step_from_execution(
                        execution,
                        index=len(steps) + 1,
                        thought=execution.call.thought or parsed.thought,
                        parallel_group=parallel_group,
                    )
                    step.completion_tokens = (
                        int(getattr(output, "completion_tokens", 0) or 0) // max(len(calls), 1)
                    )
                    steps.append(step)
                    yield AgentEvent(
                        kind="observation",
                        text=step.observation if step.ok else f"[失败] {step.error}",
                        step=step,
                    )

                if any(guard.is_repeating(call) for call in calls):
                    if not loop_warned and iteration < self.config.max_iterations:
                        loop_warned = True
                        warning = self._loop_warning(calls)
                        steps.append(AgentStep(
                            index=len(steps) + 1, thought="", action="", observation="",
                            error=warning, ok=False, source="llm",
                        ))
                        notices.append(warning)
                        yield AgentEvent(kind="error", text=warning)
                        continue
                    stopped = "loop_detected"
                    degraded = True
                    notices.append(guard.describe() or "同一工具与参数被重复调用，已强制终止")
                    answer = answer or self._fallback_answer(steps, reason="检测到重复调用，已强制终止")
                    yield AgentEvent(kind="error", text=notices[-1])
                    break
            else:
                # 4.4 达到最大迭代仍未结束
                stopped = "max_iterations"
                notices.append(f"已达到最大推理轮次（{self.config.max_iterations}），强制结束。")
                if self.config.force_final_on_max_iterations:
                    answer, extra_prompt, extra_completion = self._force_final(question, steps)
                    prompt_tokens += extra_prompt
                    completion_tokens += extra_completion
                    if not answer:
                        degraded = True
                        answer = self._fallback_answer(steps, reason="达到最大轮次")
                else:
                    degraded = True
                    answer = self._fallback_answer(steps, reason="达到最大轮次")

        # ---- 5. 汇总 ----
        if not answer.strip():
            degraded = True
            answer = self._fallback_answer(steps, reason="模型未给出答案")

        cleaned_answer = _clean_final_answer(answer)
        if cleaned_answer != answer.strip():
            answer = cleaned_answer                     # 模型把答案又包了一层 JSON
        elif _JSON_LIKE_RE.match(answer.strip()) and '"thought"' in answer:
            degraded = True
            notices.append(
                "模型本轮输出的是协议片段（含 thought 的 JSON）而非答案，已如实标注；"
                "建议检查模型是否按输出格式作答或降低问题难度。"
            )

        citations = self._collect_citations(steps)
        tool_calls = sum(1 for step in steps if step.is_tool_call)
        tool_failures = sum(1 for step in steps if step.is_tool_call and not step.ok)

        result = AgentResult(
            question=question,
            answer=answer.strip(),
            steps=steps,
            iterations=iterations,
            stopped_reason=stopped,
            session_id=session_id,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            elapsed_ms=(time.perf_counter() - started) * 1000,
            route=route_payload,
            citations=citations,
            degraded=degraded,
            notices=notices,
            tool_calls=tool_calls,
            tool_failures=tool_failures,
            trace_id=trace_id,
            llm=llm_name,
        )

        # ---- 6. 写回记忆（会话隔离 + 必要时摘要压缩）----
        if self.memory is not None:
            self.memory.add_answer(
                session_id, result.answer, trace_id=trace_id,
                stopped_reason=stopped, tools=result.used_tools,
            )
            if self.memory.should_summarize(session_id):
                before = self.memory.session(session_id).summary
                after = self.memory.summarize(session_id)
                if after and after != before:
                    yield AgentEvent(
                        kind="notice",
                        text=f"历史对话已压缩为摘要（来源：{self.memory.session(session_id).summary_source}）",
                    )

        yield AgentEvent(kind="done", text=result.answer, result=result)

    # ------------------------------------------------------------------ #
    # 内部：Prompt 与辅助
    # ------------------------------------------------------------------ #
    def _build_messages(
        self,
        question: str,
        steps: Sequence[AgentStep],
        memory_context: Sequence[Mapping[str, str]],
        decision: Optional[RoutingDecision],
        iteration: int = 1,
    ) -> List[Dict[str, str]]:
        system = self.system_prompt
        if decision is not None and self.router is not None:
            system += f"\n\n## 五、路由提示（可覆盖）\n{self.router.prompt_hint(decision)}"

        user = (
            "## 对话历史（最近）\n"
            f"{render_memory_context(memory_context)}\n\n"
            "## 已有推理记录\n"
            f"{render_scratchpad(steps, max_chars=self.config.scratchpad_max_chars)}\n\n"
            "## 当前问题\n"
            f"{question}\n\n"
        )
        user += self._finalize_nudge(steps, iteration)
        user += "请输出下一步的 JSON。"
        return [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]

    def _finalize_nudge(self, steps: Sequence[AgentStep], iteration: int) -> str:
        """收尾提醒：小模型（1.5B 级别）拿到工具结果后仍会反复调用工具。

        实测：不给提醒时 3 轮全在调工具，最后只能靠"强制收尾"再花一次生成；
        给提醒后能在一轮内收尾，既省 Token 也省时间。
        """
        has_result = any(step.ok and step.observation for step in steps)
        if not has_result:
            return ""
        if iteration >= self.config.max_iterations:
            return (
                "## 收尾提醒（最后一轮）\n"
                "这是允许推理的最后一轮：**必须**直接输出 final_answer 作答，"
                "不要再调用任何工具；信息不足时也要说明缺什么。\n\n"
            )
        if iteration >= 2:
            return (
                "## 收尾提醒\n"
                "你已经拿到工具结果：如果其中已包含回答所需的信息，"
                "请立即输出 final_answer 结束，不要继续调用工具；"
                "只有确实缺少关键信息时才再调用一次工具。\n\n"
            )
        return ""

    def _shortcut_arguments(self, decision: RoutingDecision, question: str) -> Dict[str, Any]:
        """短路时给工具的参数（不经过模型，所以由路由结果直接推导）。"""
        if decision.tool == "calculator":
            return {"expression": decision.expression or question}
        if decision.tool == "keyword_extract":
            return {"question": question}
        return {}

    def _force_final(self, question: str, steps: Sequence[AgentStep]) -> Tuple[str, int, int]:
        """达到最大轮次后，再要一次"直接给答案"（不再允许调用工具）。"""
        if not steps:
            return "", 0, 0
        messages = [
            {
                "role": "system",
                "content": (
                    "你是科研问答助手。请只依据下面已有的工具观察结果回答用户问题，"
                    "不要再请求调用任何工具；信息不足时明确说明缺什么。"
                ),
            },
            {
                "role": "user",
                "content": (
                    f"## 用户问题\n{question}\n\n"
                    f"## 已获得的工具观察\n{render_scratchpad(steps, max_chars=self.config.scratchpad_max_chars)}\n\n"
                    "请直接给出最终答案。"
                ),
            },
        ]
        try:
            output = self.llm.generate(messages, temperature=self.config.temperature, max_tokens=self.config.max_tokens)
        except Exception:                            # noqa: BLE001
            return "", 0, 0
        text = (getattr(output, "text", "") or "").strip()
        return (
            _clean_final_answer(text),
            int(getattr(output, "prompt_tokens", 0) or 0),
            int(getattr(output, "completion_tokens", 0) or 0),
        )

    def _step_from_execution(
        self,
        execution: ToolExecution,
        *,
        index: int,
        thought: str,
        parallel_group: int = 0,
        source: str = "llm",
    ) -> AgentStep:
        result: ToolResult = execution.result
        observation = result.to_observation(max_chars=self.config.observation_max_chars) if result.ok else ""
        if execution.fallback_from:
            observation = f"（原工具 {execution.fallback_from} 失败，已改用 {result.tool}）\n{observation}"
        return AgentStep(
            index=index,
            thought=thought,
            action=execution.call.action,
            action_input=execution.call.action_input,
            observation=observation,
            error="" if result.ok else (result.error or "工具调用失败"),
            ok=result.ok,
            elapsed_ms=execution.elapsed_ms,
            attempts=execution.attempts,
            parallel_group=parallel_group,
            fallback_from=execution.fallback_from,
            source=source,
            metadata=dict(result.metadata or {}),
        )

    @staticmethod
    def _collect_citations(steps: Sequence[AgentStep]) -> List[Citation]:
        """把 kb_search 返回的引用汇总去重（Agent 答案同样要能溯源）。"""
        citations: List[Citation] = []
        seen: set = set()
        for step in steps:
            if not step.ok:
                continue
            for item in (step.metadata.get("citations") or []):
                if not isinstance(item, Mapping):
                    continue
                try:
                    citation = Citation.from_dict(item)
                except Exception:                    # noqa: BLE001 - 结构不符就跳过
                    continue
                key = (citation.source, citation.page, citation.snippet[:40])
                if key in seen:
                    continue
                seen.add(key)
                citations.append(citation)
        return citations

    def _friendly_llm_error(self, exc: Exception, steps: Sequence[AgentStep]) -> str:
        suggestion = getattr(exc, "suggestion", "")
        lines = ["抱歉，Agent 推理失败。", "", f"原因：{exc}"]
        if suggestion:
            lines += ["", f"建议：{suggestion}"]
        if steps:
            lines += ["", "已获得的资料："]
            for step in steps[-3:]:
                if step.ok and step.observation:
                    lines.append(f"- {step.observation[:160]}")
        return "\n".join(lines)

    def _loop_warning(self, calls: Sequence[ToolCall]) -> str:
        """重复调用时的纠正提示（回填给模型，也写进轨迹与提示语）。"""
        names = "、".join(sorted({call.action for call in calls})) or "工具"
        return (
            f"检测到重复调用：{names} 以完全相同的参数被再次请求。"
            "上面的 Observation 里已经有这次调用的结果，请勿重复调用；"
            "若信息已足够请立即输出 final_answer，若确实缺少信息请换一个更具体的查询或改用其他工具。"
        )

    def _fallback_answer(self, steps: Sequence[AgentStep], *, reason: str) -> str:
        """没有最终答案时的兜底：汇总已有观察，明确说明未完成。"""
        lines = [f"（未能形成完整回答：{reason}）"]
        observations = [step for step in steps if step.ok and step.observation]
        if observations:
            lines.append("")
            lines.append("以下是已经获得的资料：")
            for step in observations[-3:]:
                lines.append(f"- [{step.action}] {step.observation[:300]}")
        else:
            lines.append("本次没有获得任何有效的工具结果，请检查知识库索引与模型服务是否正常。")
        return "\n".join(lines)


# --------------------------------------------------------------------------- #
# 装配函数
# --------------------------------------------------------------------------- #
def build_agent(
    *,
    pipeline: Optional[Any] = None,
    llm: Optional[Any] = None,
    registry: Optional[ToolRegistry] = None,
    config: Optional[AgentConfig] = None,
    memory: Optional[ConversationMemory] = None,
    enable_llm: bool = True,
    include_web_search: bool = True,
    build_pipeline: bool = True,
) -> ReActAgent:
    """按全局配置装配一个可直接使用的 Agent。

    Args:
        pipeline: 复用已有的 RAG 链路（推荐 —— 避免重复加载索引与模型）。
        llm: LLM 客户端；缺省时按 ``src.config.settings`` 自动选择后端。
        registry: 已有工具注册表；缺省时用 :func:`src.tools.build_default_registry`。
        config: Agent 配置；缺省读 ``settings.agent``。
        memory: 记忆模块；缺省时按 ``settings.memory`` 新建（带 LLM 摘要能力）。
        enable_llm: 为 False 时不构造 LLM 客户端（纯工具/路由实验用）。
        include_web_search: 是否包含联网搜索工具。
        build_pipeline: 是否需要自动构造 RAG 链路（已有 pipeline 时忽略）。
    """
    from src.config import settings
    from src.tools import build_default_registry

    cfg = config or settings.agent
    if llm is None:
        if enable_llm:
            from src.generation import build_llm_client

            llm = build_llm_client(
                settings.model.llm_provider,
                model=settings.model.llm_model,
                base_url=settings.model.ollama_base_url,
                local_model=settings.model.local_model,
            )
        else:
            # 不配置模型：显式给一个"永远失败"的客户端，让推理给出清晰提示，
            # 而不是悄悄换成抽取式后端（那会让人误以为 Agent 真的在推理）
            from src.generation import NoopClient

            llm = NoopClient("未配置 LLM（build_agent(enable_llm=False)），仅工具与路由可用")

    if registry is None:
        if pipeline is None and build_pipeline:
            from src.generation import build_pipeline as _build_pipeline

            try:
                pipeline = _build_pipeline(
                    store_directory=str(settings.vector_store_dir),
                    preset=settings.retrieval.preset,
                    llm_model=settings.model.llm_model,
                    embedder_model=settings.model.embedding_model,
                )
            except Exception:                     # noqa: BLE001 - 无索引/无模型也要能构造
                pipeline = None
        registry = build_default_registry(
            pipeline=pipeline, llm=llm, include_web_search=include_web_search
        )

    if memory is None:
        memory = ConversationMemory(llm=llm, config=settings.memory)

    return ReActAgent(llm, registry, cfg, memory=memory)
