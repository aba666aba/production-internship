"""回归：高置信度"无需工具"的意图（闲聊）不得再触发知识库检索。

用户实测现象：问「你好」被答成"神经网络主要有以下几种类型：1. CNN…2. RNN…"，
那些内容是**知识库检索结果**（含语料里的具体篇目引用）。

根因链：
1. 路由判定正确（`你好` → smalltalk，不调工具，置信度 0.90）；
2. 但路由短路只对"要调工具"的意图生效，闲聊不短路 → 进入 ReAct 循环；
3. 是否检索由模型自决，小模型拿**上一轮的查询词**去调 kb_search，于是答出论文内容。

修法（方案 A）：路由判定"不需要工具"且置信度 ≥ `tool_free_intent_confidence`（0.85）时
① Prompt 加硬约束禁止工具；② 模型若仍请求工具则**拒绝执行**并纠正一轮；
③ 仍不听从则按路由结论直接作答（不碰检索）。

本文件用"永远想调工具的假 LLM"来验证 ②③，从而不依赖真实模型的行为。
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, List, Mapping

import pytest

CODE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CODE))

from src.tools.base import BaseTool, ToolRegistry, ToolResult  # noqa: E402


class ToolHungryLLM:
    """永远请求调用 kb_search 的假 LLM —— 模拟"不听劝"的小模型。"""

    name = "stub:tool-hungry"

    def __init__(self) -> None:
        self.calls: List[List[Mapping[str, str]]] = []

    def is_available(self) -> bool:
        return True

    def generate(self, messages, **_kwargs) -> Any:
        self.calls.append(list(messages))
        from src.generation.llm_client import GenerationOutput

        return GenerationOutput(
            text='{"thought": "我要查知识库", "action": "kb_search", '
                 '"action_input": {"query": "神经网络类型", "mode": "context"}}',
            prompt_tokens=10,
            completion_tokens=10,
        )


class RecordingTool(BaseTool):
    """记录被调用次数的假工具（用来断言"根本没有执行检索"）。

    继承 BaseTool 而非裸类：注册表与路由器会调用 `is_available()` 等方法，
    裸对象会因为缺方法而报错（第一版就这么踩的）。
    """

    name = "kb_search"
    description = "假检索工具"
    #: 与真实 `KnowledgeBaseSearchTool.parameters` 对齐（query / mode / top_n）。
    #: 不对齐的后果：严格参数校验会拒绝调用（"不支持的参数 mode"），工具根本不会执行，
    #: 于是"知识类问题仍会检索"的反例测试会假失败（第一版就踩了这个坑）。
    parameters = {
        "type": "object",
        "properties": {
            "query": {"type": "string"},
            "mode": {"type": "string", "enum": ["answer", "context"]},
            "top_n": {"type": "integer"},
        },
        "required": ["query"],
    }

    def __init__(self) -> None:
        super().__init__()
        self.calls = 0

    def run(self, **kwargs) -> ToolResult:
        self.calls += 1
        return ToolResult(ok=True, content="神经网络主要有以下几种类型：CNN、RNN…")


@pytest.fixture()
def agent_with_tool(monkeypatch):
    """装配一个 Agent：假 LLM + 假 kb_search 工具（不碰真实索引与模型）。"""
    from src.agent import build_agent

    llm = ToolHungryLLM()
    tool = RecordingTool()
    registry = ToolRegistry()
    registry.register(tool)

    agent = build_agent(llm=llm, registry=registry, build_pipeline=False)
    return agent, tool, llm


class TestGreetingDoesNotRetrieve:
    def test_greeting_routes_to_smalltalk_without_tool(self, agent_with_tool) -> None:
        agent, _tool, _llm = agent_with_tool
        decision = agent.router.route("你好")
        assert decision.question_type == "smalltalk"
        assert not decision.tool
        assert decision.confidence >= agent.config.tool_free_intent_confidence

    def test_tool_call_is_refused_for_greeting(self, agent_with_tool) -> None:
        """即使模型坚持要检索，也必须被拒绝执行 —— 这是本次修的核心。"""
        agent, tool, _llm = agent_with_tool
        result = agent.run("你好", session_id="greet-1")

        assert tool.calls == 0, "闲聊触发了知识库检索（修前就是这个问题）"
        # 假工具的返回内容是"神经网络主要有以下几种类型：CNN、RNN…"。
        # 断言它没出现在答案里 —— 说明检索结果没被当作寒暄的回答。
        assert "CNN、RNN" not in (result.answer or ""), "答案里出现了知识库检索结果"
        assert result.stopped_reason in {"done", "tool_free_forced"}

    def test_prompt_forbids_tools_for_greeting(self, agent_with_tool) -> None:
        """Prompt 里必须出现"禁止调用任何工具"的硬约束（否则小模型不听）。"""
        agent, _tool, llm = agent_with_tool
        agent.run("你好", session_id="greet-2")
        assert llm.calls, "模型应被调用过"
        system = llm.calls[0][0]["content"]
        assert "禁止调用任何工具" in system


class TestNormalQuestionsStillRetrieve:
    def test_knowledge_question_still_uses_tool(self, agent_with_tool) -> None:
        """反例保护：正常知识类问题**不能**被这条规则误伤。"""
        agent, tool, _llm = agent_with_tool
        result = agent.run("EFFNet 的 mAP50 是多少？", session_id="kb-1")
        decision = agent.router.route("EFFNet 的 mAP50 是多少？")
        assert tool.calls >= 1, (
            f"知识类问题必须照常检索（类型={decision.question_type} "
            f"工具={decision.tool} 置信度={decision.confidence:.2f} 停止原因={result.stopped_reason}）"
        )
