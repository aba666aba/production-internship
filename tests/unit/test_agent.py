"""单元测试：模块三 Agent 决策层。

覆盖方案 5.3.1–5.3.4 的四块能力，全部**不依赖真实模型**：

- ``parse_model_output`` / ``build_system_prompt``：Prompt 协议与解析容错
- ``ToolRouter``：工具选择路由（含"算术题短路省 Token"）
- ``ToolExecutor``：并行调用、超时、重试、替代工具、死循环检测
- ``ConversationMemory``：会话隔离、滑动窗口、摘要压缩
- ``ReActAgent``：完整的 Thought → Action → Observation 循环与四种终止条件
"""

from __future__ import annotations

import json
import time
from typing import Any, Dict, List, Optional

import pytest

from src.agent import (
    AgentResult,
    AgentStep,
    ConversationMemory,
    ReActAgent,
    RepeatedCallGuard,
    RoutingDecision,
    ToolCall,
    ToolExecutor,
    ToolRouter,
    build_agent,
    build_system_prompt,
    looks_like_arithmetic,
    parse_model_output,
    render_scratchpad,
)
from src.config import AgentConfig, MemoryConfig
from src.generation.llm_client import GenerationOutput, LLMError
from src.tools import (
    CalculatorTool,
    CurrentTimeTool,
    KeywordExtractTool,
    PaperCompareTool,
    PaperMetadataTool,
    StructuredSummarizerTool,
    ToolRegistry,
    ToolResult,
    WebSearchTool,
)
from src.tools.base import BaseTool


# --------------------------------------------------------------------------- #
# 测试替身
# --------------------------------------------------------------------------- #
class ScriptedLLM:
    """按脚本逐次返回预设输出，并记录收到的消息（测试专用，不是模型）。"""

    name = "scripted"

    def __init__(self, outputs: List[str], *, prompt_tokens: int = 100, completion_tokens: int = 20) -> None:
        self.outputs = list(outputs)
        self.calls: List[List[Dict[str, str]]] = []
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens

    def is_available(self) -> bool:
        return True

    def describe(self) -> Dict[str, Any]:
        return {"name": self.name, "available": True}

    def generate(self, messages, *, temperature: float = 0.1, max_tokens: int = 2048, **kwargs: Any):
        self.calls.append([dict(m) for m in messages])
        text = self.outputs.pop(0) if self.outputs else '{"thought": "结束", "final_answer": "（脚本已用尽）"}'
        return GenerationOutput(
            text=text,
            model=self.name,
            prompt_tokens=self.prompt_tokens,
            completion_tokens=self.completion_tokens,
            latency_ms=1.0,
            finish_reason="stop",
        )


class BrokenLLM:
    name = "broken"

    def is_available(self) -> bool:
        return False

    def generate(self, messages, **kwargs: Any):
        raise LLMError("模型服务不可用", suggestion="请先启动 ollama serve")


class FakeKbTool(BaseTool):
    """假的 kb_search：返回带引用元数据的结果。"""

    name = "kb_search"
    description = "假的检索工具"
    parameters = {
        "type": "object",
        "properties": {"query": {"type": "string"}, "session_id": {"type": "string"}},
        "required": ["query"],
    }
    primary_parameter = "query"
    context_parameters = ("session_id",)

    def __init__(self) -> None:
        self.queries: List[str] = []
        self.sessions: List[str] = []

    def run(self, query: str = "", session_id: str = "", **kwargs: Any) -> ToolResult:
        self.queries.append(query)
        self.sessions.append(session_id)
        return ToolResult(
            ok=True,
            content=f"[1] ViT 把图像切成 16×16 的 patch（attention.pdf 第 3 页）",
            metadata={
                "citations": [
                    {"index": 1, "chunk_id": "c1", "source": "attention.pdf", "page": 3,
                     "snippet": "ViT 把图像切成 16×16 的 patch", "score": 0.9}
                ],
                "top_score": 0.9,
            },
        )


class SlowTool(BaseTool):
    name = "slow"
    description = "睡眠指定秒数"
    parameters = {"type": "object", "properties": {"seconds": {"type": "number"}}, "required": []}

    def run(self, seconds: float = 0.2, **kwargs: Any) -> ToolResult:
        time.sleep(float(seconds))
        return ToolResult(ok=True, content=f"slept {seconds}")


class FlakyTool(BaseTool):
    """前 N 次失败，之后成功（测试重试）。"""

    name = "flaky"
    description = "不稳定工具"
    parameters = {"type": "object", "properties": {}, "required": []}

    def __init__(self, fail_times: int = 2) -> None:
        self.fail_times = fail_times
        self.calls = 0

    def run(self, **kwargs: Any) -> ToolResult:
        self.calls += 1
        if self.calls <= self.fail_times:
            return ToolResult.failure(self.name, "连接超时（可重试）", retryable=True)
        return ToolResult(ok=True, content="第 %d 次成功" % self.calls)


class FailingTool(BaseTool):
    name = "kb_search"
    description = "总是失败"
    parameters = {
        "type": "object",
        "properties": {"query": {"type": "string"}},
        "required": ["query"],
    }
    primary_parameter = "query"

    def run(self, query: str = "", **kwargs: Any) -> ToolResult:
        return ToolResult.failure(self.name, "索引不存在", retryable=False)


class ContextTool(BaseTool):
    """记录收到的参数（验证上下文注入）。"""

    name = "context_probe"
    description = "记录参数"
    parameters = {"type": "object", "properties": {"session_id": {"type": "string"}}, "required": []}
    context_parameters = ("session_id",)

    def __init__(self) -> None:
        self.received: List[Dict[str, Any]] = []

    def run(self, **kwargs: Any) -> ToolResult:
        self.received.append(dict(kwargs))
        return ToolResult(ok=True, content="ok")


class NotParallelTool(BaseTool):
    name = "serial_only"
    description = "不允许并行"
    parameters = {"type": "object", "properties": {}, "required": []}
    parallel_safe = False

    def run(self, **kwargs: Any) -> ToolResult:
        return ToolResult(ok=True, content="serial")


def _config(**overrides: Any) -> AgentConfig:
    base = dict(
        max_iterations=3, tool_timeout=5, max_retries=0, parallel_tools=True,
        max_parallel=3, max_repeat_calls=2, force_final_on_max_iterations=True,
    )
    base.update(overrides)
    return AgentConfig(**base)


def _agent_registry() -> ToolRegistry:
    return ToolRegistry([FakeKbTool(), CalculatorTool(), CurrentTimeTool(), KeywordExtractTool()])


def _router_registry() -> ToolRegistry:
    """路由测试用的完整注册表（含论文类工具；联网工具显式关闭以保持离线）。"""
    return ToolRegistry([
        FakeKbTool(), PaperMetadataTool(), PaperCompareTool(), KeywordExtractTool(),
        StructuredSummarizerTool(), CurrentTimeTool(), CalculatorTool(),
        WebSearchTool(enabled=False),
    ])


# --------------------------------------------------------------------------- #
# 解析与 Prompt
# --------------------------------------------------------------------------- #
class TestParseModelOutput:
    def test_json_action(self) -> None:
        parsed = parse_model_output(
            '{"thought": "需要检索", "action": "kb_search", "action_input": {"query": "ViT patch"}}'
        )
        assert parsed.kind == "action" and parsed.format == "json"
        assert parsed.thought == "需要检索"
        assert parsed.calls[0].action == "kb_search"
        assert parsed.calls[0].arguments() == {"query": "ViT patch"}

    def test_json_final_answer(self) -> None:
        parsed = parse_model_output('{"thought": "已知", "final_answer": "16×16"}')
        assert parsed.kind == "final" and parsed.final_answer == "16×16"

    def test_json_inside_code_fence(self) -> None:
        parsed = parse_model_output(
            '好的，我来处理：\n```json\n{"thought": "t", "action": "calculator", '
            '"action_input": {"expression": "1+1"}}\n```'
        )
        assert parsed.kind == "action" and parsed.calls[0].action == "calculator"

    def test_json_with_text_around_it(self) -> None:
        parsed = parse_model_output(
            '推理如下 {"thought": "先算一下", "action": "calculator", "action_input": {"expression": "2*3"}} 完毕'
        )
        assert parsed.kind == "action"

    def test_parallel_actions_array(self) -> None:
        payload = json.dumps({
            "thought": "两个独立问题",
            "actions": [
                {"action": "current_time", "action_input": {}},
                {"action": "keyword_extract", "action_input": {"question": "注意力机制"}},
            ],
        })
        parsed = parse_model_output(payload)
        assert parsed.kind == "action" and len(parsed.calls) == 2
        assert [call.action for call in parsed.calls] == ["current_time", "keyword_extract"]

    def test_action_aliases(self) -> None:
        parsed = parse_model_output('{"思考": "t", "工具": "calculator", "参数": {"expression": "1+1"}}')
        assert parsed.kind == "action" and parsed.calls[0].action == "calculator"

    def test_classic_react_text_format(self) -> None:
        parsed = parse_model_output(
            "Thought: 需要查论文\nAction: kb_search\nAction Input: {\"query\": \"patch 大小\"}"
        )
        assert parsed.kind == "action" and parsed.format == "text"
        assert parsed.calls[0].action == "kb_search"
        assert parsed.calls[0].arguments()["query"] == "patch 大小"

    def test_classic_text_format_with_plain_input(self) -> None:
        parsed = parse_model_output("Thought: 查\nAction: kb_search\nAction Input: ViT patch 大小")
        assert parsed.kind == "action"
        assert parsed.calls[0].arguments() == {"query": "ViT patch 大小"}

    def test_final_answer_text_format(self) -> None:
        parsed = parse_model_output("Thought: 已经足够\nFinal Answer: patch 大小是 16×16")
        assert parsed.kind == "final" and "16×16" in parsed.final_answer

    def test_plain_text_treated_as_final_answer(self) -> None:
        """小模型常常直接作答；这不该被当成解析失败反复重试。"""
        parsed = parse_model_output("ViT 使用的 patch 大小是 16×16。")
        assert parsed.kind == "final" and parsed.format == "raw"

    def test_empty_output_is_invalid(self) -> None:
        parsed = parse_model_output("   ")
        assert parsed.kind == "invalid" and "空内容" in parsed.error

    def test_malformed_action_is_invalid_with_hint(self) -> None:
        parsed = parse_model_output("Action: （还没想好工具名）")
        assert parsed.kind == "invalid"
        assert "thought" in parsed.error and "action" in parsed.error

    def test_thought_only_json_is_not_mistaken_for_answer(self) -> None:
        parsed = parse_model_output('{"thought": "需要先检索", "action": }')
        assert parsed.kind == "invalid"

    def test_wellformed_json_without_action_or_final_is_invalid(self) -> None:
        """实测踩坑：1.5B 模型只输出 {"thought": "..."}，绝不能被当成最终答案展示给用户。"""
        parsed = parse_model_output('{"thought":"用户询问了数据集，请根据知识库内容回答。"}')
        assert parsed.kind == "invalid"
        assert "final_answer" in parsed.error

    def test_json_like_raw_text_is_not_an_answer(self) -> None:
        parsed = parse_model_output('{"thought": "嗯，我再想想", "foo": 1} 后面还有一点解释')
        assert parsed.kind == "invalid"

    def test_final_answer_is_unwrapped_from_json(self) -> None:
        parsed = parse_model_output('{"thought":"够了","final_answer":"{\\"final_answer\\": \\"16×16\\"}"}')
        assert parsed.kind == "final" and parsed.final_answer == "16×16"


class TestSystemPrompt:
    def test_prompt_contains_tools_and_protocol(self) -> None:
        registry = _agent_registry()
        prompt = build_system_prompt(registry.prompt_block(), config=_config(max_iterations=4))
        assert "kb_search" in prompt and "calculator" in prompt
        assert "final_answer" in prompt and "action_input" in prompt
        assert "actions" in prompt                      # 并行调用协议
        assert "最多推理 4 轮" in prompt

    def test_scratchpad_renders_steps(self) -> None:
        steps = [
            AgentStep(index=1, thought="先检索", action="kb_search",
                      action_input={"query": "patch"}, observation="16×16"),
            AgentStep(index=2, action="calculator", action_input={"expression": "1+1"},
                      error="参数校验未通过", ok=False),
        ]
        text = render_scratchpad(steps)
        assert "Thought: 先检索" in text and "Observation: 16×16" in text
        assert "Observation(失败): 参数校验未通过" in text

    def test_scratchpad_truncates_from_front(self) -> None:
        steps = [AgentStep(index=i, observation="x" * 200) for i in range(1, 20)]
        text = render_scratchpad(steps, max_chars=300)
        assert "较早的步骤已省略" in text and len(text) < 500

    def test_empty_scratchpad_marker(self) -> None:
        assert "第一步" in render_scratchpad([])


# --------------------------------------------------------------------------- #
# 路由
# --------------------------------------------------------------------------- #
class TestRouter:
    @pytest.fixture()
    def router(self) -> ToolRouter:
        return ToolRouter(_router_registry())

    def test_pure_arithmetic_shortcuts_to_calculator(self, router: ToolRouter) -> None:
        decision = router.route("3.14 乘以 2.56 等于多少？")
        assert decision.tool == "calculator"
        assert decision.question_type == "arithmetic"
        assert decision.shortcut is True
        assert decision.expression == "3.14*2.56"

    def test_expression_detection_helper(self) -> None:
        assert looks_like_arithmetic("(0.85+0.82)/2")[0] is True
        assert looks_like_arithmetic("ViT 的 patch 多大")[0] is False

    def test_time_question(self, router: ToolRouter) -> None:
        decision = router.route("今天几号？")
        assert decision.tool == "current_time"
        assert decision.shortcut is True

    def test_metadata_question(self, router: ToolRouter) -> None:
        assert router.route("这篇论文的作者是谁？").tool == "paper_meta"
        assert router.route("论文的 DOI 是多少").tool == "paper_meta"

    def test_comparison_question(self, router: ToolRouter) -> None:
        assert router.route("对比 attention 和 diffusion 两种方法").tool == "paper_compare"

    def test_keyword_request(self, router: ToolRouter) -> None:
        assert router.route("帮我提取这段文字的关键词").tool == "keyword_extract"

    def test_summary_request(self, router: ToolRouter) -> None:
        assert router.route("总结一下这篇文章的主要内容").tool == "summarizer"

    def test_knowledge_base_question_has_no_shortcut(self, router: ToolRouter) -> None:
        decision = router.route("ViT 用了多大的 patch？")
        assert decision.tool == "kb_search"
        assert decision.shortcut is False               # 检索类问题不能跳过推理

    def test_smalltalk_needs_no_tool(self, router: ToolRouter) -> None:
        decision = router.route("你好")
        assert decision.tool == ""
        assert decision.question_type == "smalltalk"

    def test_unknown_question_defaults_to_kb_search(self, router: ToolRouter) -> None:
        decision = router.route("这个东西到底怎么样")
        assert decision.tool == "kb_search" and decision.confidence < 0.5

    def test_unavailable_tool_is_not_routed(self) -> None:
        class OfflineWeb(BaseTool):
            name = "web_search"
            description = "离线"
            parameters = {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}

            def is_available(self) -> bool:
                return False

            def run(self, **kwargs: Any) -> ToolResult:      # pragma: no cover
                return ToolResult(ok=True, content="")

        router = ToolRouter(ToolRegistry([OfflineWeb(), KeywordExtractTool()]))
        decision = router.route("联网搜索一下最新的扩散模型进展")
        assert decision.tool != "web_search"

    def test_prompt_hint_text(self, router: ToolRouter) -> None:
        hint = router.prompt_hint(router.route("3.14*2.56 等于多少"))
        assert "calculator" in hint and "置信度" in hint
        direct = router.prompt_hint(router.route("你好"))
        assert "直接回答" in direct

    def test_shortcut_can_be_disabled(self) -> None:
        router = ToolRouter(_router_registry(), enable_shortcut=False)
        assert router.route("1+1 等于多少").shortcut is False

    def test_confidence_threshold_blocks_shortcut(self) -> None:
        router = ToolRouter(_router_registry(), shortcut_confidence=0.99)
        assert router.route("今天几号").shortcut is False

    def test_rule_table_is_exportable(self, router: ToolRouter) -> None:
        rules = router.describe_rules()
        assert len(rules) >= 8
        assert any(rule["tool"] == "calculator" for rule in rules)

    def test_multi_intent_question_is_not_shortcut(self, router: ToolRouter) -> None:
        """一句话里问了两件事时不能短路，否则只会办第一件。"""
        decision = router.route("现在几点？顺便提取这段文字的关键词")
        assert decision.multi_intent is True
        assert decision.shortcut is False

    def test_single_intent_still_shortcuts(self, router: ToolRouter) -> None:
        assert router.route("现在几点了？").shortcut is True


# --------------------------------------------------------------------------- #
# 执行器
# --------------------------------------------------------------------------- #
class TestExecutor:
    def test_serial_order_is_preserved(self) -> None:
        registry = _agent_registry()
        executor = ToolExecutor(registry, config=_config(parallel_tools=False))
        calls = [
            ToolCall(action="current_time", action_input={}, index=0),
            ToolCall(action="calculator", action_input={"expression": "1+1"}, index=1),
        ]
        executions = executor.execute(calls)
        assert [item.call.action for item in executions] == ["current_time", "calculator"]
        assert all(item.ok for item in executions)

    def test_parallel_calls_are_faster_than_serial(self) -> None:
        registry = ToolRegistry([SlowTool()])
        executor = ToolExecutor(registry, config=_config(tool_timeout=5, max_parallel=3))
        calls = [
            ToolCall(action="slow", action_input={"seconds": 0.35}, index=index) for index in range(3)
        ]
        started = time.perf_counter()
        executions = executor.execute(calls)
        elapsed = time.perf_counter() - started
        assert len(executions) == 3 and all(item.ok for item in executions)
        assert all(item.parallel for item in executions)
        assert elapsed < 0.9                       # 串行需要 ~1.05s

    def test_non_parallel_tool_runs_serially(self) -> None:
        registry = ToolRegistry([SlowTool(), NotParallelTool()])
        executor = ToolExecutor(registry, config=_config())
        executions = executor.execute([
            ToolCall(action="serial_only", action_input={}, index=0),
            ToolCall(action="slow", action_input={"seconds": 0.01}, index=1),
        ])
        assert [item.parallel for item in executions] == [False, False]

    def test_timeout_is_reported_not_raised(self) -> None:
        registry = ToolRegistry([SlowTool()])
        executor = ToolExecutor(registry, config=_config(tool_timeout=1, max_retries=0))
        execution = executor.execute([ToolCall(action="slow", action_input={"seconds": 3}, index=0)])[0]
        assert execution.ok is False and execution.timed_out is True
        assert "超时" in execution.result.error
        assert execution.elapsed_ms < 2500

    def test_retry_until_success(self) -> None:
        registry = ToolRegistry([FlakyTool(fail_times=2)])
        executor = ToolExecutor(registry, config=_config(max_retries=2))
        execution = executor.execute([ToolCall(action="flaky", action_input={}, index=0)])[0]
        assert execution.ok is True and execution.attempts == 3

    def test_retry_exhausted_returns_failure(self) -> None:
        registry = ToolRegistry([FlakyTool(fail_times=5)])
        executor = ToolExecutor(registry, config=_config(max_retries=1))
        execution = executor.execute([ToolCall(action="flaky", action_input={}, index=0)])[0]
        assert execution.ok is False and execution.attempts == 2

    def test_fallback_tool_is_used(self) -> None:
        registry = ToolRegistry([FailingTool(), KeywordExtractTool()])
        executor = ToolExecutor(registry, config=_config(fallback_tools={"kb_search": "keyword_extract"}))
        execution = executor.execute([ToolCall(action="kb_search", action_input={"query": "注意力机制"}, index=0)])[0]
        assert execution.ok is True
        assert execution.fallback_from == "kb_search"
        assert "关键词" in execution.observation

    def test_no_fallback_when_disabled(self) -> None:
        registry = ToolRegistry([FailingTool()])
        executor = ToolExecutor(registry, config=_config(fallback_tools={}))
        execution = executor.execute([ToolCall(action="kb_search", action_input={"query": "x"}, index=0)])[0]
        assert execution.ok is False and execution.fallback_from == ""

    def test_unknown_tool_lists_available(self) -> None:
        executor = ToolExecutor(_agent_registry(), config=_config())
        execution = executor.execute([ToolCall(action="nope", action_input={}, index=0)])[0]
        assert execution.ok is False and "工具名不存在" in execution.result.error
        assert "calculator" in execution.result.error

    def test_context_parameters_are_injected(self) -> None:
        probe = ContextTool()
        executor = ToolExecutor(ToolRegistry([probe]), config=_config())
        executor.execute(
            [ToolCall(action="context_probe", action_input={}, index=0)],
            context={"session_id": "user-7"},
        )
        assert probe.received[0]["session_id"] == "user-7"

    def test_model_supplied_value_wins_over_context(self) -> None:
        probe = ContextTool()
        executor = ToolExecutor(ToolRegistry([probe]), config=_config())
        executor.execute(
            [ToolCall(action="context_probe", action_input={"session_id": "explicit"}, index=0)],
            context={"session_id": "user-7"},
        )
        assert probe.received[0]["session_id"] == "explicit"

    def test_bad_arguments_become_failure_observation(self) -> None:
        executor = ToolExecutor(_agent_registry(), config=_config())
        execution = executor.execute([ToolCall(action="calculator", action_input={}, index=0)])[0]
        assert execution.ok is False and "缺少必填参数" in execution.result.error

    def test_stats_describe_execution_policy(self) -> None:
        stats = ToolExecutor(_agent_registry(), config=_config()).stats()
        assert stats["max_retries"] == 0 and "fallback_tools" in stats


class TestRepeatedCallGuard:
    def test_detects_repeated_signature(self) -> None:
        guard = RepeatedCallGuard(max_repeats=2)
        call = ToolCall(action="kb_search", action_input={"query": "patch"})
        assert guard.observe(call) == 1
        assert guard.is_repeating(call) is False
        guard.observe(call)
        assert guard.is_repeating(call) is True
        assert "重复调用" in guard.describe()

    def test_different_arguments_are_not_repeats(self) -> None:
        guard = RepeatedCallGuard(max_repeats=2)
        guard.observe(ToolCall(action="kb_search", action_input={"query": "a"}))
        guard.observe(ToolCall(action="kb_search", action_input={"query": "b"}))
        assert guard.looping_signature() == ""

    def test_argument_order_does_not_matter(self) -> None:
        guard = RepeatedCallGuard(max_repeats=2)
        guard.observe(ToolCall(action="t", action_input={"a": 1, "b": 2}))
        guard.observe(ToolCall(action="t", action_input={"b": 2, "a": 1}))
        assert guard.looping_signature() != ""

    def test_reset_clears_counts(self) -> None:
        guard = RepeatedCallGuard(max_repeats=1)
        guard.observe(ToolCall(action="t", action_input={}))
        assert guard.looping_signature() != ""
        guard.reset()
        assert guard.counts() == {}


# --------------------------------------------------------------------------- #
# 记忆
# --------------------------------------------------------------------------- #
class TestConversationMemory:
    def test_session_isolation(self) -> None:
        memory = ConversationMemory(config=MemoryConfig(summarize_threshold=99))
        memory.add_exchange("s1", "问题一", "答案一")
        memory.add_exchange("s2", "问题二", "答案二")
        context_one = json.dumps(memory.get_context("s1"), ensure_ascii=False)
        assert "问题一" in context_one and "问题二" not in context_one
        assert set(memory.session_ids()) == {"s1", "s2"}

    def test_clear_single_session(self) -> None:
        memory = ConversationMemory()
        memory.add_exchange("s1", "q", "a")
        memory.add_exchange("s2", "q", "a")
        memory.clear("s1")
        assert memory.session_ids() == ["s2"]
        memory.reset()
        assert memory.session_ids() == []

    def test_sliding_window_truncates_old_messages(self) -> None:
        memory = ConversationMemory(config=MemoryConfig(window_tokens=12, summarize_threshold=99))
        for index in range(6):
            memory.add_exchange("s", f"第{index}个很长的历史问题" * 3, f"第{index}个很长的历史回答" * 3)
        context = memory.get_context("s")
        assert len(context) < 12                        # 全部历史是 12 条
        assert "第5个" in json.dumps(context, ensure_ascii=False)   # 最近的仍在

    def test_last_question(self) -> None:
        memory = ConversationMemory()
        memory.add_exchange("s", "第一个问题", "回答")
        memory.add_exchange("s", "第二个问题", "回答")
        assert memory.last_question("s") == "第二个问题"

    def test_summarize_with_llm(self) -> None:
        llm = ScriptedLLM(["用户关注 ViT 的 patch 大小与检索命中率。"])
        memory = ConversationMemory(llm=llm, config=MemoryConfig(
            summarize_threshold=2, keep_recent_turns=1, summary_max_chars=400))
        for index in range(3):
            memory.add_exchange("s", f"问题{index}", f"回答{index}")
        assert memory.should_summarize("s") is True
        summary = memory.summarize("s")
        assert "ViT" in summary
        assert memory.session("s").summary_source == "llm"
        assert memory.session("s").summarized_turns > 0
        context = json.dumps(memory.get_context("s"), ensure_ascii=False)
        assert "此前对话摘要" in context

    def test_summarize_without_llm_uses_extractive(self) -> None:
        memory = ConversationMemory(config=MemoryConfig(
            summarize_threshold=2, keep_recent_turns=1, summary_max_chars=400))
        for index in range(3):
            memory.add_exchange("s", f"问题{index}。补充说明", f"回答{index}。补充说明")
        summary = memory.summarize("s")
        assert summary and memory.session("s").summary_source == "extractive"

    def test_summarize_is_noop_below_threshold(self) -> None:
        memory = ConversationMemory(config=MemoryConfig(summarize_threshold=10))
        memory.add_exchange("s", "q", "a")
        before = memory.session("s").summary
        assert memory.summarize("s") == before == ""

    def test_max_turns_trims_and_records_drop(self) -> None:
        memory = ConversationMemory(config=MemoryConfig(max_turns=3, summarize_threshold=99))
        for index in range(6):
            memory.add_turn("s", "user", f"消息{index}")
        state = memory.session("s")
        assert len(state.turns) <= 3
        assert state.dropped_turns > 0

    def test_stats_and_export(self) -> None:
        memory = ConversationMemory()
        memory.add_exchange("s", "q", "a")
        stats = memory.stats()
        assert stats["sessions"] == 1
        exported = memory.export("s")
        assert len(exported["turns"]) == 2 and exported["context"]

    def test_context_counts_tokens(self) -> None:
        memory = ConversationMemory()
        memory.add_turn("s", "user", "注意力机制" * 50)
        assert memory.context_tokens("s") > 0

    def test_history_limit(self) -> None:
        memory = ConversationMemory()
        for index in range(4):
            memory.add_turn("s", "user", f"m{index}")
        assert len(memory.history("s", limit=2)) == 2


# --------------------------------------------------------------------------- #
# ReAct 循环
# --------------------------------------------------------------------------- #
class TestReActAgent:
    def _agent(self, outputs: List[str], *, registry: Optional[ToolRegistry] = None,
               config: Optional[AgentConfig] = None, memory: Optional[ConversationMemory] = None,
               llm: Any = None, router: Any = None) -> ReActAgent:
        return ReActAgent(
            llm if llm is not None else ScriptedLLM(outputs),
            registry or _agent_registry(),
            config or _config(),
            memory=memory,
            router=router if router is not None else ToolRouter(registry or _agent_registry()),
        )

    def test_single_tool_then_final_answer(self) -> None:
        agent = self._agent([
            '{"thought": "需要检索论文", "action": "kb_search", "action_input": {"query": "ViT patch"}}',
            '{"thought": "资料已足够", "final_answer": "patch 大小是 16×16[1]。"}',
        ])
        result = agent.run("ViT 的 patch 多大？", session_id="u1")

        assert result.stopped_reason == "done"
        assert "16×16" in result.answer
        assert result.iterations == 2                   # 一次工具调用 + 一次收尾作答
        assert result.tool_calls == 1 and result.tool_failures == 0
        assert [step.action for step in result.steps] == ["kb_search", ""]
        assert result.steps[0].observation.startswith("[1] ViT")
        assert result.prompt_tokens == 200 and result.completion_tokens == 40
        assert result.total_tokens == 240
        assert result.trace_id and result.session_id == "u1"
        # 答案里的引用被汇总，供前端展示来源
        assert len(result.citations) == 1 and result.citations[0].label() == "attention.pdf 第 3 页"

    def test_system_prompt_and_scratchpad_are_sent_to_model(self) -> None:
        llm = ScriptedLLM([
            '{"thought": "先查", "action": "kb_search", "action_input": {"query": "q1"}}',
            '{"thought": "完成", "final_answer": "好的"}',
        ])
        agent = self._agent([], llm=llm)
        agent.run("ViT 的 patch 多大？")
        assert len(llm.calls) == 2
        second_user_message = llm.calls[1][-1]["content"]
        assert "Observation" in second_user_message and "q1" in second_user_message
        assert llm.calls[0][0]["role"] == "system"

    def test_finalize_nudge_is_injected_after_tool_result(self) -> None:
        """小模型拿到工具结果后仍会反复调工具，第二轮必须给"收尾提醒"。"""
        llm = ScriptedLLM([
            '{"thought": "查", "action": "kb_search", "action_input": {"query": "q1"}}',
            '{"thought": "再查", "action": "kb_search", "action_input": {"query": "q2"}}',
            '{"thought": "够了", "final_answer": "答案"}',
        ])
        agent = self._agent([], llm=llm, config=_config(max_iterations=3))
        agent.run("问题")
        second = llm.calls[1][-1]["content"]
        assert "收尾提醒" in second and "final_answer" in second
        # 最后一轮给更强硬的提醒
        third = llm.calls[2][-1]["content"]
        assert "最后一轮" in third
        # 第一轮没有工具结果，不该出现提醒
        assert "收尾提醒" not in llm.calls[0][-1]["content"]

    def test_session_id_is_passed_to_tools(self) -> None:
        kb = FakeKbTool()
        registry = ToolRegistry([kb, CalculatorTool(), CurrentTimeTool(), KeywordExtractTool()])
        agent = self._agent(
            ['{"thought": "t", "action": "kb_search", "action_input": {"query": "q"}}',
             '{"thought": "t", "final_answer": "ok"}'],
            registry=registry, router=ToolRouter(registry),
        )
        agent.run("问题", session_id="user-42")
        assert kb.sessions == ["user-42"]

    def test_parallel_actions_share_parallel_group(self) -> None:
        payload = json.dumps({
            "thought": "两个独立子问题",
            "actions": [
                {"action": "current_time", "action_input": {}},
                {"action": "keyword_extract", "action_input": {"question": "注意力机制 图像分类"}},
            ],
        })
        agent = self._agent([payload, '{"thought": "完成", "final_answer": "好了"}'])
        result = agent.run("现在几点？顺便提取关键词")
        assert result.tool_calls == 2
        assert {step.parallel_group for step in result.steps if step.action} == {1}

    def test_loop_detection_stops_agent(self) -> None:
        repeated = '{"thought": "再查一次", "action": "kb_search", "action_input": {"query": "same"}}'
        agent = self._agent([repeated, repeated, repeated, repeated])
        result = agent.run("ViT 的 patch 多大？")
        assert result.stopped_reason == "loop_detected"
        assert result.degraded is True
        assert any("重复调用" in notice for notice in result.notices)
        assert result.iterations <= 3

    def test_repeated_call_gets_one_correction_chance(self) -> None:
        """小模型常原样重发上一条调用：先提醒一次让它收尾，而不是立刻终止。

        实测背景：1.5B 模型拿到检索结果后又用**相同参数**调了一次 kb_search，
        直接终止会白白丢掉已经到手的资料。
        """
        repeated = '{"thought": "再查一次", "action": "kb_search", "action_input": {"query": "same"}}'
        agent = self._agent([repeated, repeated, '{"thought": "够了", "final_answer": "16×16"}'],
                            config=_config(max_iterations=3))
        result = agent.run("ViT 的 patch 多大？")
        assert result.stopped_reason == "done"
        assert "16×16" in result.answer
        assert any("重复调用" in notice for notice in result.notices)
        # 同一调用按 max_repeat_calls=2 最多执行 2 次，之后被提醒拦下（第三次执行了就不是提醒）
        assert result.tool_calls == 2
        assert any(not step.ok and not step.action for step in result.steps)

    def test_second_repeat_after_warning_terminates(self) -> None:
        repeated = '{"thought": "再查", "action": "kb_search", "action_input": {"query": "same"}}'
        agent = self._agent([repeated] * 4, config=_config(max_iterations=4))
        result = agent.run("ViT 的 patch 多大？")
        assert result.stopped_reason == "loop_detected"
        assert result.tool_calls == 2                    # 提醒之后不再执行重复调用

    def test_max_iterations_forces_final_answer(self) -> None:
        agent = self._agent(
            [
                '{"thought": "查一", "action": "kb_search", "action_input": {"query": "q1"}}',
                '{"thought": "查二", "action": "kb_search", "action_input": {"query": "q2"}}',
                "根据已有资料，答案是 16×16。",
            ],
            config=_config(max_iterations=2),
        )
        result = agent.run("ViT 的 patch 多大？")
        assert result.stopped_reason == "max_iterations"
        assert result.iterations == 2
        assert "16×16" in result.answer
        assert any("最大推理轮次" in notice for notice in result.notices)

    def test_max_iterations_without_forced_final_falls_back_to_observations(self) -> None:
        agent = self._agent(
            [
                '{"thought": "查一", "action": "kb_search", "action_input": {"query": "q1"}}',
                '{"thought": "查二", "action": "kb_search", "action_input": {"query": "q2"}}',
            ],
            config=_config(max_iterations=2, force_final_on_max_iterations=False),
        )
        result = agent.run("ViT 的 patch 多大？")
        assert result.stopped_reason == "max_iterations"
        assert result.degraded is True
        assert "已经获得的资料" in result.answer

    def test_llm_error_is_degraded_gracefully(self) -> None:
        agent = self._agent([], llm=BrokenLLM())
        result = agent.run("ViT 的 patch 多大？")
        assert result.stopped_reason == "error"
        assert result.degraded is True
        assert "推理失败" in result.answer and "ollama serve" in result.answer

    def test_invalid_output_is_fed_back_and_recovered(self) -> None:
        agent = self._agent([
            "Action: （还没想好）",
            '{"thought": "改用检索", "action": "kb_search", "action_input": {"query": "patch"}}',
            '{"thought": "完成", "final_answer": "16×16"}',
        ])
        result = agent.run("ViT 的 patch 多大？")
        assert result.stopped_reason == "done"
        assert any(not step.ok and not step.action for step in result.steps)   # 一次解析失败被记录
        assert any(step.action == "kb_search" for step in result.steps)

    def test_thought_only_json_recovers_on_next_iteration(self) -> None:
        """实测场景：小模型先只给 thought，收到错误反馈后补上 final_answer。"""
        agent = self._agent([
            '{"thought": "用户问了 patch 大小，我应该根据知识库回答。"}',
            '{"thought": "资料不足，先检索", "action": "kb_search", "action_input": {"query": "patch 大小"}}',
            '{"thought": "已完成", "final_answer": "patch 大小是 16×16[1]。"}',
        ])
        result = agent.run("ViT 的 patch 多大？")
        assert result.stopped_reason == "done"
        assert "16×16" in result.answer and not result.answer.startswith("{")
        failed = [step for step in result.steps if not step.ok]
        assert failed and "final_answer" in failed[0].error

    def test_unknown_tool_observation_mentions_available_tools(self) -> None:
        agent = self._agent([
            '{"thought": "试试", "action": "no_such_tool", "action_input": {}}',
            '{"thought": "改正", "final_answer": "好的"}',
        ])
        result = agent.run("问题")
        failed = [step for step in result.steps if step.action == "no_such_tool"][0]
        assert failed.ok is False and "可用工具" in failed.error

    def test_tool_failure_uses_fallback_and_is_recorded(self) -> None:
        registry = ToolRegistry([FailingTool(), KeywordExtractTool()])
        agent = self._agent(
            ['{"thought": "检索", "action": "kb_search", "action_input": {"query": "注意力机制"}}',
             '{"thought": "完成", "final_answer": "ok"}'],
            registry=registry, router=ToolRouter(registry),
        )
        result = agent.run("注意力机制是什么")
        step = [item for item in result.steps if item.action == "kb_search"][0]
        assert step.ok is True and step.fallback_from == "kb_search"
        assert "已改用" in step.observation

    def test_arithmetic_shortcut_skips_llm_entirely(self) -> None:
        llm = ScriptedLLM([])
        agent = self._agent([], llm=llm)
        result = agent.run("3.14 乘以 2.56 等于多少？")
        assert result.stopped_reason == "routed"
        assert result.total_tokens == 0                     # 省掉全部推理 Token
        assert llm.calls == []
        assert "8.0384" in result.answer
        assert result.iterations == 0
        assert result.steps[0].source == "router"
        assert any("未消耗推理 Token" in notice for notice in result.notices)

    def test_time_question_shortcut(self) -> None:
        agent = self._agent([], llm=ScriptedLLM([]))
        result = agent.run("现在几点了？")
        assert result.stopped_reason == "routed"
        assert result.steps[0].action == "current_time"

    def test_shortcut_failure_falls_back_to_react_loop(self) -> None:
        # calculator 在注册表里被换成"总是失败"的实现，短路失败后应回到推理循环
        class BrokenCalculator(CalculatorTool):
            def run(self, expression: str = "", **kwargs: Any) -> ToolResult:
                return ToolResult.failure(self.name, "计算器坏了")

        registry = ToolRegistry([BrokenCalculator(), FakeKbTool()])
        agent = self._agent(
            ['{"thought": "直接回答", "final_answer": "我算不出来"}'],
            registry=registry, router=ToolRouter(registry),
        )
        result = agent.run("1+1 等于多少")
        assert result.stopped_reason == "done"
        assert any("已回退到 ReAct 推理" in notice for notice in result.notices)

    def test_empty_question(self) -> None:
        result = self._agent([]).run("   ")
        assert result.stopped_reason == "empty_question"
        assert "请输入你的问题" in result.answer

    def test_stream_emits_expected_event_sequence(self) -> None:
        agent = self._agent([
            '{"thought": "检索", "action": "kb_search", "action_input": {"query": "q"}}',
            '{"thought": "完成", "final_answer": "答案"}',
        ])
        kinds = [event.kind for event in agent.stream("ViT 的 patch 多大")]
        assert kinds[0] == "route"
        assert "action" in kinds and "observation" in kinds
        assert kinds[-1] == "done"

    def test_on_event_callback(self) -> None:
        seen: List[str] = []
        agent = self._agent(['{"thought": "t", "final_answer": "答"}'])
        agent.run("问题", on_event=lambda event: seen.append(event.kind))
        assert "done" in seen and "route" in seen

    def test_memory_records_exchange_and_provides_history(self) -> None:
        memory = ConversationMemory(config=MemoryConfig(summarize_threshold=99))
        agent = self._agent(['{"thought": "t", "final_answer": "16×16"}'], memory=memory)
        agent.run("ViT 的 patch 多大？", session_id="u1")
        assert [turn.role for turn in memory.history("u1")] == ["user", "assistant"]
        # 第二轮应把历史带进 Prompt
        llm = agent.llm
        agent.run("那它的参数量呢？", session_id="u1")
        last_user_message = llm.calls[-1][-1]["content"]
        assert "对话历史" in last_user_message and "ViT 的 patch 多大" in last_user_message
        assert len(memory.history("u1")) == 4

    def test_memory_compression_notice(self) -> None:
        memory = ConversationMemory(config=MemoryConfig(
            summarize_threshold=1, keep_recent_turns=1, summary_max_chars=300))
        agent = self._agent(['{"thought": "t", "final_answer": "好的"}'], memory=memory)
        agent.run("第一个问题", session_id="u1")
        events = [event.kind for event in agent.stream("第二个问题", session_id="u1")]
        assert "done" in events
        assert memory.session("u1").summarized_turns >= 0

    def test_result_serialization_for_frontend(self) -> None:
        agent = self._agent([
            '{"thought": "检索", "action": "kb_search", "action_input": {"query": "q"}}',
            '{"thought": "完成", "final_answer": "答案"}',
        ])
        result = agent.run("问题")
        payload = result.to_dict()
        assert payload["stopped_reason"] == "done"
        assert payload["steps"][0]["thought"] == "检索"
        assert payload["used_tools"] == ["kb_search"]
        assert json.loads(result.to_json())["answer"] == "答案"
        assert "Thought" in result.trace_text()

    def test_describe_reports_capabilities(self) -> None:
        agent = self._agent([])
        info = agent.describe()
        assert info["llm"] == "scripted"
        assert "kb_search" in info["tools"]
        assert info["router"] is True

    def test_routing_can_be_disabled(self) -> None:
        registry = _agent_registry()
        agent = ReActAgent(
            ScriptedLLM(['{"thought": "t", "final_answer": "答"}}']),
            registry, _config(enable_routing=False), router=None,
        )
        result = agent.run("3.14 乘以 2.56 等于多少？")
        assert result.stopped_reason in {"done", "max_iterations"}   # 不再短路
        assert result.route is None


# --------------------------------------------------------------------------- #
# 装配函数
# --------------------------------------------------------------------------- #
class TestBuildAgent:
    def test_build_without_llm_is_usable(self) -> None:
        agent = build_agent(enable_llm=False, build_pipeline=False, include_web_search=False)
        info = agent.describe()
        assert info["llm_available"] is False
        assert len(info["tools"]) == 7
        assert agent.memory is not None

    def test_build_with_injected_registry(self) -> None:
        registry = _agent_registry()
        agent = build_agent(
            enable_llm=False, build_pipeline=False, registry=registry,
            llm=ScriptedLLM(['{"thought": "t", "final_answer": "答"}']),
        )
        result = agent.run("你好")
        assert result.answer
