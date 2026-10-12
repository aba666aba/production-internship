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
from src.agent.react_loop import _looks_like_complete_answer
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


class CompleteAnswerKbTool(BaseTool):
    """模拟真实的 ``kb_search`` answer 模式：Observation 本身就是带引用的完整答案。"""

    name = "kb_search"
    description = "返回完整答案的检索工具"
    parameters = {
        "type": "object",
        "properties": {"query": {"type": "string"}},
        "required": ["query"],
    }
    primary_parameter = "query"

    COMPLETE = (
        "卷积神经网络的结构特性包括：\n\n"
        "1. 局部连接 [1][3]\n2. 权重共享 [1][3]\n3. 汇聚 [1][3]\n\n"
        "引用来源：\n[1] 教材 第 120 页\n[3] chap5 第 3 页"
    )

    def __init__(self) -> None:
        self.calls = 0

    def run(self, query: str = "", **kwargs: Any) -> ToolResult:
        self.calls += 1
        return ToolResult(ok=True, content=self.COMPLETE)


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
    #: 测试用的论文名片段（对象约束词表）：显式注入，避免依赖本机 data/raw 是否存在
    PAPER_TERMS = ("小麦三种叶部病害检测", "Pipe", "YOLO", "仿形采茶机设计与")

    @pytest.fixture()
    def router(self) -> ToolRouter:
        return ToolRouter(_router_registry(), paper_terms=self.PAPER_TERMS)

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

    def test_metadata_question_with_object(self, router: ToolRouter) -> None:
        """问"某篇论文本身"的首页标注信息（标题 / DOI / 期刊名）→ 元信息工具。"""
        assert router.route("这篇论文的 DOI 是多少").tool == "paper_meta"
        assert router.route("这篇论文的标题是什么").tool == "paper_meta"

    def test_metadata_requires_a_concrete_paper_object(self, router: ToolRouter) -> None:
        """对象约束（BC-D01）：元信息工具只在"问某篇论文本身"时成立。

        `paper_meta` 是**按论文名查元数据**的工具，两类问题都不该给它：
        - 「作者是谁」这类没有对象的问题 —— 无法定位是哪一篇；
        - 「小麦三种叶部病害检测这篇论文的作者是谁」这类**答案在正文里**的问题 ——
          硬判元信息会把本该走检索的问题抢走（当前语料 58 题里唯一被判错的一条就是它）。
        """
        for question in ("作者是谁", "这篇论文的作者是谁", "第一作者是谁？",
                         "小麦三种叶部病害检测这篇论文的作者是谁，发表在什么期刊？"):
            decision = router.route(question)
            assert decision.tool == "kb_search", question
            assert decision.question_type != "metadata"

    def test_comparison_question(self, router: ToolRouter) -> None:
        assert router.route("对比 attention 和 diffusion 两种方法").tool == "paper_compare"

    def test_comparison_requires_two_sides(self, router: ToolRouter) -> None:
        """对比工具也要求"两侧对象"信号，否则可能是"某方法有什么优势"这类检索题。"""
        decision = router.route("番茄目标识别中，单阶段方法相对双阶段方法有什么优势？")
        assert decision.tool == "kb_search"
        assert decision.question_type != "comparison"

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

    def test_domain_definition_questions_route_to_kb_search(self, router: ToolRouter) -> None:
        """「什么是神经网络」这类**领域概念**问题必须走检索，不能交给模型凭记忆直接答。

        实测踩坑：旧规则把「什么是 …」一律判为 general（confidence 0.62、不推荐任何工具），
        于是模型自己乱挑工具 —— 它挑了 current_time 并重复调用，被死循环保护终止，
        用户只拿到一句"未能形成完整回答"，而知识库里其实有现成定义。
        """
        for question in (
            "什么是神经网络",
            "解释一下注意力机制",
            "什么是 Transformer",
            "什么是感受野",
            "什么叫反向传播",
        ):
            decision = router.route(question)
            assert decision.tool == "kb_search", question
            assert decision.question_type == "domain_definition", question
            assert decision.shortcut is False, question      # 检索类不短路，仍需 ReAct 综合

    def test_general_concept_without_domain_terms_stays_direct(self, router: ToolRouter) -> None:
        """非语料领域的概念问题不该被硬拉去检索（判为 general、不推荐工具）。"""
        decision = router.route("什么是咖啡因")
        assert decision.tool == ""
        assert decision.question_type == "general"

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
        # 不需要工具的意图：提示必须明确"不用工具、直接作答"。
        # （措辞从软提示"可由你直接回答"改为硬约束，原因见 test_tool_free_intent.py：
        #   软措辞挡不住小模型拿上一轮的查询词去检索，把论文内容当成对寒暄的回答。）
        assert "不需要任何工具" in direct
        assert "final_answer" in direct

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
class TestLoopFallbackKeepsRealAnswer:
    """死循环保护触发时，**已到手的完整答案不能被丢掉**。

    实测踩坑：`kb_search` 在 answer 模式下会直接返回带引用的完整答案，模型随后又重复
    调用一次同一工具触发 loop_detected，旧实现把好答案整个丢弃，用户只看到
    "未能形成完整回答" —— 而正确答案就在 Observation 里。
    """

    def test_helper_recognises_complete_answer(self) -> None:
        assert _looks_like_complete_answer(CompleteAnswerKbTool.COMPLETE) is True
        assert _looks_like_complete_answer("太短") is False
        assert _looks_like_complete_answer("（未能形成完整回答：x）") is False
        assert _looks_like_complete_answer("[失败] 索引不存在") is False
        # context 模式的"检索到 N 个片段"是素材清单，不是答案
        raw_hits = "检索到 5 个相关片段（query=x）：" + "[1] 教材 第 120 页（score=0.99）" * 5
        assert _looks_like_complete_answer(raw_hits) is False

    def _looping_agent(self, max_repeat_calls: int = 2):
        """模型连续重复同一工具调用（直到死循环保护触发）。"""
        repeated = json.dumps({
            "thought": "再确认一次",
            "action": "kb_search",
            "action_input": {"query": "卷积神经网络 结构特性"},
        })
        llm = ScriptedLLM([repeated] * 6)
        tool = CompleteAnswerKbTool()
        agent = ReActAgent(
            llm,
            ToolRegistry([tool]),
            _config(max_iterations=5, max_repeat_calls=max_repeat_calls),
            router=ToolRouter(ToolRegistry([tool])),
        )
        return agent, tool

    def test_loop_detected_但仍返回检索到的完整答案(self) -> None:
        agent, tool = self._looping_agent()
        result = agent.run("卷积神经网络有哪些结构上的特性？")

        assert result.stopped_reason == "loop_detected"
        assert tool.calls >= 2                             # 确实发生了重复调用
        # 关键断言：答案不是兜底文案，而是检索链路给出的完整答案
        assert "未能形成完整回答" not in result.answer
        assert "局部连接" in result.answer and "权重共享" in result.answer
        assert "引用来源" in result.answer
        assert "死循环保护中断" in result.answer            # 同时如实说明发生了什么
        assert result.degraded is True

    def test_没有完整答案时仍走汇总兜底(self) -> None:
        """工具只返回碎片（非完整答案）时，必须保留原来的"汇总观察 + 说明"行为。"""
        repeated = json.dumps({
            "thought": "再看一眼",
            "action": "kb_search",
            "action_input": {"query": "x"},
        })
        fake = FakeKbTool()                                # 返回一行片段，不是完整答案
        agent = ReActAgent(
            ScriptedLLM([repeated] * 6),
            ToolRegistry([fake]),
            _config(max_iterations=5, max_repeat_calls=2),
            router=ToolRouter(ToolRegistry([fake])),
        )
        result = agent.run("ViT 用了多大的 patch？")
        assert result.stopped_reason == "loop_detected"
        assert "未能形成完整回答" in result.answer
        assert "以下是已经获得的资料" in result.answer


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
        """反复重复同一调用时必须在有限轮次内停止，并如实说明原因。

        终止原因可能是 `loop_detected`（重复被拦下后立即终止）或 `max_iterations`
        （一轮提醒 + 一轮硬性提示之后仍不收敛，被轮次上限兜住）—— 两者都算正确处理，
        断言重点是：**有提醒、有可见答案、不会无限重试**。
        """
        repeated = '{"thought": "再查一次", "action": "kb_search", "action_input": {"query": "same"}}'
        agent = self._agent([repeated, repeated, repeated, repeated])
        result = agent.run("ViT 的 patch 多大？")
        assert result.stopped_reason in {"loop_detected", "max_iterations"}
        assert result.degraded is True
        assert any("重复调用" in notice for notice in result.notices)
        assert result.iterations <= 3
        assert result.answer.strip()                        # 有可见答复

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

    def test_low_relevance_answer_shows_disclaimer(self) -> None:
        """检索不对口（相关度低于阈值）时，答案前面必须有明确的"未找到依据"说明。

        真实场景：问「这篇论文的局限性是什么？」，检索只能命中"校报模板"里的
        摘要格式要求，1.5B 却把它续写成"这篇论文的局限性包括：题名要准确…"。
        引擎层必须把结论前置，用户才知道这条答案不可当结论。
        """
        class LowRelevanceKbTool(FakeKbTool):
            """模拟真实 kb_search：低相关时在 metadata 里打标记（含阈值）。"""

            def run(self, query: str = "", session_id: str = "", **kwargs: Any) -> ToolResult:
                result = super().run(query=query, session_id=session_id, **kwargs)
                result.metadata["low_relevance"] = True
                result.metadata["low_relevance_threshold"] = 0.95
                result.metadata["low_relevance_hint"] = {"top_score": 0.9, "threshold": 0.95}
                return result

        registry = ToolRegistry([LowRelevanceKbTool()])
        agent = self._agent(
            ['{"thought": "检索", "action": "kb_search", "action_input": {"query": "局限性"}}',
             '{"thought": "完成", "final_answer": "这篇论文的局限性在于题名与摘要的撰写要求。"}'],
            registry=registry, router=ToolRouter(registry),
        )
        result = agent.run("这篇论文的局限性是什么？")
        assert "本地知识库中未找到" in result.answer
        assert "请勿作为结论使用" in result.answer
        assert any("不对口" in notice for notice in result.notices)
        assert result.degraded is True

    def test_high_relevance_answer_has_no_disclaimer(self) -> None:
        """检索对口时不得加免责声明（避免把正常答案也标成"没有依据"）。"""
        class StrongKbTool(FakeKbTool):
            def run(self, query: str = "", session_id: str = "", **kwargs: Any) -> ToolResult:
                result = super().run(query=query, session_id=session_id, **kwargs)
                result.metadata["top_score"] = 0.997
                for item in result.metadata.get("citations", []):
                    item["score"] = 0.997
                return result

        registry = ToolRegistry([StrongKbTool()])
        agent = self._agent(
            ['{"thought": "检索", "action": "kb_search", "action_input": {"query": "q"}}',
             '{"thought": "完成", "final_answer": "这是基于检索的回答。[1]"}'],
            registry=registry, router=ToolRouter(registry),
        )
        result = agent.run("ViT 用了多大的 patch？")
        assert "本地知识库中未找到" not in result.answer
        assert result.answer.startswith("这是基于检索的回答")

    # ------------------------------------------------------------------ #
    # 工具调用预算：换着关键词反复检索也要能收尾
    # ------------------------------------------------------------------ #
    def test_tool_call_budget_stops_endless_reformulation(self) -> None:
        """模型不断换查询词重试检索（参数各不相同，重复调用防护拦不住）。

        真实 trace：问「局限性」这类宽泛问题，模型 query 从「局限性」换成
        「局限性综述」再来一遍，把轮次耗光，用户什么都拿不到。
        预算耗尽后必须停止检索并给出答案。
        """
        outputs = [
            '{"thought": "先查", "action": "kb_search", "action_input": {"query": "局限性"}}',
            '{"thought": "再查", "action": "kb_search", "action_input": {"query": "局限性综述"}}',
            '{"thought": "继续", "action": "kb_search", "action_input": {"query": "模型局限"}}',
            '{"thought": "还查", "action": "kb_search", "action_input": {"query": "方法局限"}}',
            # 预算用尽后这一轮被要求直接作答：
            '{"thought": "信息不足", "final_answer": "现有资料未给出该问题的直接结论。"}',
        ]
        agent = self._agent(outputs, config=_config(max_iterations=6, max_tool_calls=3))
        result = agent.run("这篇论文的局限性是什么？")

        assert result.stopped_reason in {"max_tool_calls", "done"}
        assert result.tool_calls <= 3                       # 不会无限换词重试
        assert result.answer.strip()                        # 一定有可见答案
        assert any("工具调用已达上限" in notice for notice in result.notices)

    def test_force_finalize_instruction_is_injected(self) -> None:
        """预算耗尽/重复调用被警告后，下一轮的 Prompt 必须带硬性收尾要求。"""
        agent = self._agent([], config=_config(max_tool_calls=0))
        steps = [AgentStep(index=1, action="kb_search", observation="检索到 5 个片段", ok=True)]
        messages = agent._build_messages("问题", steps, [], None, 2, force_finalize=True)
        joined = messages[0]["content"] + messages[1]["content"]
        assert "禁止调用任何工具" in joined
        assert "final_answer" in joined

    def test_hard_finalize_after_repeat_stops_immediately(self) -> None:
        """重复调用被提醒后：下一轮带"禁止调用工具"的硬性提示；若还敢重复，立刻终止。

        这条链路保证两件事：
        1. 模型一定拿到过一次**硬性收尾**提示（不是只有一句软提醒）；
        2. 它若连硬性提示都不听，就不再白烧轮次 —— 直接终止并汇总已有资料。
        """
        repeated = '{"thought": "再查", "action": "kb_search", "action_input": {"query": "same"}}'
        agent = self._agent(
            [repeated] * 6,
            config=_config(max_iterations=8, max_repeat_calls=2),
        )
        result = agent.run("ViT 的 patch 多大？")

        assert result.stopped_reason == "loop_detected"
        assert result.degraded is True
        assert result.answer.strip()                       # 仍然给出可见答复（含已有资料）
        # 硬性收尾提示确实下发过
        forced = [call for call in agent.llm.calls if "禁止调用任何工具" in call[0]["content"]]
        assert forced, "提醒之后必须下发硬性收尾提示"
        # 只多花一轮就终止（不再重复"提醒→重复"的空转）
        assert result.iterations <= 4

    def test_model_answers_after_hard_finalize(self) -> None:
        """硬性提示后模型确实作答 → 正常以 done 结束（这是期望路径）。"""
        repeated = '{"thought": "再查", "action": "kb_search", "action_input": {"query": "same"}}'
        agent = self._agent(
            [repeated, repeated, repeated,
             '{"thought": "照做", "final_answer": "基于已有资料：这是目前能得到的最佳回答。"}'],
            config=_config(max_iterations=8, max_repeat_calls=2),
        )
        result = agent.run("ViT 的 patch 多大？")
        assert result.stopped_reason == "done"
        assert "最佳回答" in result.answer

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
        # 注意：这个假工具的相关度是 0.9（低于"对口"阈值），因此答案前面会被加上
        # "本地知识库中未找到直接依据"的免责说明 —— 那是引擎层的兜底行为，属预期。
        assert json.loads(result.to_json())["answer"].endswith("答案")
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


class TestParallelBudget:
    """并行执行器：整批工具**共享**一个等待预算（修复前的实现是各自等一份）。"""

    def test_total_wait_is_bounded_by_one_budget(self) -> None:
        """三个慢工具并行，总等待不应达到 N×budget（应接近 1×budget）。"""
        import time as _time

        from src.agent.executor import ToolExecutor
        from src.tools.base import BaseTool, ToolRegistry, ToolResult

        class SlowTool(BaseTool):
            name = "slow_tool"
            description = "慢工具（用于验证等待预算）"

            def run(self, **kwargs):                       # type: ignore[override]
                _time.sleep(1.0)
                return ToolResult.success("slow_tool", "完成")

        registry = ToolRegistry()
        registry.register(SlowTool())
        executor = ToolExecutor(registry, config=_config(tool_timeout=5, max_parallel=3))
        executor._call_wait_budget = lambda: 0.6          # type: ignore[assignment]

        calls = [ToolCall(action="slow_tool", action_input={}) for _ in range(3)]
        started = _time.perf_counter()
        executor._execute_parallel(calls, context=None, guard=None)
        elapsed = _time.perf_counter() - started
        # 三个线程各睡 1s；若共享预算，整体应在预算量级（<2s）；旧实现会 >2s
        assert elapsed < 2.0, f"等待时间过长（{elapsed:.2f}s），预算可能没有共享"
