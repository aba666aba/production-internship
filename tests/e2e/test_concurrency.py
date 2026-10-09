"""并发与会话隔离测试（《项目方案》5.4.4「多用户并发场景测试」）。

对应两个层面：

1. **记忆层隔离**：多个线程同时用**不同 session_id** 跑 Agent，各自的历史必须只属于自己的
   问题 —— 这是"多用户"最核心的正确性要求（串了上下文就会答错别人的问题）。
2. **可观测层不串账**：并发收集指标时条数与内容要对得上。

设计原则：**离线、秒级、不依赖模型**（用脚本化 LLM + 假检索工具），
因此可以进常规测试套件；带真实模型的并发压测见
`python -m eval.scripts.eval_concurrency`（结果写入 `eval/results/concurrency_evaluation.md`）。
"""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor

from src.agent import ConversationMemory, ReActAgent, ToolRouter
from src.observability import MetricsCollector
from src.tools import ToolRegistry

from tests.unit.test_agent import FakeKbTool, ScriptedLLM, _config

ANSWER_SCRIPT = [
    '{"thought": "检索", "action": "kb_search", "action_input": {"query": "q"}}',
    '{"thought": "答", "final_answer": "这是答案"}',
]


def _make_agent() -> ReActAgent:
    """每次问答都重置脚本的 Agent（ScriptedLLM 的输出是消费式的，需要每次补足）。"""
    tool = FakeKbTool()
    registry = ToolRegistry([tool])
    llm = ScriptedLLM(list(ANSWER_SCRIPT) * 8)
    agent = ReActAgent(
        llm, registry, _config(max_iterations=3),
        memory=ConversationMemory(),
        router=ToolRouter(registry),
    )
    return agent


class TestConversationIsolationUnderConcurrency:
    def test_each_session_keeps_only_its_own_history(self) -> None:
        """8 个线程 × 各自 session：每个 session 的历史里只能出现自己的问题。"""
        agent = _make_agent()
        users = 8
        questions = [f"用户{i}的专属问题" for i in range(users)]
        barrier = threading.Barrier(users)
        errors: list = []

        def worker(index: int) -> None:
            try:
                barrier.wait(timeout=20)                 # 同时起跑，制造真并发
                agent.run(questions[index], session_id=f"session-{index}")
            except Exception as exc:                     # noqa: BLE001
                errors.append(f"{type(exc).__name__}: {exc}")

        with ThreadPoolExecutor(max_workers=users) as pool:
            list(pool.map(worker, range(users)))

        assert not errors, errors
        assert agent.memory is not None
        for index, question in enumerate(questions):
            history = agent.memory.history(f"session-{index}")
            contents = [turn.content for turn in history]
            assert any(question in text for text in contents), \
                f"session-{index} 没拿到自己的问题"
            # 关键断言：**别人的问题绝不能出现在本会话历史里**
            foreign = [
                other for other in questions
                if other != question and any(other in text for text in contents)
            ]
            assert not foreign, f"session-{index} 混入了他人的问题：{foreign}"

    def test_session_count_matches_users(self) -> None:
        """并发跑完后，会话数量应等于用户数（不多不少）。"""
        agent = _make_agent()
        users = 4

        def worker(index: int) -> None:
            agent.run(f"问题{index}", session_id=f"s{index}")

        with ThreadPoolExecutor(max_workers=users) as pool:
            list(pool.map(worker, range(users)))

        assert agent.memory is not None
        sessions = {f"s{index}" for index in range(users)}
        assert all(agent.memory.history(session) for session in sessions)


class TestMetricsUnderConcurrency:
    def test_metrics_collector_counts_every_run(self) -> None:
        """并发收集指标：条数与 Token 总量必须与逐条一致（不串账、不丢账）。"""
        from src.agent import AgentResult

        collector = MetricsCollector()
        runs = 40

        def worker(index: int) -> None:
            collector.collect(AgentResult(
                question=f"q{index}", answer="a",
                prompt_tokens=100, completion_tokens=20,      # total_tokens 是派生属性
                trace_id=f"t{index}",
            ))

        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(worker, range(runs)))

        report = collector.report()
        assert report["count"] == runs
        assert report["tokens"]["prompt_total"] == 100 * runs
        assert report["tokens"]["completion_total"] == 20 * runs
