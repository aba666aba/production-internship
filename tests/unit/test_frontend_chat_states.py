"""前端对话组件的行为测试：四种"边界状态"必须都有可见反馈。

用假的 Streamlit 占位对象直接调 :func:`stream_agent`，不启动 Streamlit 运行时，
因此速度快、可断言到每一次 ``markdown/error/warning/info`` 调用。

覆盖的实测问题（用户反馈「右侧能看到思考，但中间没有回答」）：
1. 探索阶段结束后、最终答案还在生成时 → 中栏必须有「正在生成」提示，不能空白；
2. 事件流结束却没给最终结果 → 必须给出明确说明；
3. 最终结果里答案是空的（例如死循环/降级时被清空）→ 必须给出停止原因，不能静默不画；
4. 正常路径 → 答案 + 引用照旧渲染。
"""

from __future__ import annotations

import importlib.util

import pytest

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("streamlit") is None,
    reason="未安装 streamlit（前端依赖），跳过前端组件行为测试",
)

from src.agent import AgentEvent, AgentResult, AgentStep  # noqa: E402
from src.frontend.components.chat import stream_agent  # noqa: E402


class FakeSlot:
    """模拟 st.empty()：记录所有渲染调用。"""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []

    def markdown(self, text: str = "", **_: object) -> None:
        self.calls.append(("markdown", text))

    def info(self, text: str = "", **_: object) -> None:
        self.calls.append(("info", text))

    def warning(self, text: str = "", **_: object) -> None:
        self.calls.append(("warning", text))

    def error(self, text: str = "", **_: object) -> None:
        self.calls.append(("error", text))

    def texts(self) -> str:
        return "\n".join(text for _, text in self.calls)

    def kinds(self) -> list[str]:
        return [kind for kind, _ in self.calls]


class FakeAgent:
    """只实现 stream()：按脚本吐事件。"""

    def __init__(self, events) -> None:
        self._events = events

    def stream(self, question: str, session_id: str = ""):
        yield from self._events


def _step(index: int = 1, observation: str = "检索到 5 个相关片段") -> AgentStep:
    return AgentStep(index=index, thought="需要检索知识库", action="kb_search",
                     action_input={"query": "q"}, observation=observation, ok=True)


def _events_without_done(*, with_steps: bool = True):
    events = [AgentEvent(kind="route", text="路由", data={"tool": "kb_search"})]
    if with_steps:
        step = _step()
        events += [
            AgentEvent(kind="thought", text=step.thought, step=step),
            AgentEvent(kind="action", text="调用工具", data=step.to_dict()),
            AgentEvent(kind="observation", text=step.observation, step=step),
        ]
    return events


def _result(answer: str, **overrides) -> AgentResult:
    base = dict(question="q", answer=answer, trace_id="t1", stopped_reason="done",
                iterations=2, steps=[_step()], llm="scripted")
    base.update(overrides)
    return AgentResult(**base)


class TestStreamAgentVisibleStates:
    def test_done_with_answer_renders_answer_and_citations(self, monkeypatch) -> None:
        import src.frontend.components.chat as chat_module

        monkeypatch.setattr(chat_module, "_ANIMATE_CHARS", 0)
        result = _result("这是答案 [1]。", citations=[{"index": 1, "label": "a.pdf 第 3 页"}])
        slot = FakeSlot()
        returned = stream_agent(
            FakeAgent(_events_without_done() + [AgentEvent(kind="done", text=result.answer, result=result)]),
            "q", "s1", answer_slot=slot,
        )
        assert returned is result
        assert "这是答案" in slot.texts()
        assert "参考文献" in slot.texts()

    def test_empty_answer_warns_instead_of_rendering_nothing(self, monkeypatch) -> None:
        """空答案必须给出可见警告（含停止原因），否则中栏就是永久空白。"""
        import src.frontend.components.chat as chat_module

        monkeypatch.setattr(chat_module, "_ANIMATE_CHARS", 0)
        result = _result("", stopped_reason="loop_detected", iterations=3,
                         notices=["检测到重复调用，已强制终止"])
        slot = FakeSlot()
        stream_agent(
            FakeAgent(_events_without_done() + [AgentEvent(kind="done", text="", result=result)]),
            "q", "s1", answer_slot=slot,
        )
        assert "warning" in slot.kinds()
        text = slot.texts()
        assert "没有得到答案" in text
        assert "loop_detected" in text                      # 停止原因可见
        assert "重复调用" in text                            # 附带提示可见

    def test_stream_without_done_explains_itself(self) -> None:
        """事件流结束却没有 done 事件 → 必须说明，而不是留下空白气泡。"""
        slot = FakeSlot()
        returned = stream_agent(FakeAgent(_events_without_done()), "q", "s1", answer_slot=slot)
        assert returned is None
        assert "warning" in slot.kinds()
        assert "未收到最终答案事件" in slot.texts()

    def test_stream_without_any_event_explains_itself(self) -> None:
        slot = FakeSlot()
        stream_agent(FakeAgent(_events_without_done(with_steps=False)), "q", "s1", answer_slot=slot)
        assert "Agent 没有返回任何内容" in slot.texts()

    def test_progress_hint_shown_while_generating(self) -> None:
        """有轨迹但答案还没来 → 中栏提示"正在生成最終答案"，避免看起来卡死。"""
        slot = FakeSlot()
        stream_agent(FakeAgent(_events_without_done()), "q", "s1", answer_slot=slot)
        assert "正在生成最终答案" in slot.texts()

    def test_stream_exception_is_surfaced(self) -> None:
        class BoomAgent:
            def stream(self, question: str, session_id: str = ""):
                yield AgentEvent(kind="route", text="路由", data={})
                raise RuntimeError("模型连接中断")

        slot = FakeSlot()
        returned = stream_agent(BoomAgent(), "q", "s1", answer_slot=slot)
        assert returned is None
        assert "error" in slot.kinds()
        assert "模型连接中断" in slot.texts()
