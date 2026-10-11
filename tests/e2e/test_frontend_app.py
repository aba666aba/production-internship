"""前端集成测试：Streamlit 应用可无头启动并跑通一次问答。

用 Streamlit 官方的 ``AppTest`` 直接执行 ``src/frontend/app.py``，
不启服务器、不需要浏览器。它覆盖的是**纯函数单测覆盖不到的那一半**：

- 页面能否渲染出三栏（文档管理 / 会话 + 对话 / 轨迹树）；
- 点下「发送」后，事件流能否被消费、轨迹树能否更新、答案与引用能否落屏。

为什么要做这一层：模块四出过一次「界面能打开、但知识库检索其实全程失败」
的问题 —— 纯函数测试全绿，用户却拿不到答案。这里用一个**脚本化 Agent**
（不接真实模型与索引）走完整链路，把这类"界面可用性"回归钉死。
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

import src.agent as agent_module

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("streamlit") is None,
    reason="未安装 streamlit（requirements.txt 中为前端依赖），跳过前端集成测试",
)

# AppTest.from_file 的相对路径是相对**调用方文件**解析的，这里直接用绝对路径
#: 前端入口在**代码仓库**里（`code/src/frontend/app.py`），而仓库可能位于包根下
#: 的 `code/`，也可能在包内子目录（如 `新建文件夹/code/`）——由共享定位器解析。
from paths import code_root  # noqa: E402

_APP_ROOT = code_root(Path(__file__).resolve().parent)
if _APP_ROOT is None:
    raise RuntimeError("找不到含 src/ 的代码仓库根，无法定位前端入口 app.py")
APP_PATH = str(_APP_ROOT / "src" / "frontend" / "app.py")
QUESTION = "ViT 用了多大的 patch？"
ANSWER = "ViT 使用 16×16 的 patch，并在 ImageNet-21k 上预训练。[1]"
TRACE_ID = "trace-frontend-smoke"


def _scripted_stream():
    """返回一个 ``agent.stream()`` 替身：离线、确定性、秒级完成。"""
    from src.agent import AgentEvent, AgentResult, AgentStep

    step = AgentStep(
        index=1,
        thought="需要检索知识库",
        action="kb_search",
        action_input={"query": "ViT patch"},
        observation="ViT 使用 16×16 的 patch，在 ImageNet-21k 上预训练。",
        ok=True,
        elapsed_ms=12.5,
    )
    route = {"question_type": "事实性", "tool": "kb_search", "confidence": 0.9}
    result = AgentResult(
        question=QUESTION,
        answer=ANSWER,
        trace_id=TRACE_ID,
        prompt_tokens=120,
        completion_tokens=30,
        elapsed_ms=456.0,
        stopped_reason="done",
        tool_calls=1,
        tool_failures=0,
        iterations=1,
        llm="scripted",
        steps=[step],
        citations=[{"index": 1, "label": "attention.pdf 第 3 页", "snippet": "16×16 patch"}],
        route=route,
    )

    def fake_stream(question, session_id=""):
        yield AgentEvent(kind="route", text="路由到 kb_search", data=route)
        yield AgentEvent(kind="thought", text=step.thought, step=step)
        yield AgentEvent(kind="action", text="调用工具 kb_search", data=step.to_dict())
        yield AgentEvent(kind="observation", text=step.observation, step=step)
        yield AgentEvent(kind="done", text=result.answer, result=result)

    return fake_stream


def _app_test(monkeypatch):
    """把 Agent 的装配换成脚本化实现，并关掉打字机动画。

    关键：必须 patch **``src.agent.build_agent``**，而不是 ``src.frontend.app.get_agent``。
    ``AppTest`` 会在自己的执行上下文里重新执行 app 脚本，且 ``get_agent`` 被
    ``@st.cache_resource`` 包装过 —— 从外部替换被包装后的引用不会生效
    （实测踩过：替换后界面仍走真实 Agent，测试假绿）。
    """
    into_stream = _scripted_stream()

    real_build = agent_module.build_agent

    def fake_build(*args, **kwargs):
        agent = real_build(*args, **kwargs)     # 真实装配：工具/记忆都是真的

        def stream(question, session_id=""):
            # 与真实 agent.stream() 对齐的一点：把本轮问答写进记忆。
            # 为什么必须写：中栏历史以**记忆**为唯一来源渲染（render_history），
            # 而流式结束后会 rerun 一次（用于刷新右栏轨迹面板），此时 chat_input 的值
            # 已被消费、不会再走提交分支 —— 记忆里没有这一轮，中栏就会空白（实测踩过）。
            if agent.memory is not None:
                agent.memory.add_question(session_id, question, trace_id=TRACE_ID)
                agent.memory.add_answer(session_id, ANSWER, trace_id=TRACE_ID,
                                        stopped_reason="done")
            yield from into_stream(question, session_id)

        agent.stream = stream                # 事件流换成预置脚本（记忆照写）
        return agent

    monkeypatch.setattr(agent_module, "build_agent", fake_build)

    # 打字机动画会 `time.sleep` 每字 4ms，测试里关掉以保证秒级完成
    import src.frontend.components.chat as chat_module

    monkeypatch.setattr(chat_module, "_ANIMATE_CHARS", 0)

    from streamlit.testing.v1 import AppTest

    return AppTest.from_file(APP_PATH, default_timeout=180)


def _all_text(at) -> str:
    parts = []
    for collection in (at.markdown, at.caption, at.warning, at.error, at.info):
        for element in collection:
            parts.append(str(getattr(element, "value", "")))
    return "\n".join(parts)


class TestFrontendApp:
    def test_layout_renders_without_exception(self, monkeypatch):
        at = _app_test(monkeypatch)
        at.run()

        assert list(at.exception) == []
        # 三栏的关键控件：文档上传、会话选择、健康状态
        assert len(at.file_uploader) == 1
        assert len(at.selectbox) >= 1
        assert any("文档管理" in c.value for c in at.subheader)
        assert any("系统状态" in c.value for c in at.subheader)
        assert "总体状态" in _all_text(at)

    def test_chat_turn_updates_trace_and_answer(self, monkeypatch):
        at = _app_test(monkeypatch)
        at.run()

        at.chat_input[0].set_value(QUESTION)
        at.run()

        assert list(at.exception) == []
        assert list(at.error) == []

        text = _all_text(at)
        # 用户消息 + 答案 + 引用都落了屏
        assert QUESTION in text
        assert "16×16" in text
        assert "参考文献" in text
        # 右栏轨迹树：路由 + Thought/Action/Observation 都渲染出来了
        assert "路由" in text
        assert "Thought" in text
        assert "kb_search" in text
        assert "Observation" in text
        # 「本次结果指标」面板放在 st.expander 里，AppTest 不暴露 expander 子树，
        # 因此这里改为断言喂给它的数据（见下一个用例对指标的完整断言）
        assert at.session_state["last_trace"]["total_tokens"] == 150

    def test_trace_recorder_and_metrics_receive_the_run(self, monkeypatch):
        """一次问答结束后，轨迹与指标必须真正被记录（可观测层的接线验证）。"""
        at = _app_test(monkeypatch)
        at.run()
        at.chat_input[0].set_value(QUESTION)
        at.run()

        recorder = at.session_state["recorder"]
        metrics = at.session_state["metrics"]
        assert recorder.count() == 1
        assert metrics.count() == 1
        report = metrics.report()
        assert report["count"] == 1
        assert report["tokens"]["total"] == 150
        assert report["tools"]["calls_total"] == 1
        assert report["stop_reasons"]["done"]["count"] == 1
        assert at.session_state["last_trace"]["trace_id"] == TRACE_ID

    def test_new_session_resets_trace_panel(self, monkeypatch):
        """新建会话后右栏轨迹清空 —— 会话隔离在界面层也成立。"""
        at = _app_test(monkeypatch)
        at.run()
        at.chat_input[0].set_value(QUESTION)
        at.run()
        assert at.session_state["last_trace"] is not None

        new_button = next(b for b in at.button if "新建" in b.label)
        new_button.click()
        at.run()

        assert list(at.exception) == []
        assert at.session_state["last_trace"] is None
        assert len(at.session_state["sessions"]) == 2
