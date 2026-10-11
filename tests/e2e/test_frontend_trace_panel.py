"""回归：提交问题后，右栏的"暂无推理轨迹"占位提示必须被真实轨迹替换掉。

用户反馈的原话：「（暂无推理轨迹 —— …）为什么一直都在有思考过程了也在」。

根因是执行顺序：`render_trace_panel()` 在 main() 靠前执行，那时 `st.session_state.last_trace`
还是上一轮的值（首次为 None）→ 它把占位提示写进右栏的占位容器；随后 `st.chat_input`
的分支才跑 Agent 并把轨迹写进**另一个**占位容器。没有 rerun 的话，占位提示永远留在
上面、轨迹叠在它下面。

这组用例钉住三件事：
1. 首屏（未提问）应显示占位提示；
2. 提问后占位提示消失、右栏出现真实轨迹（Thought / Action 等）；
3. `last_trace` 已写入会话状态（重跑后渲染面板的依据）。
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

CODE = Path(__file__).resolve().parents[2]
PLACEHOLDER = "暂无推理轨迹"

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("streamlit") is None,
    reason="未安装 streamlit（requirements.txt 中为前端依赖），跳过前端集成测试",
)


def _app_test(monkeypatch):
    """装配脚本化 Agent（离线、确定性），返回 AppTest。"""
    import sys

    sys.path.insert(0, str(CODE))
    import src.agent as agent_module

    from tests.e2e.test_frontend_app import ANSWER, QUESTION, TRACE_ID, _scripted_stream

    real_build = agent_module.build_agent

    def fake_build(*args, **kwargs):
        agent = real_build(*args, **kwargs)
        agent.stream = lambda prompt, session_id=None: _scripted_stream()
        return agent

    monkeypatch.setattr(agent_module, "build_agent", fake_build)

    import src.frontend.components.chat as chat_module

    monkeypatch.setattr(chat_module, "_ANIMATE_CHARS", 0)

    from streamlit.testing.v1 import AppTest

    return AppTest.from_file(str(CODE / "src" / "frontend" / "app.py"), default_timeout=180)


def _texts(at) -> str:
    parts = []
    for collection in (at.markdown, at.info, at.caption, at.warning, at.error):
        for element in collection:
            parts.append(str(getattr(element, "value", "")))
    return "\n".join(parts)


class TestTracePanelPlaceholder:
    def test_placeholder_visible_before_any_question(self, monkeypatch) -> None:
        at = _app_test(monkeypatch)
        at.run()
        assert list(at.exception) == []
        assert PLACEHOLDER in _texts(at), "首屏应提示『提交问题后显示轨迹』"

    def test_placeholder_replaced_after_asking(self, monkeypatch) -> None:
        at = _app_test(monkeypatch)
        at.run()
        at.chat_input[0].set_value("ViT 用了多大的 patch？")
        at.run()

        assert list(at.exception) == []
        text = _texts(at)
        assert PLACEHOLDER not in text, (
            "提问后占位提示仍在 —— 说明轨迹写进了另一个容器、面板没用新轨迹重渲染"
        )
        # 真实轨迹的标志：渲染出的轨迹里应出现步骤关键字
        assert any(key in text for key in ("Thought", "Action", "Observation", "推理轨迹")), (
            "右栏没有出现轨迹内容"
        )
        assert at.session_state["last_trace"] is not None

    def test_signature_is_production_code(self) -> None:
        """防"测试通过但生产代码另有分支"：确认 app.py 里确实调用了 st.rerun()。"""
        source = (CODE / "src" / "frontend" / "app.py").read_text(encoding="utf-8")
        tail = source[source.index("result = stream_agent("):]
        assert "st.rerun()" in tail, "流式结束后缺少 rerun，占位提示不会被替换"
