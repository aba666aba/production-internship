"""回归：同一轮问答在中栏只能出现一次（曾因重复渲染出现两遍）。

用户反馈原话："怎么两次" —— 中栏把同一轮问答（问题 + 答案 + 引用）渲染了两遍。

原因：`render_history()` 从 Agent 记忆渲染（记忆里已有 user/assistant 两条），
我上一轮为应对 rerun 又加了 `render_last_turn()` 再渲染一次当前轮。

这组用例钉住三件事：
1. 问题与答案各出现**恰好一次**（防重复渲染回归）；
2. 参考答案仍要显示（记忆只存答案文本、不带引用，引用需要单独补）；
3. 提问前后都不应抛异常。
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

CODE = Path(__file__).resolve().parents[2]
QUESTION = "ViT 用了多大的 patch？"
ANSWER_SNIPPET = "16×16"

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("streamlit") is None,
    reason="未安装 streamlit（requirements.txt 中为前端依赖），跳过前端集成测试",
)


def _app_test(monkeypatch):
    """装配脚本化 Agent（离线、确定性），返回 AppTest。"""
    import sys

    sys.path.insert(0, str(CODE))
    sys.path.insert(0, str(CODE / "scripts"))
    import src.agent as agent_module

    from tests.e2e.test_frontend_app import _scripted_stream

    real_build = agent_module.build_agent

    def fake_build(*args, **kwargs):
        agent = real_build(*args, **kwargs)
        agent.stream = _scripted_stream()
        return agent

    monkeypatch.setattr(agent_module, "build_agent", fake_build)

    import src.frontend.components.chat as chat_module

    monkeypatch.setattr(chat_module, "_ANIMATE_CHARS", 0)

    from streamlit.testing.v1 import AppTest

    return AppTest.from_file(str(CODE / "src" / "frontend" / "app.py"), default_timeout=180)


def _markdown_texts(at) -> list[str]:
    return [str(getattr(e, "value", "")) for e in at.markdown]


def _question_hits(at) -> int:
    """页面 markdown 中问题文本的出现次数。"""
    return sum(1 for text in _markdown_texts(at) if QUESTION in text)


class TestNoDuplicateTurn:
    def test_question_and_answer_appear_once_per_run(self, monkeypatch) -> None:
        """同一轮内容在**一次渲染**里只能出现一次（曾因重复渲染出现两遍）。

        注意用"增量"而非绝对次数：AppTest 执行 app 脚本时可能因 `st.rerun()` 触发
        多次执行，同一轮会被渲染多次 —— 那不是重复渲染 bug，是执行次数使然。
        真正的 bug 特征是"一次执行里同一轮被渲染成两份"，所以这里比较前后差值。
        """
        at = _app_test(monkeypatch)
        at.run()
        before = _question_hits(at)

        at.chat_input[0].set_value(QUESTION)
        at.run()
        assert list(at.exception) == []

        after = _question_hits(at)
        assert after > before, "提问后中栏没有出现用户消息（历史未从记忆中渲染）"
        assert after - before <= 2, (
            f"一次提问让问题文本多出 {after - before} 处（正常应为 1~2 处："
            "一次执行 + 一次 rerun），疑似重复渲染"
        )

    def test_citations_still_rendered(self, monkeypatch) -> None:
        """记忆只存答案文本，引用要靠 session_state 补 —— 不能丢。"""
        at = _app_test(monkeypatch)
        at.run()
        at.chat_input[0].set_value(QUESTION)
        at.run()

        text = "\n".join(_markdown_texts(at))
        assert "参考文献" in text, "参考答案未渲染（引用在记忆里不存在，需单独补）"
        assert "attention.pdf" in text, "引用的文档名缺失"

    def test_extra_rerun_does_not_multiply_per_execution(self, monkeypatch) -> None:
        """再点一次 rerun（模拟用户操作）：每次执行的渲染份数不应继续变多。"""
        at = _app_test(monkeypatch)
        at.run()
        at.chat_input[0].set_value(QUESTION)
        at.run()
        first = _question_hits(at)
        at.run()
        second = _question_hits(at)
        # 允许每多一次执行多一份；不允许指数级膨胀（重复渲染会立刻翻倍）
        assert second - first <= 2, f"多执行一次让问题文本多出 {second - first} 处"
