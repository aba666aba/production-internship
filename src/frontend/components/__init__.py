"""模块四 · 前端组件（纯渲染函数）。

这里只导出**不依赖 Streamlit** 的纯函数（轨迹树 / 引用 / 摘要渲染），
供单元测试与评测脚本复用；依赖 Streamlit 的 UI 组件
（``chat`` / ``sidebar``）由 ``app.py`` 直接按模块导入。
"""

from src.frontend.components.trace import (
    build_citations_markdown,
    build_result_summary,
    build_trace_markdown,
    format_action_input,
)

__all__ = [
    "build_trace_markdown",
    "build_result_summary",
    "build_citations_markdown",
    "format_action_input",
]
