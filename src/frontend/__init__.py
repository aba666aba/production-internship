"""模块四 · 前端展示（Frontend 负责）。

Streamlit 三栏界面：文档管理 / 对话窗口（流式 + 引用）/ Agent 推理轨迹树。

启动::

    streamlit run src/frontend/app.py

组件划分：

- ``app.py``                 —— 主入口，三栏编排与流式交互
- ``components/chat.py``     —— 对话历史 + 流式打字机
- ``components/sidebar.py``  —— 文档管理 + 健康检查
- ``components/trace.py``    —— 轨迹树 Markdown 渲染（纯函数，无 Streamlit 依赖）

为让纯渲染函数可被测试与评测脚本复用，本包只导出 ``components.trace`` 的
纯函数；依赖 Streamlit 的 UI 组件由 ``app.py`` 直接按模块导入。
"""

from src.frontend.components import (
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
