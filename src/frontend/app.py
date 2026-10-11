"""模块四 · Streamlit 前端主入口。

三栏布局（对应方案 5.4）：:

    左栏     文档上传与管理 / 系统健康状态
    中栏     对话窗口（流式打字机 + 引用 + 会话切换）
    右栏     Agent 推理轨迹树（Thought → Action → Observation）+ Token 指标

启动（在仓库根目录执行）::

    streamlit run src/frontend/app.py

启动时会把仓库根目录注入 ``sys.path``，因此**不要求从哪个目录启动** ——
``streamlit run`` 只把脚本所在目录（``src/frontend/``）放进 ``sys.path``，
不注入 CWD，于是 ``from src.config import ...`` 会抛
``ModuleNotFoundError: No module named 'src'``（实测踩坑，自注入仓库根后已解决）。
"""

from __future__ import annotations

import sys
import uuid
from pathlib import Path
from typing import Any, Optional

import streamlit as st

# 仓库根目录（本文件位于 <root>/src/frontend/app.py）：必须在导入 src.* 之前注入，
# 否则在非仓库根目录、或父目录不在 sys.path 的环境里会直接 ModuleNotFoundError。
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import settings                                    # noqa: E402
from src.frontend.components.chat import (                        # noqa: E402
    render_history,
    stream_agent,
)
from src.frontend.components.sidebar import (                     # noqa: E402
    render_documents,
    render_health,
    render_model_selector,
    split_llm_choice,
)
from src.frontend.components.trace import (                       # noqa: E402
    build_result_summary,
    build_trace_markdown,
)
from src.observability import MetricsCollector, TraceRecorder     # noqa: E402

st.set_page_config(
    page_title="智能科研助理",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="collapsed",
)


# --------------------------------------------------------------------------- #
# 资源缓存与状态初始化
# --------------------------------------------------------------------------- #
#: 模型选择器尚未渲染时的默认取值（与侧边栏下拉框的取值格式一致）
DEFAULT_LLM_CHOICE = "auto"


@st.cache_resource
def get_agent(provider: str = "auto", model: str = "", local_model: str = "") -> Optional[Any]:
    """装配 Agent（跨 rerun 复用，避免重复加载索引与模型）。

    为什么把模型参数并入缓存键：Agent 内部持有的 LLM 客户端是**构造时定死**的，
    侧边栏切换模型后必须重建 Agent 才会生效 —— 只改 session_state 不会换模型。
    这里让 `st.cache_resource` 按参数分别缓存，切回旧模型时也能直接命中缓存。
    """
    from src.agent import build_agent
    from src.generation import build_llm_client

    kwargs: dict[str, Any] = {"provider": provider}
    if model:
        kwargs["model"] = model
    if local_model:
        kwargs["local_model"] = local_model
    else:
        kwargs["local_model"] = settings.model.local_model
    kwargs["base_url"] = settings.model.ollama_base_url

    try:
        llm = build_llm_client(**kwargs)
    except Exception:                                  # noqa: BLE001 - 让 Agent 自行降级选择后端
        llm = None
    return build_agent(llm=llm)


def init_state() -> None:
    """初始化 session_state（可观测层实例 + 会话管理）。"""
    if "recorder" not in st.session_state:
        st.session_state.recorder = TraceRecorder(
            str(settings.log_path.parent / "agent_traces.jsonl")
        )
    if "metrics" not in st.session_state:
        st.session_state.metrics = MetricsCollector()
    if "sessions" not in st.session_state:
        st.session_state.sessions = {"默认会话": "default"}
    if "current_session" not in st.session_state:
        st.session_state.current_session = "default"
    if "last_trace" not in st.session_state:
        st.session_state.last_trace = None


def current_session_id() -> str:
    """当前会话 ID（保证在 sessions 表中有效）。"""
    sessions: dict[str, str] = st.session_state.sessions
    current = st.session_state.current_session
    if current not in sessions.values():
        current = next(iter(sessions.values()))
        st.session_state.current_session = current
    return current


# --------------------------------------------------------------------------- #
# 会话控制（中栏顶部）
# --------------------------------------------------------------------------- #
def render_session_controls(agent: Optional[Any]) -> None:
    sessions: dict[str, str] = st.session_state.sessions
    names = list(sessions.keys())
    current_id = current_session_id()
    current_name = next((n for n, sid in sessions.items() if sid == current_id), names[0])

    col_select, col_new, col_clear = st.columns([3, 1, 1])
    with col_select:
        selected = st.selectbox("会话", names, index=names.index(current_name), label_visibility="collapsed")
        st.session_state.current_session = sessions[selected]
    with col_new:
        if st.button("➕ 新建", use_container_width=True, help="新建一个隔离的会话"):
            new_name = f"会话 {len(sessions) + 1}"
            sessions[new_name] = f"session-{uuid.uuid4().hex[:8]}"
            st.session_state.current_session = sessions[new_name]
            st.session_state.last_trace = None
            st.rerun()
    with col_clear:
        if st.button("🗑 清空", use_container_width=True, help="清空当前会话的对话历史"):
            if agent is not None and agent.memory is not None:
                agent.memory.clear(current_session_id())
            st.session_state.last_trace = None
            st.rerun()


# --------------------------------------------------------------------------- #
# 右侧轨迹树 + 指标
# --------------------------------------------------------------------------- #
def render_trace_panel(trace_slot: Any, session_id: str) -> None:
    """渲染右侧面板：最近一次轨迹树 + 结果摘要 + 累计指标。"""
    last_trace = st.session_state.get("last_trace")
    if last_trace:
        steps = last_trace.get("steps", [])
        route = last_trace.get("route")
        trace_slot.markdown(build_trace_markdown(steps, route=route))
        with st.expander("📊 本次结果指标", expanded=True):
            st.markdown(build_result_summary(last_trace))
    else:
        trace_slot.info("（暂无推理轨迹 —— 提交问题后，Agent 的思考过程会显示在这里）")

    # 累计指标
    metrics: MetricsCollector = st.session_state.metrics
    report = metrics.report()
    if report.get("count"):
        with st.expander("📈 累计指标", expanded=False):
            tokens = report.get("tokens", {})
            latency = report.get("latency_ms", {})
            tools = report.get("tools", {})
            st.markdown(
                f"- 问答次数：**{report['count']}** ｜ 累计 Token：**{tokens.get('total', 0)}**\n"
                f"- 平均延迟：**{latency.get('mean', 0)}** ms\n"
                f"- 工具成功率：**{tools.get('success_rate', 1.0):.1%}**"
                f"（{tools.get('calls_total', 0)} 次调用 / {tools.get('failures_total', 0)} 失败）"
            )
            # 按工具拆分 Token（课程方案5.4.2 要求"按工具调用分别统计"）
            by_tool = tokens.get("by_tool") or {}
            if by_tool:
                detail = " ｜ ".join(
                    f"`{name}` {bucket.get('tokens', 0)}（{bucket.get('share', 0):.0%}）"
                    for name, bucket in list(by_tool.items())[:5]
                )
                st.caption(f"Token 按工具拆分：{detail}")


#: 三栏可视区高度（px）。固定值而非"按视口自适应"：Streamlit 容器只吃像素值，
#: 浏览器视口高度在后端拿不到（要读它得额外注入前端脚本，为一个布局参数不值得）。
#: 720px 在 1080p 与 900p 笔记本上都能完整显示三栏；更小的窗口只是多一个页面滚动条。
PANEL_HEIGHT = 720


def _panel_height() -> int:
    """三栏可视区高度（px）。集中到常量，便于按屏幕调整。"""
    return PANEL_HEIGHT


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
def main() -> None:
    init_state()

    st.title("🔬 智能科研助理")
    st.caption(
        "基于 RAG + Agent 的论文知识库问答系统 —— "
        "左栏管理语料与选择模型，中栏提问，右栏实时观察 Agent 的推理决策过程。"
    )

    left, center, right = st.columns([1.1, 1.9, 1.1])

    # 各栏固定的可视高度：页面头部（标题/说明）与底部输入框约占 260px，
    # 剩下留给三栏；每栏内部独立滚动，页面本身不再被最长的那栏撑长。
    panel_height = _panel_height()

    # ---- 左栏：生成模型 → 系统状态 → 文档管理 ----
    with left, st.container(height=panel_height, border=False):
        # 模型选择器要先于 Agent 装配渲染：Agent 的 LLM 客户端在构造时定死
        llm_params = render_model_selector()
        agent = get_agent(
            llm_params.get("provider", "auto"),
            llm_params.get("model", ""),
            llm_params.get("local_model", ""),
        )

        # 切换模型 → 重建 Agent。只改 session_state 不会换模型，必须让缓存失效后重跑。
        changed = st.session_state.get("agent_llm_signature") != llm_params
        if changed:
            st.session_state.agent_llm_signature = llm_params
            st.rerun()

        st.divider()
        render_health(agent)          # 状态是常看信息，放上面
        st.divider()
        render_documents()            # 文档列表可能很长，靠栏内滚动查看

    # ---- 中栏：会话控制 + 对话历史 ----
    session_id = current_session_id()
    with center, st.container(height=panel_height, border=False):
        render_session_controls(agent)
        st.divider()
        if agent is None:
            st.error("Agent 装配失败，请检查环境后重启应用。")
        else:
            render_history(agent, session_id)

    # ---- 右栏：轨迹树 + 指标 ----
    with right, st.container(height=panel_height, border=False):
        trace_slot = st.empty()
        render_trace_panel(trace_slot, session_id)

    # ---- 输入框（固定底部）----
    prompt = st.chat_input("就你的论文提问，例如：ViT 用了多大的 patch？")
    if prompt and agent is not None:
        # 中栏：用户消息
        with center:
            with st.chat_message("user"):
                st.markdown(prompt)
            assistant_box = st.chat_message("assistant")
            answer_slot = assistant_box.empty()

        # 右栏：实时轨迹树
        with right:
            trace_slot = st.empty()

        result = stream_agent(
            agent,
            prompt,
            session_id,
            recorder=st.session_state.recorder,
            metrics=st.session_state.metrics,
            trace_slot=trace_slot,
            answer_slot=answer_slot,
        )
        if result is not None:
            st.session_state.last_trace = result.to_dict()
        elif st.session_state.get("last_trace") is None:
            # 流式过程没产出结果、且本次会话也没有任何轨迹：会话可能已过期或被清理
            st.session_state.last_trace = {
                "trace_id": "",
                "stopped_reason": "no_result",
                "iterations": 0,
                "steps": [],
                "error": "本次问答没有返回结果",
            }


if __name__ == "__main__":
    main()
