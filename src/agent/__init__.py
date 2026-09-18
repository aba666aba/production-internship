"""模块三 · Agent 决策层对外导出入口。

用法::

    from src.agent import build_agent

    agent = build_agent()                      # 自动装配 工具/模型/记忆/路由
    result = agent.run("ViT 用了多大的 patch？", session_id="user-1")
    print(result.answer)
    print(result.trace_text())                 # Thought → Action → Observation 全链路

    # 流式（前端逐帧渲染轨迹树）
    for event in agent.stream("对比两篇论文的方法"):
        print(event.kind, event.text)
"""

from src.agent.executor import (
    RepeatedCallGuard,
    ToolCall,
    ToolExecution,
    ToolExecutor,
)
from src.agent.memory import ConversationMemory, SessionState, Turn
from src.agent.react_loop import (
    AgentEvent,
    AgentResult,
    AgentStep,
    ParsedOutput,
    ReActAgent,
    build_agent,
    build_system_prompt,
    parse_model_output,
    render_memory_context,
    render_scratchpad,
)
from src.agent.router import RoutingDecision, ToolRouter, looks_like_arithmetic

__all__ = [
    # ReAct 主循环
    "ReActAgent", "build_agent", "AgentResult", "AgentStep", "AgentEvent",
    "ParsedOutput", "parse_model_output", "build_system_prompt",
    "render_scratchpad", "render_memory_context",
    # 执行器
    "ToolExecutor", "ToolCall", "ToolExecution", "RepeatedCallGuard",
    # 路由
    "ToolRouter", "RoutingDecision", "looks_like_arithmetic",
    # 记忆
    "ConversationMemory", "SessionState", "Turn",
]
