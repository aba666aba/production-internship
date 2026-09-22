"""模块四 · 可观测性（Frontend 负责）。

对外导出三块能力，供前端与评测脚本复用：

- :class:`TraceRecorder`   —— 推理轨迹记录（Thought → Action → Observation）
- :class:`MetricsCollector` —— Token / 延迟 / 工具成功率 / 停止原因聚合
- :func:`health_check`     —— 设备 / 模型 / Agent / 向量库 四类状态汇总

用法::

    from src.observability import TraceRecorder, MetricsCollector, health_check

    recorder = TraceRecorder("data/logs/agent_traces.jsonl")
    metrics = MetricsCollector()
    result = agent.run("ViT 用了多大的 patch？")
    recorder.record(result)
    metrics.collect(result)
    print(health_check(agent))
"""

from src.observability.health import (
    health_check,
    health_summary_text,
    vectorstore_status,
)
from src.observability.metrics import (
    STOP_REASON_LABELS,
    MetricsCollector,
)
from src.observability.tracer import TraceRecorder

__all__ = [
    "TraceRecorder",
    "MetricsCollector",
    "STOP_REASON_LABELS",
    "health_check",
    "health_summary_text",
    "vectorstore_status",
]
