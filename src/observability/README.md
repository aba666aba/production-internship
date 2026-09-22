# 模块四 · 可观测性

负责人：**刘丁夺**（前端开发工程师 / `Frontend`） ｜ 对应方案 5.4.2 ｜ 状态：**✅ 已实现**

> 大部分指标后端已经提供（`AgentResult`、`RequestLogger`、`device_report()` 等），
> 本层只做**聚合与判定**，不依赖 Streamlit，可被 CLI / 评测脚本复用。

## 文件划分

| 文件 | 类 / 函数 | 说明 |
| --- | --- | --- |
| `tracer.py` | `TraceRecorder` | 记录 Agent 决策路径（Thought → Action → Observation）全链路轨迹；内存环形缓冲（默认 500 条）+ 可选 JSONL 文件持久化 |
| `metrics.py` | `MetricsCollector` | 聚合多次问答的 Token 消耗、响应延迟、工具调用成功率、停止原因分布、引用条数 |
| `health.py` | `health_check()` / `vectorstore_status()` / `health_summary_text()` | 健康检查：设备（GPU/显存）、Ollama、语义 Embedding、Agent 工具、向量库五类状态 |

## 用法

```python
from src.observability import TraceRecorder, MetricsCollector, health_check

recorder = TraceRecorder("data/logs/agent_traces.jsonl")
metrics = MetricsCollector()

result = agent.run("ViT 用了多大的 patch？")
recorder.record(result)          # 持久化一条轨迹
metrics.collect(result)          # 累积一次指标

print(metrics.report())          # Token / 延迟 / 工具成功率 / 停止原因
print(health_check(agent))       # 五类健康状态，含 status: ok/degraded/error
```

## 设计要点

- **结构化、可序列化**：只存 `AgentResult.to_dict()` 这类普通数据，不携带模型/数据库句柄；
- **不依赖 Streamlit**：前端 UI 与统计逻辑解耦，评测脚本可直接复用；
- **判定透明**：健康检查的 `status`（ok / degraded / error）与降级原因都在结果里显式标注，
  与后端「降级不静默」原则一致；
- **`trace_id` 串联**：每条轨迹以 `AgentResult.trace_id` 为键，前端回看与评测统计都能按次定位。
