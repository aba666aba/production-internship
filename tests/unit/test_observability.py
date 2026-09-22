"""模块四 · 可观测性单元测试（tracer / metrics / health）。

这些测试全部离线、不依赖 Streamlit，也不加载真实模型。
"""

from __future__ import annotations

from src.agent import AgentResult, AgentStep
from src.observability import (
    MetricsCollector,
    TraceRecorder,
    health_check,
    health_summary_text,
    vectorstore_status,
)


def _make_result(**overrides) -> AgentResult:
    """构造一个带默认 kb_search 步骤的 AgentResult（字段可覆盖）。"""
    defaults = dict(
        question="测试问题",
        answer="测试答案",
        trace_id="trace-001",
        prompt_tokens=10,
        completion_tokens=5,
        elapsed_ms=120.0,
        stopped_reason="done",
        tool_calls=1,
        tool_failures=0,
        steps=[
            AgentStep(
                index=1,
                thought="需要检索知识库",
                action="kb_search",
                action_input={"query": "patch"},
                observation="找到 3 条相关片段",
                ok=True,
            ),
        ],
    )
    defaults.update(overrides)
    return AgentResult(**defaults)


# --------------------------------------------------------------------------- #
# MetricsCollector
# --------------------------------------------------------------------------- #
def test_metrics_collector_empty_report():
    collector = MetricsCollector()
    report = collector.report()
    assert report["count"] == 0
    assert report["tokens"] == {}
    assert report["stop_reasons"] == {}


def test_metrics_collector_aggregates_tokens_and_latency():
    collector = MetricsCollector()
    collector.collect(_make_result(prompt_tokens=10, completion_tokens=5, elapsed_ms=100.0))
    collector.collect(_make_result(prompt_tokens=20, completion_tokens=10, elapsed_ms=200.0))

    report = collector.report()
    assert report["count"] == 2
    assert report["tokens"]["total"] == 45
    assert report["tokens"]["prompt_total"] == 30
    assert report["tokens"]["completion_total"] == 15
    assert report["latency_ms"]["mean"] == 150.0
    assert report["latency_ms"]["max"] == 200.0


def test_metrics_collector_tool_success_rate():
    collector = MetricsCollector()
    collector.collect(_make_result(
        tool_calls=2, tool_failures=1,
        steps=[
            AgentStep(index=1, action="kb_search", ok=True),
            AgentStep(index=2, action="calculator", ok=False),
        ],
    ))
    collector.collect(_make_result(
        tool_calls=2, tool_failures=0,
        steps=[
            AgentStep(index=1, action="kb_search", ok=True),
            AgentStep(index=2, action="kb_search", ok=True),
        ],
    ))

    report = collector.report()
    assert report["tools"]["calls_total"] == 4
    assert report["tools"]["failures_total"] == 1
    assert report["tools"]["success_rate"] == 0.75
    # used_tools 按去重统计（AgentResult.used_tools 是 property，同一工具只计一次）
    assert report["tools"]["used_tools"]["kb_search"] == 2


def test_metrics_collector_stop_reasons():
    collector = MetricsCollector()
    collector.collect(_make_result(stopped_reason="done"))
    collector.collect(_make_result(stopped_reason="routed"))
    report = collector.report()
    assert report["stop_reasons"]["done"]["label"] == "正常结束"
    assert report["stop_reasons"]["routed"]["count"] == 1


def test_metrics_collector_summary_text():
    collector = MetricsCollector()
    collector.collect(_make_result())
    assert "累计 Token" in collector.summary_text()


# --------------------------------------------------------------------------- #
# TraceRecorder
# --------------------------------------------------------------------------- #
def test_trace_recorder_record_and_get(tmp_path):
    recorder = TraceRecorder(str(tmp_path / "traces.jsonl"))
    recorder.record(_make_result())
    assert recorder.count() == 1
    assert recorder.get("trace-001")["answer"] == "测试答案"
    assert recorder.get("missing") is None


def test_trace_recorder_persists_to_file(tmp_path):
    path = tmp_path / "traces.jsonl"
    recorder = TraceRecorder(str(path))
    recorder.record(_make_result())
    assert path.exists()
    text = path.read_text(encoding="utf-8")
    assert "测试答案" in text


def test_trace_recorder_recent_limit():
    recorder = TraceRecorder(max_records=3)
    for i in range(5):
        recorder.record(_make_result(trace_id=f"trace-{i}"))
    assert recorder.count() == 3
    assert recorder.recent()[0]["trace_id"] == "trace-2"


def test_trace_recorder_clear(tmp_path):
    path = tmp_path / "traces.jsonl"
    recorder = TraceRecorder(str(path))
    recorder.record(_make_result())
    recorder.clear()
    assert recorder.count() == 0
    assert path.exists()          # clear 只清内存，不清文件


def test_trace_recorder_reset(tmp_path):
    path = tmp_path / "traces.jsonl"
    recorder = TraceRecorder(str(path))
    recorder.record(_make_result())
    recorder.reset()
    assert recorder.count() == 0
    assert not path.exists()      # reset 同时删除文件


# --------------------------------------------------------------------------- #
# health
# --------------------------------------------------------------------------- #
def test_vectorstore_status_structure():
    status = vectorstore_status()
    assert "exists" in status
    assert "documents" in status
    assert "ready" in status
    assert isinstance(status["documents"], int)


def test_health_check_structure():
    health = health_check()
    assert health["status"] in {"ok", "degraded", "error"}
    assert "device" in health
    assert "ollama" in health
    assert "embedding" in health
    assert "vectorstore" in health
    assert "agent" in health


def test_health_summary_text():
    text = health_summary_text()
    assert "健康状态" in text
    assert "向量库" in text
