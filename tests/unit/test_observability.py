"""模块四 · 可观测性单元测试（tracer / metrics / health）。

这些测试全部离线、不依赖 Streamlit，也不加载真实模型。
"""

from __future__ import annotations

import json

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


def test_metrics_tokens_by_tool():
    """按工具分别统计 Token（《项目方案》5.4.2 明确要求）。

    每步的 completion_tokens 是该步决策的开销，归到该步调用的工具名下；
    不调工具的收尾步归入 "(直接作答)"。此前只有总量与均值，取不到拆分。
    """
    collector = MetricsCollector()
    collector.collect(_make_result(
        prompt_tokens=100, completion_tokens=60,
        steps=[
            AgentStep(index=1, action="kb_search", observation="ok", ok=True,
                      completion_tokens=25),
            AgentStep(index=2, action="calculator", observation="256", ok=True,
                      completion_tokens=15),
            AgentStep(index=3, action="", observation="", ok=True, completion_tokens=20),
        ],
    ))

    by_tool = collector.report()["tokens"]["by_tool"]
    assert by_tool["kb_search"] == {"calls": 1, "tokens": 25, "share": 0.4167}
    assert by_tool["calculator"]["tokens"] == 15
    assert by_tool["(直接作答)"]["tokens"] == 20
    assert abs(sum(item["share"] for item in by_tool.values()) - 1.0) < 0.01
    assert list(by_tool)[0] == "kb_search"          # Token 多的排前面


def test_metrics_tokens_by_tool_absent_without_steps():
    """没有轨迹明细时不伪造拆分（避免把总量硬塞给某个工具）。"""
    collector = MetricsCollector()
    collector.collect(_make_result(steps=[]))
    assert collector.report()["tokens"]["by_tool"] == {}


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


# --------------------------------------------------------------------------- #
# 降级可见性：Ollama 服务活着 ≠ 要用的模型装过（实测踩过的坑）
# --------------------------------------------------------------------------- #
def test_health_degraded_when_ollama_model_missing(monkeypatch):
    """Ollama 在跑但没装配置的 Embedding 模型 → degraded，且给出 ollama pull 指引。"""
    import src.observability.health as health_module

    monkeypatch.setattr(health_module, "ollama_available", lambda **_: True)
    monkeypatch.setattr(health_module, "ollama_model_installed", lambda *_, **__: False)
    monkeypatch.setattr(health_module, "model_available_locally", lambda *_: False)
    monkeypatch.setattr(health_module, "transformers_available", lambda: True)
    monkeypatch.setattr(health_module, "sentence_transformers_available", lambda: True)

    health = health_module.health_check()

    embedding = health["embedding"]
    assert embedding["semantic_ready"] is False          # 关键：不再误报"语义可用"
    assert embedding["ollama_model_installed"] is False
    assert "ollama pull" in embedding["reason"]
    assert health["status"] in {"degraded", "error"}     # error 仅当索引维度也不兼容
    if health["index_compatible"]:
        assert health["status"] == "degraded"


def test_health_ok_when_ollama_has_the_model(monkeypatch):
    """反向用例：模型真的装了（且 LLM 也在）→ semantic_ready 必须为 True。"""
    import src.config as config_module
    import src.observability.health as health_module

    embedding_model = config_module.settings.model.embedding_model
    llm_model = config_module.settings.model.llm_model

    monkeypatch.setattr(health_module, "ollama_available", lambda **_: True)
    # 只认"配置里的 Embedding 模型"与"配置里的 LLM"，避免测试依赖本机真实装了什么，
    # 也避免写死模型名（改名就会假失败 —— 这里曾因为把 embedding_model 从 Ollama
    # 短名改成 HF 全名而挂过一次）
    monkeypatch.setattr(
        health_module,
        "ollama_model_installed",
        lambda model, *_, **__: model in {embedding_model, llm_model},
    )
    monkeypatch.setattr(health_module, "model_available_locally", lambda *_: False)

    health = health_module.health_check()
    assert health["embedding"]["semantic_ready"] is True
    assert health["ollama"]["llm_model_installed"] is True
    # 索引维度不兼容时 status 会是 error（同样正确）；一致时必须 ok
    if health["index_compatible"]:
        assert health["status"] == "ok"


def test_health_reason_reports_index_dimension_mismatch(monkeypatch, tmp_path):
    """索引维度与当前 Embedding 维度不一致 → status=error，并给出重建指引。"""
    import json as _json

    import src.config as config_module
    import src.observability.health as health_module

    store = tmp_path / "vectorstore"
    store.mkdir()
    (store / "README.md").write_text("x", encoding="utf-8")
    (store / "meta.json").write_text(_json.dumps({"count": 1, "dimension": 512}),
                                     encoding="utf-8")
    monkeypatch.setattr(config_module.settings, "vector_store_dir", store)
    monkeypatch.setattr(health_module, "ollama_available", lambda **_: True)
    monkeypatch.setattr(health_module, "ollama_model_installed", lambda *_, **__: False)
    monkeypatch.setattr(health_module, "model_available_locally", lambda *_: False)
    monkeypatch.setattr(health_module, "known_embedding_dimension", lambda *_: 1024)

    health = health_module.health_check()
    assert health["index_compatible"] is False
    assert health["status"] == "error"
    assert "build_index.py --rebuild" in health["rebuild_hint"]
    assert "build_index.py --rebuild" in health_summary_text(health)


def test_vectorstore_status_detects_dimension_mismatch(tmp_path, monkeypatch):
    """索引维度与当前后端维度不一致时，status 必须暴露 compatible=False。"""
    import src.config as config_module

    store = tmp_path / "vectorstore"
    store.mkdir()
    (store / "README.md").write_text("x", encoding="utf-8")
    (store / "meta.json").write_text(
        json.dumps({"count": 3, "dimension": 512}), encoding="utf-8"
    )
    (store / "documents.json").write_text(
        json.dumps({"documents": {"a.md": "hash"}}), encoding="utf-8"
    )
    monkeypatch.setattr(config_module.settings, "vector_store_dir", store)

    status = vectorstore_status(expected_dimension=1024)
    assert status["dimension"] == 512
    assert status["expected_dimension"] == 1024
    assert status["compatible"] is False
    assert status["chunks"] == 3

    # 维度一致时不误报；不传期望维度时不判定
    assert vectorstore_status(expected_dimension=512)["compatible"] is True
    assert vectorstore_status()["compatible"] is None
