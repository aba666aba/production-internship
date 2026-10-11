"""模块四 · 前端轨迹树渲染纯函数测试（不依赖 Streamlit）。"""

from __future__ import annotations

from src.frontend.components.trace import (
    build_citations_markdown,
    build_result_summary,
    build_trace_markdown,
    format_action_input,
)


def test_format_action_input_variants():
    assert format_action_input(None) == ""
    assert format_action_input("裸字符串") == "裸字符串"
    assert format_action_input({"query": "patch"}) == '{"query": "patch"}'
    assert format_action_input([1, 2, 3]) == "[1, 2, 3]"


def test_build_trace_markdown_empty():
    assert "暂无推理轨迹" in build_trace_markdown([])


def test_build_trace_markdown_renders_steps():
    steps = [
        {
            "index": 1,
            "thought": "需要检索知识库",
            "action": "kb_search",
            "action_input": {"query": "ViT patch"},
            "observation": "找到 3 条片段",
            "ok": True,
            "elapsed_ms": 12.0,
        },
        {
            "index": 2,
            "thought": "",
            "action": "calculator",
            "action_input": {"expression": "16*16"},
            "observation": "256",
            "ok": True,
        },
    ]
    markdown = build_trace_markdown(steps)
    assert "第 1 步" in markdown
    assert "Thought" in markdown
    assert "kb_search" in markdown
    assert "Observation" in markdown
    assert "第 2 步" in markdown
    assert "calculator" in markdown


def test_build_trace_markdown_shows_route():
    markdown = build_trace_markdown([], route={"question_type": "算术", "tool": "calculator", "confidence": 0.95})
    assert "路由" in markdown
    assert "calculator" in markdown


def test_build_trace_markdown_shows_error():
    steps = [{"index": 1, "action": "kb_search", "error": "工具不可用", "ok": False}]
    markdown = build_trace_markdown(steps)
    assert "Error" in markdown
    assert "工具不可用" in markdown


def test_build_result_summary():
    result = {
        "total_tokens": 123,
        "iterations": 2,
        "stopped_reason": "done",
        "elapsed_ms": 456.0,
        "tool_calls": 2,
        "tool_failures": 0,
        "llm": "qwen2.5",
    }
    text = build_result_summary(result)
    assert "Token" in text
    assert "123" in text
    assert "qwen2.5" in text


def test_build_citations_markdown():
    citations = [
        {"index": 1, "label": "attention.pdf 第 3 页", "snippet": "注意力机制"},
    ]
    markdown = build_citations_markdown(citations)
    assert "参考文献" in markdown
    assert "attention.pdf 第 3 页" in markdown


def test_build_citations_markdown_empty():
    assert build_citations_markdown([]) == ""
