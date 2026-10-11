"""单元测试：模块三工具集（基类/注册表校验 + 8 个工具 + 参数容错）。

这些测试**不需要模型、不需要网络、不需要索引**：论文类工具通过假的
retriever（只实现 ``store.all_chunks()``）注入语料，因此可以完整验证
"分组 → 匹配 → 抽取 → 渲染"的逻辑。
"""

from __future__ import annotations

import datetime as dt
import time
from typing import Any, Dict, List, Optional

import pytest

from src.models import Chunk, Citation, GenerationMetrics, RagAnswer, RetrievalResult, RetrievedChunk
from src.tools import (
    DEFAULT_TOOL_NAMES,
    CalculatorTool,
    CurrentTimeTool,
    KeywordExtractTool,
    KnowledgeBaseSearchTool,
    PaperCompareTool,
    PaperMetadataTool,
    StructuredSummarizerTool,
    ToolError,
    ToolRegistry,
    ToolResult,
    WebSearchTool,
    build_default_registry,
    extract_keywords,
)
from src.tools.base import BaseTool, validate_object
from src.tools.calculator import evaluate_expression, normalize_expression
from src.tools.paper_meta import extract_metadata


# --------------------------------------------------------------------------- #
# 测试替身
# --------------------------------------------------------------------------- #
class FakeStore:
    def __init__(self, chunks: List[Chunk]) -> None:
        self._chunks = list(chunks)

    def all_chunks(self) -> List[Chunk]:
        return list(self._chunks)

    @property
    def size(self) -> int:
        return len(self._chunks)


class FakeRetriever:
    """只实现工具用到的那部分接口：store.all_chunks()。"""

    def __init__(self, chunks: List[Chunk]) -> None:
        self.store = FakeStore(chunks)

    def retrieve(self, query: str, *, top_k: Optional[int] = None, top_n: Optional[int] = None):
        from src.text_utils import tokenize

        terms = set(tokenize(query))
        hits: List[RetrievedChunk] = []
        for index, chunk in enumerate(self.store.all_chunks(), start=1):
            overlap = len(terms & set(tokenize(chunk.text)))
            if overlap <= 0:
                continue
            hits.append(
                RetrievedChunk(chunk=chunk, score=float(overlap), origin="bm25", rank=len(hits) + 1)
            )
            if top_n and len(hits) >= top_n:
                break
        return RetrievalResult(
            query=query,
            hits=hits,
            latency_ms=1.0,
            candidates=len(hits),
            top_score=hits[0].score if hits else 0.0,
        )


class FakePipeline:
    """假的 RAG 链路：kb_search 工具需要 ask() 与 retriever。"""

    class _LLM:
        name = "fake-llm"

    def __init__(self, chunks: Optional[List[Chunk]] = None, *, degraded: bool = False) -> None:
        self.retriever = FakeRetriever(chunks or [])
        self.llm = self._LLM()
        self.questions: List[str] = []
        self._degraded = degraded

    def ask(self, question: str, *, session_id: str = "", use_cache: Optional[bool] = None, **_: Any) -> RagAnswer:
        self.questions.append(question)
        citations = [
            Citation(index=1, chunk_id="c1", source="attention.pdf", page=3,
                     snippet="ViT 把图像切成 16×16 的 patch", score=0.91),
            Citation(index=2, chunk_id="c2", source="diffusion.pdf", page=5,
                     snippet="DDPM 通过逐步去噪重建图像", score=0.72),
        ]
        retrieval = RetrievalResult(
            query=question,
            hits=[
                RetrievedChunk(chunk=Chunk(chunk_id="c1", text="ViT 把图像切成 16×16 的 patch",
                                           doc_id="d1", source="attention.pdf", page=3),
                               score=0.91, rank=1),
            ],
            latency_ms=12.0,
            candidates=8,
            top_score=0.91,
        )
        return RagAnswer(
            question=question,
            answer="ViT 使用的 patch 大小是 16×16[1]。",
            citations=citations,
            retrieval=retrieval,
            metrics=GenerationMetrics(
                retrieval_ms=12.0, generation_ms=30.0, total_ms=42.0,
                prompt_tokens=800, completion_tokens=40, model="fake-llm",
                top_score=0.91, hit_count=1,
            ),
            degraded=self._degraded,
            notices=["（测试用提示）"],
        )


def _paper_chunks(
    doc_id: str,
    source: str,
    *,
    title: str,
    authors: str,
    year: str,
    doi: str,
    abstract: str,
    keywords: str,
    method: str,
    dataset: str,
    result: str,
) -> List[Chunk]:
    """构造一篇"首页规范 + 正文分节"的论文，供元信息/对比/摘要工具测试。"""
    page1 = (
        f"{title}\n"
        f"{authors}\n"
        f"南京农业大学学报 2023 年第 4 期\n"
        f"摘要：{abstract}\n"
        f"关键词：{keywords}\n"
        f"DOI: {doi}\n"
        f"收稿日期：{year}-03-11\n"
    )
    page2 = f"1 引言\n本文研究背景与动机如下。{abstract}\n2 方法\n{method}\n"
    page3 = f"3 实验\n{dataset}\n{result}\n4 结论\n本文提出的方法取得了更好的效果，未来工作将继续扩展。\n"
    return [
        Chunk.create(page1, doc_id=doc_id, source=source, page=1, index=0),
        Chunk.create(page2, doc_id=doc_id, source=source, page=2, index=1),
        Chunk.create(page3, doc_id=doc_id, source=source, page=3, index=2),
    ]


@pytest.fixture()
def two_papers() -> List[Chunk]:
    chunks = _paper_chunks(
        "d1", "attention_is_all_you_need.pdf",
        title="基于注意力机制的图像分类方法研究",
        authors="张三、李四、王五",
        year="2023",
        doi="10.1234/jnau.2023.0412",
        abstract="针对图像分类中小目标识别困难的问题，本文提出一种基于注意力机制的分类框架，在 ImageNet 数据集上取得 85.2% 的 Top-1 准确率。",
        keywords="注意力机制；图像分类；深度学习",
        method="本文提出一种多尺度注意力模块，并将其嵌入 ResNet-50 主干网络，采用 Adam 优化器训练。",
        dataset="实验使用 ImageNet 数据集，训练集 120 万张图像，测试集 5 万张图像。",
        result="实验结果表明，所提方法的 Top-1 准确率达到 85.2%，相比基线模型提升 2.3 个百分点。",
    )
    chunks += _paper_chunks(
        "d2", "diffusion_models_survey.pdf",
        title="扩散模型在图像生成中的研究综述",
        authors="赵六、钱七",
        year="2022",
        doi="10.5678/jnau.2022.0088",
        abstract="扩散模型通过逐步去噪的方式生成图像，在图像生成任务上取得了突破性进展，但其采样速度较慢。",
        keywords="扩散模型；图像生成；采样加速",
        method="本文系统梳理了 DDPM 与 DDIM 两种扩散模型框架，并比较了各自的采样策略与去噪网络结构。",
        dataset="综述涉及的实验主要使用 CIFAR-10 与 LSUN 数据集。",
        result="对比结果显示，DDIM 在保持生成质量的同时将采样步数从 1000 步减少到 50 步。",
    )
    return chunks


@pytest.fixture()
def retriever(two_papers: List[Chunk]) -> FakeRetriever:
    return FakeRetriever(two_papers)


# --------------------------------------------------------------------------- #
# 基类与注册表
# --------------------------------------------------------------------------- #
class TestBaseTool:
    def test_unknown_tool_returns_failure_not_exception(self) -> None:
        registry = ToolRegistry([CalculatorTool()])
        result = registry.run("no_such_tool", {"x": 1})
        assert result.ok is False
        assert "工具名不存在" in result.error
        assert "calculator" in result.error

    def test_missing_required_parameter_is_rejected(self) -> None:
        tool = CalculatorTool()
        result = tool.safe_run({})
        assert result.ok is False
        assert "缺少必填参数" in result.error
        assert "expression" in result.content          # 返回用法提示，便于模型自我修正

    def test_unknown_parameter_is_rejected(self) -> None:
        tool = CalculatorTool()
        result = tool.safe_run({"expression": "1+1", "unexpected": 1})
        assert result.ok is False
        assert "不支持的参数" in result.error

    def test_string_number_is_coerced_by_schema(self) -> None:
        tool = KeywordExtractTool()
        result = tool.safe_run({"question": "注意力机制 图像分类 注意力机制", "top_k": "2"})
        assert result.ok is True
        assert len(result.metadata["keywords"]) == 2

    def test_alias_parameter_is_mapped(self) -> None:
        tool = CalculatorTool()
        result = tool.safe_run({"input": "2*3"})
        assert result.ok is True
        assert "6" in result.content

    def test_bare_string_uses_primary_parameter(self) -> None:
        tool = CalculatorTool()
        result = tool.safe_run("(1+2)*3")
        assert result.ok is True
        assert result.metadata["expression"] == "(1+2)*3"

    def test_bare_string_is_ignored_when_no_primary_parameter(self) -> None:
        tool = CurrentTimeTool(now_provider=lambda: dt.datetime(2024, 5, 1, 9, 30, 0))
        result = tool.safe_run("现在几点")
        assert result.ok is True
        assert result.metadata["format"] == "full"    # 裸字符串不能被当成 format

    def test_tool_error_is_converted_to_failure_result(self) -> None:
        class BrokenTool(BaseTool):
            name = "broken"
            description = "总是抛 ToolError"
            parameters = {"type": "object", "properties": {}}

            def run(self, **kwargs: Any) -> ToolResult:
                raise ToolError("依赖缺失", suggestion="安装 xxx")

        result = BrokenTool().safe_run({})
        assert result.ok is False
        assert "依赖缺失" in result.error and "建议" in result.error

    def test_unexpected_exception_becomes_failure_result(self) -> None:
        class ExplodingTool(BaseTool):
            name = "exploding"
            description = "抛未预期异常"
            parameters = {"type": "object", "properties": {}}

            def run(self, **kwargs: Any) -> ToolResult:
                raise RuntimeError("boom")

        result = ExplodingTool().safe_run({})
        assert result.ok is False
        assert "RuntimeError" in result.error and "boom" in result.error

    def test_observation_is_truncated(self) -> None:
        result = ToolResult(ok=True, tool="t", content="x" * 5000)
        text = result.to_observation(max_chars=100)
        assert len(text) < 200 and result.truncated is True

    def test_failure_observation_mentions_reason(self) -> None:
        result = ToolResult.failure("kb_search", "索引不存在")
        assert "调用失败" in result.to_observation() and "索引不存在" in result.to_observation()

    def test_validate_object_reports_type_errors(self) -> None:
        schema = {
            "type": "object",
            "properties": {"top_k": {"type": "integer"}, "mode": {"type": "string", "enum": ["a", "b"]}},
            "required": ["top_k"],
        }
        errors = validate_object({"top_k": "x"}, schema)
        assert any("integer" in e for e in errors)
        assert validate_object({"top_k": 3, "mode": "c"}, schema)
        assert validate_object({"top_k": 3, "mode": "a"}, schema) == []

    def test_spec_and_prompt_line(self) -> None:
        tool = CalculatorTool()
        spec = tool.spec()
        assert spec["name"] == "calculator" and spec["available"] is True
        assert "expression" in tool.prompt_line()


class TestToolRegistry:
    def test_register_duplicate_requires_replace(self) -> None:
        registry = ToolRegistry([CalculatorTool()])
        with pytest.raises(ValueError):
            registry.register(CalculatorTool())
        registry.register(CalculatorTool(), replace=True)
        assert len(registry) == 1

    def test_unregister_and_subset(self) -> None:
        registry = ToolRegistry([CalculatorTool(), CurrentTimeTool(), KeywordExtractTool()])
        assert registry.unregister("current_time") is True
        assert registry.unregister("current_time") is False
        subset = registry.subset(["calculator", "missing"])
        assert subset.names() == ["calculator"]

    def test_require_raises_for_missing(self) -> None:
        with pytest.raises(KeyError):
            ToolRegistry().require("nope")

    def test_default_registry_has_eight_tools(self) -> None:
        registry = build_default_registry()
        assert len(registry) == 8
        assert set(registry.names()) == set(DEFAULT_TOOL_NAMES)

    def test_web_search_can_be_excluded(self) -> None:
        registry = build_default_registry(include_web_search=False)
        assert "web_search" not in registry.names()
        assert len(registry) == 7

    def test_prompt_block_skips_unavailable_tools(self) -> None:
        offline = WebSearchTool(enabled=False)
        registry = build_default_registry(web_search=offline, include_web_search=True)
        block = registry.prompt_block()
        assert "web_search" not in block
        assert "calculator" in block
        with_unavailable = registry.prompt_block(include_unavailable=True)
        assert "web_search" in with_unavailable and "不可用" in with_unavailable

    def test_describe_lists_specs(self) -> None:
        registry = build_default_registry(include_web_search=False)
        specs = registry.describe()
        assert len(specs) == 7 and all("parameters" in spec for spec in specs)


# --------------------------------------------------------------------------- #
# 计算器
# --------------------------------------------------------------------------- #
class TestCalculator:
    def test_basic_arithmetic(self) -> None:
        assert evaluate_expression("2+3*4") == 14
        assert evaluate_expression("(2+3)*4") == 20
        assert evaluate_expression("7//2") == 3
        assert evaluate_expression("-2**2") == -4

    def test_math_functions_and_constants(self) -> None:
        assert evaluate_expression("sqrt(16)") == 4
        assert round(evaluate_expression("round(pi, 2)"), 2) == 3.14

    def test_chinese_expression_normalized(self) -> None:
        assert normalize_expression("3.14 乘以 2.56 等于多少？") == "3.14*2.56"
        tool = CalculatorTool()
        result = tool.safe_run({"expression": "3.14 乘以 2.56 等于多少"})
        assert result.ok is True and result.metadata["value"] == pytest.approx(8.0384)

    def test_result_formatting(self) -> None:
        tool = CalculatorTool()
        assert tool.safe_run({"expression": "4/2"}).content.endswith("= 2")
        assert tool.safe_run({"expression": "1/3"}).metadata["formatted"].startswith("0.3333")

    def test_code_injection_is_rejected(self) -> None:
        for payload in ["__import__('os').system('echo hi')", "open('x')", "(1).__class__", "a.b"]:
            result = CalculatorTool().safe_run({"expression": payload})
            assert result.ok is False, payload
            assert result.error, payload

    def test_division_by_zero_is_reported(self) -> None:
        result = CalculatorTool().safe_run({"expression": "1/0"})
        assert result.ok is False and "除数为 0" in result.error

    def test_unknown_symbol_reports_available_ones(self) -> None:
        result = CalculatorTool().safe_run({"expression": "foo+1"})
        assert result.ok is False
        assert "可用函数" in result.error or "可用常量" in result.error

    def test_unparsable_expression(self) -> None:
        result = CalculatorTool().safe_run({"expression": "你好啊"})
        assert result.ok is False
        assert "不支持" in result.error or "无法" in result.error


# --------------------------------------------------------------------------- #
# 当前时间
# --------------------------------------------------------------------------- #
class TestCurrentTime:
    def test_formats(self) -> None:
        tool = CurrentTimeTool(now_provider=lambda: dt.datetime(2024, 5, 1, 9, 30, 15))
        assert "2024-05-01" in tool.safe_run({"format": "date"}).content
        assert "09:30:15" in tool.safe_run({"format": "time"}).content
        full = tool.safe_run({})
        assert "星期三" in full.content
        assert full.metadata["weekday_index"] == 2

    def test_offset_hours(self) -> None:
        tool = CurrentTimeTool(
            now_provider=lambda: dt.datetime(2024, 5, 1, 1, 0, 0, tzinfo=dt.timezone.utc)
        )
        result = tool.safe_run({"offset_hours": 8})
        assert result.metadata["time"].startswith("09:00")

    def test_invalid_format_is_rejected_by_schema(self) -> None:
        """format 是枚举参数：非法取值在调用前就被拦下（附用法提示）。"""
        tool = CurrentTimeTool(now_provider=lambda: dt.datetime(2024, 5, 1, 9, 0, 0))
        result = tool.safe_run({"format": "unknown"})
        assert result.ok is False
        assert "format" in result.error
        assert "full" in result.content


# --------------------------------------------------------------------------- #
# 关键词提取
# --------------------------------------------------------------------------- #
class TestKeywordExtract:
    def test_extracts_meaningful_keywords(self) -> None:
        text = (
            "本文提出一种基于注意力机制的图像分类方法。注意力机制能够突出关键区域，"
            "在 ImageNet 数据集上，该方法的准确率达到 85.2%。"
        )
        keywords = [item["keyword"] for item in extract_keywords(text, top_k=6)]
        assert any("注意力" in word for word in keywords)
        assert any(word == "imagenet" for word in keywords)

    def test_tool_accepts_question(self) -> None:
        tool = KeywordExtractTool()
        result = tool.safe_run({"question": "扩散模型的采样速度为什么慢？"})
        assert result.ok is True
        assert result.metadata["source"] == "question"
        assert any("扩散" in word for word in result.metadata["keyword_texts"])

    def test_top_k_is_respected(self) -> None:
        result = KeywordExtractTool().safe_run({"text": "注意力 机制 图像 分类 扩散 模型 采样", "top_k": 3})
        assert len(result.metadata["keywords"]) == 3

    def test_missing_input_fails(self) -> None:
        result = KeywordExtractTool().safe_run({})
        assert result.ok is False and "至少要给一个" in result.error

    def test_empty_text_fails(self) -> None:
        result = KeywordExtractTool().safe_run({"text": "。。。，。"})
        assert result.ok is False

    def test_longer_terms_preferred_over_substrings(self) -> None:
        words = [item["keyword"] for item in extract_keywords("注意力机制 注意力机制 注意力机制", top_k=5)]
        assert words[0] == "注意力机制"


# --------------------------------------------------------------------------- #
# 论文类工具（元信息 / 对比 / 摘要）
# --------------------------------------------------------------------------- #
class TestPaperMetadata:
    def test_extracts_core_fields(self, retriever: FakeRetriever) -> None:
        tool = PaperMetadataTool(retriever)
        result = tool.safe_run({"paper": "attention_is_all_you_need"})
        assert result.ok is True
        fields = result.metadata["fields"]
        assert fields["title"] == "基于注意力机制的图像分类方法研究"
        assert fields["authors"] == "张三、李四、王五"
        assert fields["year"] == "2023"
        assert fields["doi"].startswith("10.1234/jnau.2023.0412")
        assert "ImageNet" in fields["abstract"]
        assert "注意力机制" in fields["keywords"]
        assert result.metadata["evidence"]["title"]

    def test_missing_fields_are_reported_not_invented(self, retriever: FakeRetriever) -> None:
        from src.tools._corpus import list_papers

        paper = list_papers(retriever)[0]
        payload = extract_metadata(paper, fields=["title", "doi"])
        assert set(payload["fields"]) == {"title", "doi"}
        assert payload["missing"] == []
        assert payload["extracted_by"].startswith("heuristic")
        assert payload["evidence"]["doi"]

        # 只抽取更少的字段时，未请求的字段不会出现在结果里（不臆测、不补空）
        partial = extract_metadata(paper, fields=["title"])
        assert set(partial["fields"]) == {"title"}

    def test_lists_papers_when_no_hint(self, retriever: FakeRetriever) -> None:
        """不带 paper 参数时返回论文清单，并显式标记为**失败**（缺必需参数）。

        为什么是 ok=False：实测 7B 模型常漏传 paper，若把"请指定一篇"当成功返回，
        它会反复重调直到 loop_detected，用户拿到空答案。标记失败才能触发
        ReAct 的替代工具/收尾逻辑；清单仍完整返回，便于模型下一轮补参数。
        """
        result = PaperMetadataTool(retriever).safe_run({})
        assert result.ok is False
        assert "paper" in (result.error or "")
        assert result.metadata["count"] == 2
        assert "attention_is_all_you_need.pdf" in result.content

    def test_delegates_to_search_when_called_without_paper(self, retriever: FakeRetriever) -> None:
        """模型漏传 paper 且带上了问题 → 自动委托 kb_search，而不是返回空答案。

        回归背景：Q008「某篇论文的作者是谁，发表在什么期刊」上，7B 模型连续 4 轮调用
        paper_meta 却不传 paper，最终 loop_detected 且答案为空。现在工具会主动委托检索，
        既保证用户拿到基于正文的答案，又在 metadata 里留下委托原因便于追溯。
        """
        from src.tools.base import ToolResult

        class StubSearch:
            def __init__(self) -> None:
                self.queries: list[str] = []

            def run(self, **kwargs):
                self.queries.append(str(kwargs.get("query")))
                return ToolResult(ok=True, content="检索结果：作者为陈俊楠、王海光。",
                                  metadata={"hits": 3})

        stub = StubSearch()
        tool = PaperMetadataTool(retriever, search_tool=stub)
        result = tool.safe_run({"question": "小麦三种叶部病害检测这篇论文的作者是谁？"})

        assert result.ok is True
        assert stub.queries, "应当委托检索并传入原始问题"
        assert "陈俊楠" in result.content
        assert result.metadata.get("delegated_from") == "paper_meta"
        assert "delegation_reason" in result.metadata

    def test_ambiguous_hint_asks_for_precision(self, retriever: FakeRetriever) -> None:
        result = PaperMetadataTool(retriever).safe_run({"paper": "模型"})
        assert result.ok is False
        assert "不唯一" in result.error or "匹配" in result.error

    def test_unknown_paper_lists_available(self, retriever: FakeRetriever) -> None:
        result = PaperMetadataTool(retriever).safe_run({"paper": "完全不存在的论文名"})
        assert result.ok is False
        assert "attention_is_all_you_need.pdf" in result.error

    def test_empty_index_fails_with_actionable_hint(self) -> None:
        result = PaperMetadataTool(FakeRetriever([])).safe_run({})
        assert result.ok is False and "知识库中没有论文" in result.error

    def test_fields_filter_limits_output(self, retriever: FakeRetriever) -> None:
        result = PaperMetadataTool(retriever).safe_run(
            {"paper": "attention_is_all_you_need", "fields": ["title", "year"]}
        )
        assert set(result.metadata["fields"]) == {"title", "year"}


class TestPaperCompare:
    def test_default_aspects_table(self, retriever: FakeRetriever) -> None:
        tool = PaperCompareTool(retriever)
        result = tool.safe_run({
            "paper_a": "attention_is_all_you_need.pdf",
            "paper_b": "diffusion_models_survey.pdf",
        })
        assert result.ok is True
        assert "| 维度 |" in result.content
        assert result.metadata["aspects"] == ["研究方法", "数据集", "实验结果"]
        assert "注意力" in result.content

    def test_evidence_has_page_numbers(self, retriever: FakeRetriever) -> None:
        result = PaperCompareTool(retriever).safe_run({
            "paper_a": "attention_is_all_you_need.pdf",
            "paper_b": "diffusion_models_survey.pdf",
            "aspects": ["数据集"],
        })
        rows = result.metadata["rows"]
        assert rows and any(item["page"] for item in rows[0]["a"] + rows[0]["b"])

    def test_same_paper_is_rejected(self, retriever: FakeRetriever) -> None:
        result = PaperCompareTool(retriever).safe_run({
            "paper_a": "attention_is_all_you_need.pdf",
            "paper_b": "attention_is_all_you_need.pdf",
        })
        assert result.ok is False and "同一篇" in result.error

    def test_llm_summary_is_appended(self, retriever: FakeRetriever) -> None:
        class ScriptedLLM:
            name = "scripted"

            def generate(self, messages, **kwargs: Any):
                from src.generation.llm_client import GenerationOutput

                return GenerationOutput(text="- 方法：A 用注意力，B 用扩散。", model="scripted",
                                        prompt_tokens=100, completion_tokens=20)

        tool = PaperCompareTool(retriever, llm=ScriptedLLM())
        result = tool.safe_run({
            "paper_a": "attention_is_all_you_need.pdf",
            "paper_b": "diffusion_models_survey.pdf",
        })
        assert result.metadata["llm"]["used"] is True
        assert "综合对比" in result.content

    def test_llm_failure_degrades_to_evidence_table(self, retriever: FakeRetriever) -> None:
        class BrokenLLM:
            name = "broken"

            def generate(self, messages, **kwargs: Any):
                raise RuntimeError("服务不可用")

        tool = PaperCompareTool(retriever, llm=BrokenLLM())
        result = tool.safe_run({
            "paper_a": "attention_is_all_you_need.pdf",
            "paper_b": "diffusion_models_survey.pdf",
        })
        assert result.ok is True                     # 证据表仍然可用
        assert result.metadata["llm"]["used"] is False
        assert "已保留证据表" in result.content


class TestStructuredSummarizer:
    def test_four_sections_present(self, retriever: FakeRetriever) -> None:
        result = StructuredSummarizerTool(retriever).safe_run({"paper": "attention_is_all_you_need"})
        assert result.ok is True
        for section in ("背景", "方法", "结果", "结论"):
            assert f"## {section}" in result.content

    def test_inline_text_mode(self) -> None:
        text = (
            "随着深度学习的发展，图像分类面临小目标识别困难的挑战。"
            "本文提出一种多尺度注意力模块，嵌入 ResNet-50 主干网络。"
            "实验结果表明，所提方法的 Top-1 准确率达到 85.2%，相比基线提升 2.3 个百分点。"
            "结论：所提方法有效，未来工作将进一步扩展到目标检测任务。"
        )
        result = StructuredSummarizerTool().safe_run({"text": text})
        assert result.ok is True
        assert result.metadata["source"] == "(inline text)"
        assert "85.2%" in result.content

    def test_missing_paper_argument_asks_for_it(self, retriever: FakeRetriever) -> None:
        result = StructuredSummarizerTool(retriever).safe_run({})
        assert result.ok is False and "未指定论文" in result.error

    def test_unknown_paper_lists_candidates(self, retriever: FakeRetriever) -> None:
        result = StructuredSummarizerTool(retriever).safe_run({"paper": "不存在的论文"})
        assert result.ok is False and "没有匹配" in result.error

    def test_sections_without_evidence_are_marked(self) -> None:
        result = StructuredSummarizerTool().safe_run({"text": "注意力机制是一种加权求和的机制。"})
        assert result.ok is True
        assert "证据不足" in result.content or result.metadata["empty_sections"]

    def test_llm_summary_path(self, retriever: FakeRetriever) -> None:
        class ScriptedLLM:
            name = "scripted"

            def generate(self, messages, **kwargs: Any):
                from src.generation.llm_client import GenerationOutput

                return GenerationOutput(text="背景：xxx\n方法：yyy\n结果：zzz\n结论：www",
                                        model="scripted", prompt_tokens=500, completion_tokens=60)

        result = StructuredSummarizerTool(retriever, llm=ScriptedLLM()).safe_run(
            {"paper": "attention_is_all_you_need"}
        )
        assert result.metadata["llm"]["used"] is True
        assert "模型归纳摘要" in result.content

    def test_llm_failure_is_reported(self, retriever: FakeRetriever) -> None:
        class BrokenLLM:
            name = "broken"

            def generate(self, messages, **kwargs: Any):
                raise RuntimeError("超时")

        result = StructuredSummarizerTool(retriever, llm=BrokenLLM()).safe_run(
            {"paper": "attention_is_all_you_need"}
        )
        assert result.ok is True
        assert result.metadata["llm"]["used"] is False
        assert "LLM 摘要生成失败" in result.content


# --------------------------------------------------------------------------- #
# 知识库检索与联网搜索
# --------------------------------------------------------------------------- #
class TestKbSearch:
    def test_answer_mode_returns_citations(self) -> None:
        tool = KnowledgeBaseSearchTool(FakePipeline())
        result = tool.safe_run({"query": "ViT 的 patch 多大"})
        assert result.ok is True
        assert "16×16" in result.content
        assert result.metadata["citations"][0]["label"] == "attention.pdf 第 3 页"
        assert result.metadata["metrics"]["total_tokens"] == 840

    def test_context_mode_skips_generation(self) -> None:
        pipeline = FakePipeline([
            Chunk.create("ViT 把图像切成 16×16 的 patch 后送入 Transformer。",
                         doc_id="d1", source="attention.pdf", page=3, index=0)
        ])
        tool = KnowledgeBaseSearchTool(pipeline)
        result = tool.safe_run({"query": "patch", "mode": "context"})
        assert result.ok is True
        assert result.metadata["mode"] == "context"
        assert pipeline.questions == []              # 没有走生成
        assert result.metadata["hits"][0]["page"] == 3

    def test_context_mode_empty_index_explains(self) -> None:
        result = KnowledgeBaseSearchTool(FakePipeline()).safe_run(
            {"query": "不存在的内容 xyz", "mode": "context"}
        )
        assert result.ok is True and "没有检索到" in result.content

    def test_invalid_mode_rejected(self) -> None:
        result = KnowledgeBaseSearchTool(FakePipeline()).safe_run({"query": "x", "mode": "chat"})
        assert result.ok is False and "mode" in result.error

    def test_empty_query_rejected(self) -> None:
        result = KnowledgeBaseSearchTool(FakePipeline()).safe_run({"query": "  "})
        assert result.ok is False

    def test_pipeline_factory_failure_marks_unavailable(self) -> None:
        def broken_factory():
            raise RuntimeError("没有索引文件")

        tool = KnowledgeBaseSearchTool(pipeline_factory=broken_factory)
        assert tool.is_available() is True           # 首次调用前不做判断
        result = tool.safe_run({"query": "x"})
        assert result.ok is False and "RAG 链路构造失败" in result.error
        assert tool.is_available() is False

    def test_session_id_is_injected_via_context_parameters(self) -> None:
        tool = KnowledgeBaseSearchTool(FakePipeline())
        assert "session_id" in tool.context_parameters

    # ------------------------------------------------------------------ #
    # 方案一：检索不对口 → 明确要求模型"坦白 + 引导"，而不是把素材当答案
    # ------------------------------------------------------------------ #
    def test_low_relevance_answer_mode_asks_model_to_be_honest(self) -> None:
        """相关度低于阈值时，Observation 里必须带"不要当答案"的指示与候选文档。

        实测踩坑：问「这篇论文的局限性是什么？」，命中只是"校报模板"里的摘要格式
        要求（相关度 0.90/0.77），1.5B 却续写成"这篇论文的局限性包括：题名要准确…"。
        """
        pipeline = FakePipeline(degraded=True)
        pipeline.ask = _low_relevance_ask(pipeline.ask)      # 让 top_score 掉到阈值以下
        tool = KnowledgeBaseSearchTool(pipeline)
        result = tool.safe_run({"query": "这篇论文的局限性是什么？"})

        assert result.ok is True                              # 工具本身不算失败
        assert result.metadata["low_relevance"] is True
        assert "相关性不高" in result.content
        assert "不要" in result.content or "请**不要**" in result.content
        assert "attention.pdf" in result.metadata["low_relevance_hint"]["candidates"]

    def test_high_relevance_answer_mode_has_no_warning(self) -> None:
        pipeline = FakePipeline()
        pipeline.ask = _scored_ask(pipeline.ask, 0.997)      # 对口命中
        tool = KnowledgeBaseSearchTool(pipeline)
        result = tool.safe_run({"query": "ViT 的 patch 多大"})
        assert result.metadata.get("low_relevance") is None
        assert "相关性不高" not in result.content

    def test_low_relevance_context_mode_also_warns(self) -> None:
        pipeline = FakePipeline([
            Chunk.create("论文撰写要求：题名要准确精炼；摘要需包含研究目的、方法、结果、"
                         "结论四要素；本刊不接收讨论方法局限性的纯综述稿。",
                         doc_id="d1", source="南农大校报模板.pdf", page=1, index=0)
        ])
        pipeline.retriever = _scored_retriever(pipeline.retriever, 0.71)
        tool = KnowledgeBaseSearchTool(pipeline)
        result = tool.safe_run({"query": "局限性", "mode": "context"})
        assert result.metadata["low_relevance"] is True
        assert "本地知识库中未找到" in result.content


def _scored_ask(original, score: float):
    """把 FakePipeline.ask 包一层：把相关度统一设为指定值。"""

    def wrapped(question: str, **kwargs: Any):
        answer = original(question, **kwargs)
        answer.metrics.top_score = score
        for citation in answer.citations:
            citation.score = score
        if answer.retrieval is not None:
            answer.retrieval.top_score = score
            for hit in answer.retrieval.hits:
                hit.score = score
        return answer

    return wrapped


def _low_relevance_ask(original):
    """相关度压到阈值以下，模拟"检索不对口"。"""
    return _scored_ask(original, 0.74)


def _scored_retriever(original, score: float):
    """把 retrieve() 的分数统一设为指定值（context 模式没有生成阶段）。"""

    class Wrapped:
        def __init__(self, inner) -> None:
            self._inner = inner

        def __getattr__(self, name: str):
            return getattr(self._inner, name)

        def retrieve(self, query: str, top_n: Optional[int] = None):
            result = (self._inner.retrieve(query, top_n=top_n) if top_n
                      else self._inner.retrieve(query))
            result.top_score = score
            for hit in result.hits:
                hit.score = score
            return result

    return Wrapped(original)


class TestWebSearch:
    def test_disabled_tool_is_unavailable(self) -> None:
        tool = WebSearchTool(enabled=False)
        assert tool.is_available() is False
        assert "关闭" in tool.unavailable_reason()
        result = tool.safe_run({"query": "大模型最新进展"})
        assert result.ok is False and "工具不可用" in result.error

    def test_offline_environment_reports_unavailable(self, monkeypatch) -> None:
        import socket

        def no_connection(*args: Any, **kwargs: Any):
            raise OSError("network unreachable")

        monkeypatch.setattr(socket, "create_connection", no_connection)
        tool = WebSearchTool()
        assert tool.is_available() is False
        assert "DuckDuckGo" in tool.unavailable_reason()

    def test_http_failure_suggests_kb_search(self, monkeypatch) -> None:
        import urllib.request

        tool = WebSearchTool()
        monkeypatch.setattr(tool, "_network_ok", lambda: True)

        def boom(*args: Any, **kwargs: Any):
            raise OSError("connection reset")

        monkeypatch.setattr(urllib.request, "urlopen", boom)
        monkeypatch.setattr(tool, "_search_with_package", lambda query, limit: [])
        result = tool.safe_run({"query": "test"})
        assert result.ok is False
        assert "kb_search" in result.error

    def test_html_parser_extracts_results(self) -> None:
        from src.tools.web_search import _SnippetAwareParser, _decode_ddg_url

        html = """
        <div class="result">
          <a rel="nofollow" class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2Fpaper">ViT 论文</a>
          <a class="result__snippet">Vision Transformer 把图像切成 patch。</a>
        </div>
        """
        parser = _SnippetAwareParser()
        parser.feed(html)
        assert parser.results[0]["title"] == "ViT 论文"
        assert _decode_ddg_url(parser.results[0]["url"]) == "https://example.com/paper"


class TestToolIntegration:
    """端到端：注册表 → 工具 → 结果（不依赖网络与模型）。"""

    def test_registry_runs_calculator_and_time(self) -> None:
        registry = build_default_registry(include_web_search=False)
        assert registry.run("calculator", {"expression": "12*12"}).content.endswith("144")
        assert registry.run("current_time", {}).ok is True

    def test_registry_observation_for_unknown_tool(self) -> None:
        registry = build_default_registry(include_web_search=False)
        result, observation = registry.observation_for("nope", {})
        assert result.ok is False and "可用工具" in observation

    def test_tools_report_usage_hint_on_bad_arguments(self) -> None:
        registry = build_default_registry(include_web_search=False)
        result = registry.run("calculator", {"expression": "1+"})
        assert result.ok is False
        assert "calculator" in result.content

    def test_registry_dispatch_to_paper_tools(self, retriever: FakeRetriever) -> None:
        registry = build_default_registry(retriever=retriever, include_web_search=False)
        result = registry.run("paper_meta", {"paper": "diffusion"})
        assert result.ok is True
        assert "扩散模型" in result.content
