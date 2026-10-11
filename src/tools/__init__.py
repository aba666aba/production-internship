"""模块三 · 工具集对外导出入口。

8 个已注册可调用的工具（对应方案 5.3.2 + 5.3.3 路由实验所需的计算器）：

==============  ====================  =========================================
工具名           类                     说明
==============  ====================  =========================================
kb_search       KnowledgeBaseSearch   封装模块二 RAG 引擎，Agent 最核心的工具
paper_meta      PaperMetadata         标题/作者/年份/DOI/摘要/关键词
paper_compare   PaperCompare          两篇论文的方法·数据集·结果对照
keyword_extract KeywordExtract        关键词抽取（离线 tf×长度×位置）
summarizer      StructuredSummarizer  背景-方法-结果-结论 四段式摘要
current_time    CurrentTime           当前时间（路由实验的"不走检索"用例）
calculator      Calculator            数学计算（路由实验的"省 80% Token"用例）
web_search      WebSearch             联网搜索（可选，离线自动不可用）
==============  ====================  =========================================

典型用法::

    from src.tools import build_default_registry

    registry = build_default_registry(pipeline=pipeline)   # 复用已有 RAG 链路
    result = registry.run("calculator", {"expression": "3.14*2.56"})
    print(result.content)
"""

from src.tools.base import (
    MAX_OBSERVATION_CHARS,
    BaseTool,
    ToolError,
    ToolRegistry,
    ToolResult,
    validate_object,
)
from src.tools.calculator import CalculatorTool, evaluate_expression, normalize_expression
from src.tools.current_time import CurrentTimeTool
from src.tools.kb_search import KnowledgeBaseSearchTool
from src.tools.keyword_extract import KeywordExtractTool, extract_keywords
from src.tools.paper_compare import PaperCompareTool
from src.tools.paper_meta import SUPPORTED_FIELDS, PaperMetadataTool
from src.tools.summarizer import StructuredSummarizerTool
from src.tools.web_search import WebSearchTool

#: 默认注册表的工具名（顺序即 Prompt 中的展示顺序）
DEFAULT_TOOL_NAMES = (
    "kb_search",
    "paper_meta",
    "paper_compare",
    "keyword_extract",
    "summarizer",
    "current_time",
    "calculator",
    "web_search",
)

__all__ = [
    # 基类与注册表
    "BaseTool", "ToolResult", "ToolError", "ToolRegistry",
    "validate_object", "MAX_OBSERVATION_CHARS",
    # 工具
    "KnowledgeBaseSearchTool", "PaperMetadataTool", "PaperCompareTool",
    "KeywordExtractTool", "StructuredSummarizerTool", "CurrentTimeTool",
    "WebSearchTool", "CalculatorTool",
    # 辅助函数
    "extract_keywords", "evaluate_expression", "normalize_expression",
    "SUPPORTED_FIELDS", "DEFAULT_TOOL_NAMES", "build_default_registry",
]


def build_default_registry(
    *,
    pipeline: object = None,
    retriever: object = None,
    llm: object = None,
    enable_llm: bool = False,
    include_web_search: bool = True,
    web_search: object = None,
    registry: ToolRegistry = None,
) -> ToolRegistry:
    """构造默认工具注册表。

    Args:
        pipeline: 模块二的 :class:`~src.generation.RagPipeline`；
            ``kb_search`` 直接封装它（不重复加载模型与索引）。
        retriever: 检索器；缺省时从 ``pipeline.retriever`` 取，
            仍为空则由论文类工具按全局配置自行构造。
        llm: LLM 客户端，供 ``paper_compare`` / ``summarizer`` 做模型归纳。
        enable_llm: 为 True 且未传 ``llm`` 时，按全局配置构造一个客户端
            （会探测 Ollama 服务，离线环境下会退化为抽取式后端）。
        include_web_search: 是否注册联网搜索工具（离线环境可关掉）。
        web_search: 直接注入自定义的联网搜索工具（测试用）。
        registry: 传入已有的注册表则在其上追加，而不是新建。

    Returns:
        已注册好工具的 :class:`~src.tools.base.ToolRegistry`。
    """
    target = registry or ToolRegistry()
    if retriever is None and pipeline is not None:
        retriever = getattr(pipeline, "retriever", None)

    if enable_llm and llm is None:
        from src.generation import build_llm_client

        llm = build_llm_client()

    kb_tool = KnowledgeBaseSearchTool(pipeline)
    target.register(kb_tool, replace=True)
    # 把 kb_search 交给 paper_meta：模型误用元信息工具（常忘记传 paper）时，
    # 工具可自动委托检索，保证用户仍拿到基于正文的答案，而不是空回答。
    target.register(PaperMetadataTool(retriever, search_tool=kb_tool), replace=True)
    target.register(PaperCompareTool(retriever, llm=llm), replace=True)
    target.register(KeywordExtractTool(), replace=True)
    target.register(StructuredSummarizerTool(retriever, llm=llm), replace=True)
    target.register(CurrentTimeTool(), replace=True)
    target.register(CalculatorTool(), replace=True)
    if include_web_search:
        target.register(web_search or WebSearchTool(), replace=True)
    return target
