"""模块二 · RAG 生成层对外导出入口。

用法::

    from src.generation import build_pipeline

    pipeline = build_pipeline(store_directory="data/vectorstore")
    answer = pipeline.ask("这篇论文用了什么数据集？")
    print(answer.answer)
    for citation in answer.citations:
        print(f"  [{citation.index}] {citation.label()}")
"""

from src.generation.cache import CacheEntry, SemanticCache, index_fingerprint
from src.generation.citation import (
    CitationReport,
    build_citations,
    citation_footnote,
    is_thin_snippet,
    parse_citation_indices,
    realign_citations,
    resolve_citations,
    strip_citation_markers,
    validate_citations,
)
from src.generation.llm_client import (
    BaseLLMClient,
    ExtractiveGenerator,
    GenerationOutput,
    GenerationState,
    LLMError,
    NoopClient,
    OllamaClient,
    OpenAICompatClient,
    TransformersLLMClient,
    build_llm_client,
)
from src.generation.logging_utils import (
    QualityReport,
    RequestLog,
    RequestLogger,
    export_report,
    summarize_logs,
)
from src.generation.prompts import (
    PROMPT_VERSION,
    SYSTEM_PROMPT,
    TEMPLATE_CATALOG,
    BuiltPrompt,
    ContextBuildResult,
    build_context,
    build_degraded_prompt,
    build_qa_prompt,
)
from src.generation.rag_chain import (
    RagConfig,
    RagPipeline,
    StreamEvent,
    auto_low_threshold,
    build_pipeline,
)

__all__ = [
    # 主链路
    "RagPipeline", "RagConfig", "StreamEvent", "build_pipeline", "auto_low_threshold",
    # Prompt
    "SYSTEM_PROMPT", "PROMPT_VERSION", "TEMPLATE_CATALOG",
    "BuiltPrompt", "ContextBuildResult", "build_context",
    "build_qa_prompt", "build_degraded_prompt",
    # 引用
    "build_citations", "resolve_citations", "validate_citations",
    "realign_citations", "is_thin_snippet",
    "parse_citation_indices", "strip_citation_markers", "citation_footnote",
    "CitationReport",
    # LLM
    "BaseLLMClient", "OllamaClient", "OpenAICompatClient", "TransformersLLMClient",
    "ExtractiveGenerator", "NoopClient", "build_llm_client",
    "GenerationOutput", "GenerationState", "LLMError",
    # 缓存
    "SemanticCache", "CacheEntry", "index_fingerprint",
    # 日志
    "RequestLogger", "RequestLog", "QualityReport", "summarize_logs", "export_report",
]
