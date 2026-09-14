"""模块二 5.2.1 · Prompt 模板。"""

from src.generation.prompts.templates import (
    DEGRADED_TEMPLATE,
    PROMPT_VERSION,
    QA_TEMPLATE,
    SYSTEM_PROMPT,
    TEMPLATE_CATALOG,
    BuiltPrompt,
    ContextBuildResult,
    build_context,
    build_degraded_prompt,
    build_qa_prompt,
    clean_context_text,
    format_context_block,
)

__all__ = [
    "SYSTEM_PROMPT", "QA_TEMPLATE", "DEGRADED_TEMPLATE", "PROMPT_VERSION",
    "TEMPLATE_CATALOG", "BuiltPrompt", "ContextBuildResult",
    "build_context", "build_qa_prompt", "build_degraded_prompt",
    "format_context_block", "clean_context_text",
]
