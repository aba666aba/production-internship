"""模块一 5.1.2 · 文本分块策略（fixed / recursive / semantic）。"""

from src.ingestion.splitters.strategies import (
    ATOMIC_PATTERNS,
    RECURSIVE_SEPARATORS,
    SPLITTERS,
    SplitStats,
    compare_strategies,
    split_document,
    split_documents,
    split_fixed,
    split_recursive,
    split_semantic,
)

__all__ = [
    "split_document", "split_documents", "compare_strategies",
    "split_fixed", "split_recursive", "split_semantic",
    "SplitStats", "SPLITTERS", "RECURSIVE_SEPARATORS", "ATOMIC_PATTERNS",
]
