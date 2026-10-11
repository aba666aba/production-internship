"""模块一 · 混合检索与重排序层的对外导出入口。

用法::

    from src.retrieval import build_index, build_retriever

    # 建索引
    indexer, stats = build_index(["data/raw"], strategy="recursive", chunk_size=512)
    print(stats.summary())

    # 检索（三档对比配置）
    retriever = build_retriever(preset="hybrid_rerank", store_directory="data/vectorstore")
    retriever.load("data/vectorstore")
    result = retriever.retrieve("这篇论文用了什么数据集？")
"""

from src.retrieval.bm25 import BM25Index, build_bm25_index
from src.retrieval.embeddings import (
    CachedEmbedder,
    Embedder,
    HashEmbedder,
    OllamaEmbedder,
    OpenAICompatEmbedder,
    SentenceTransformerEmbedder,
    TransformersEmbedder,
    device_report,
    ensure_hf_mirror,
    get_embedder,
    model_available_locally,
    known_embedding_dimension,
    ollama_available,
    ollama_model_installed,
    resolve_device,
    sentence_transformers_available,
    transformers_available,
)
from src.retrieval.hybrid import (
    PRESETS,
    HybridRetriever,
    RetrievalConfig,
    build_retriever,
)
from src.retrieval.indexer import IndexStats, Indexer, build_index, content_hash
from src.retrieval.mmr import DEFAULT_LAMBDA as MMR_DEFAULT_LAMBDA
from src.retrieval.mmr import maximal_marginal_relevance
from src.retrieval.metrics import (
    RetrievalMetrics,
    compare_metrics,
    evaluate_queries,
    hit_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)
from src.retrieval.reranker import (
    BaseReranker,
    LexicalReranker,
    NoopReranker,
    SentenceTransformerReranker,
    TransformersCrossEncoderReranker,
    build_reranker,
)
from src.retrieval.rrf import (
    RRF_K_DEFAULT,
    dedupe_hits,
    format_contributions,
    reciprocal_rank_fusion,
    weighted_score_fusion,
)
from src.retrieval.vector_store import (
    BaseVectorStore,
    ChromaVectorStore,
    FaissVectorStore,
    NumpyVectorStore,
    StoreStats,
    build_vector_store,
    normalize_vectors,
)

__all__ = [
    # 检索管道
    "HybridRetriever", "RetrievalConfig", "build_retriever", "PRESETS",
    # 索引
    "maximal_marginal_relevance", "MMR_DEFAULT_LAMBDA",
    "Indexer", "IndexStats", "build_index", "content_hash",
    # 向量库
    "BaseVectorStore", "NumpyVectorStore", "FaissVectorStore", "ChromaVectorStore",
    "build_vector_store", "normalize_vectors", "StoreStats",
    # Embedding
    "Embedder", "HashEmbedder", "SentenceTransformerEmbedder", "TransformersEmbedder",
    "OllamaEmbedder", "OpenAICompatEmbedder", "CachedEmbedder", "get_embedder",
    "ollama_available", "ollama_model_installed",
    "sentence_transformers_available", "transformers_available",
    "resolve_device", "device_report", "ensure_hf_mirror", "model_available_locally",
    "known_embedding_dimension",
    # BM25 / RRF
    "BM25Index", "build_bm25_index",
    "reciprocal_rank_fusion", "weighted_score_fusion", "dedupe_hits",
    "format_contributions", "RRF_K_DEFAULT",
    # 重排
    "BaseReranker", "NoopReranker", "SentenceTransformerReranker",
    "TransformersCrossEncoderReranker", "LexicalReranker", "build_reranker",
    # 指标
    "RetrievalMetrics", "evaluate_queries", "compare_metrics",
    "hit_at_k", "reciprocal_rank", "recall_at_k", "precision_at_k", "ndcg_at_k",
]
