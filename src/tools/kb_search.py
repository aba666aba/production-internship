"""知识库检索工具（方案 5.3.2 第 1 项）—— Agent 最核心的工具。

直接封装模块二的 RAG 引擎（``src.generation.RagPipeline``），
**不重写任何检索或生成逻辑**，只做两件事：

1. 把 Agent 的自然语言子问题翻译成一次 RAG 调用；
2. 把答案与引用整理成结构化 ``metadata``，供 Agent 后续比较、
   以及前端轨迹树/可观测层消费。

两种模式（对应"省 Token"的实验设计）：

============  ======================================================
模式           行为
============  ======================================================
``answer``    走完整 RAG 链路（检索 + 生成），返回带 ``[n]`` 引用的答案
``context``   只检索、不生成，返回原始片段 —— 只需要证据、不需要成段
              回答时更省 Token（也避免了生成层的额外延迟）
============  ======================================================
"""

from __future__ import annotations

import os
import re
import threading
from typing import Any, Callable, Dict, List, Optional

from src.tools.base import BaseTool, ToolError, ToolResult

MAX_CONTEXT_SNIPPET = 320

#: 判定"检索与问题不对口"的默认阈值（重排分/余弦相似度口径，0~1）。
#: 实测分布：对口问题 top-1 通常 ≥0.99（卷积神经网络结构特性 0.9992、NFL 定理 0.9959），
#: 不对口问题明显更低（"这篇论文的局限性" 0.9057/0.77、"局限性" 0.71）。
#: 取 0.95：既能放行真命中，又能拦住"话题沾边但答不了问题"的弱命中
#: （实测弱命中会把模型引向"校报模板"里的摘要格式要求）。
#: 可用环境变量 KB_LOW_RELEVANCE_SCORE 覆盖。
DEFAULT_LOW_RELEVANCE_SCORE = 0.95

#: 过泛问句的判定：极短、且没有具体对象（无书名号/引号/英数/「这那哪」等指代）
_VAGUE_QUERY_MAX_CHARS = 6
_VAGUE_QUERY_SPECIFIC = re.compile(r"[《》“”\"'A-Za-z0-9「」]|(这|那|哪)(篇|个|本|章|节|张|块)")


def low_relevance_threshold() -> float:
    """低相关阈值（读环境变量，缺省 0.90）。"""
    raw = os.environ.get("KB_LOW_RELEVANCE_SCORE", "").strip()
    if not raw:
        return DEFAULT_LOW_RELEVANCE_SCORE
    try:
        return float(raw)
    except ValueError:
        return DEFAULT_LOW_RELEVANCE_SCORE


def is_vague_query(query: str) -> bool:
    text = (query or "").strip()
    if not text or len(text) > _VAGUE_QUERY_MAX_CHARS:
        return False
    return not _VAGUE_QUERY_SPECIFIC.search(text)


def _is_low_relevance(top_score: float) -> bool:
    """检索最高分是否低于"对口"阈值。"""
    return float(top_score or 0.0) < low_relevance_threshold()


def _default_pipeline_factory() -> Any:
    """按全局配置构造 RAG 链路（延迟到首次调用，避免 import 时就加载模型）。"""
    from src.config import settings
    from src.generation import build_pipeline

    return build_pipeline(
        store_directory=str(settings.vector_store_dir),
        preset=settings.retrieval.preset,
        llm_model=settings.model.llm_model,
        embedder_model=settings.model.embedding_model,
    )


class KnowledgeBaseSearchTool(BaseTool):
    """在本地论文知识库中检索并回答（RAG）。"""

    name = "kb_search"
    description = (
        "在本地论文知识库中检索并回答问题，返回带 [n] 引用来源（文档名 + 页码）的答案。"
        "凡涉及论文内容、方法、数据集、实验结果的提问都应先用本工具。"
        "mode=answer 返回成段答案，mode=context 只返回原始片段（更省 Token）。"
    )
    parameters = {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "要检索的问题。写具体的名词短语或问句效果最好。",
            },
            "mode": {
                "type": "string",
                "enum": ["answer", "context"],
                "description": "answer=生成带引用的答案（默认）；context=只返回检索到的原文片段。",
            },
            "top_n": {
                "type": "integer",
                "description": "context 模式下返回的片段数（默认沿用检索配置，通常 5）。",
            },
        },
        "required": ["query"],
    }
    aliases = {"input": "query", "question": "query", "q": "query", "text": "query"}
    primary_parameter = "query"
    context_parameters = ("session_id",)
    # 同一 pipeline 实例不适合真并发（内部有共享的缓存与回调字段），
    # 用一把锁把单次 ask 串行化，仍允许与其他工具并行
    parallel_safe = True

    def __init__(
        self,
        pipeline: Optional[Any] = None,
        *,
        pipeline_factory: Optional[Callable[[], Any]] = None,
        max_snippet_chars: int = MAX_CONTEXT_SNIPPET,
    ) -> None:
        self._pipeline = pipeline
        self._factory = pipeline_factory or _default_pipeline_factory
        self._max_snippet = max_snippet_chars
        self._lock = threading.Lock()
        self._build_error = ""

    # ------------------------------------------------------------------ #
    @property
    def pipeline(self) -> Any:
        """延迟构造 RAG 链路；构造失败时记录原因并让工具报告不可用。"""
        if self._pipeline is None and not self._build_error:
            try:
                self._pipeline = self._factory()
            except Exception as exc:                 # noqa: BLE001
                self._build_error = f"{type(exc).__name__}: {exc}"
        return self._pipeline

    def attach_pipeline(self, pipeline: Any) -> "KnowledgeBaseSearchTool":
        """注入已构造好的链路（前端/测试复用同一个实例，避免重复加载模型）。"""
        self._pipeline = pipeline
        self._build_error = ""
        return self

    def is_available(self) -> bool:
        if self._pipeline is not None:
            return True
        if self._build_error:
            return False
        return True          # 首次调用时才真正构造

    def unavailable_reason(self) -> str:
        return self._build_error

    def index_size(self) -> int:
        pipeline = self.pipeline
        if pipeline is None:
            return 0
        try:
            return int(pipeline.retriever.store.size)
        except Exception:                            # noqa: BLE001
            return 0

    # ------------------------------------------------------------------ #
    def run(
        self,
        query: str,
        mode: str = "answer",
        top_n: Optional[int] = None,
        session_id: str = "",
        **kwargs: Any,
    ) -> ToolResult:
        query = (query or "").strip()
        if not query:
            raise ToolError("检索问题为空", suggestion="请给出具体的检索问题，例如「ViT 用了多大的 patch？」")

        pipeline = self.pipeline
        if pipeline is None:
            raise ToolError(
                f"RAG 链路构造失败：{self._build_error or '未知原因'}",
                suggestion="请检查 data/vectorstore 索引是否存在，或先运行 python -m eval.scripts.eval_retrieval 建索引。",
            )

        normalized_mode = (mode or "answer").strip().lower()
        if normalized_mode not in {"answer", "context"}:
            raise ToolError(
                f"不支持的 mode：{mode}",
                suggestion="mode 只能取 answer 或 context。",
            )

        if normalized_mode == "context":
            return self._run_context(pipeline, query, top_n, session_id)
        return self._run_answer(pipeline, query, session_id)

    # ------------------------------------------------------------------ #
    def _run_answer(self, pipeline: Any, query: str, session_id: str) -> ToolResult:
        with self._lock:
            answer = pipeline.ask(query, session_id=session_id or "")

        citations: List[Dict[str, Any]] = [c.to_dict() for c in answer.citations]
        hits = list(getattr(answer.retrieval, "hits", []) or [])
        citation_scores = [float(c.get("score") or 0.0) for c in citations]
        metadata: Dict[str, Any] = {
            "mode": "answer",
            "question": answer.question,
            "citations": citations,
            # 引用校验的结构化结果：过去只留在 notices 文本里，Agent 与评测都取不到
            "suspicious": list(getattr(answer, "suspicious", []) or []),
            "citation_stats": {
                "count": len(citations),
                "min_score": round(min(citation_scores), 4) if citation_scores else 0.0,
                "max_score": round(max(citation_scores), 4) if citation_scores else 0.0,
            },
            "top_score": answer.metrics.top_score,
            "hit_count": answer.metrics.hit_count,
            "degraded": answer.degraded,
            "notices": list(answer.notices),
            "metrics": answer.metrics.to_dict(),
            "llm": getattr(pipeline.llm, "name", ""),
            "sources": [
                {
                    "rank": hit.rank,
                    "score": round(hit.score, 4),
                    "source": hit.chunk.source,
                    "page": hit.chunk.page,
                    "preview": hit.chunk.text[:120].replace("\n", " "),
                }
                for hit in hits[:5]
            ],
        }

        lines = [answer.answer.strip() or "（模型未返回内容）"]
        if citations:
            lines.append("")
            lines.append("引用来源：")
            for citation in citations:
                lines.append(f"[{citation['index']}] {citation.get('label') or citation['source']}")
        for notice in answer.notices:
            lines.append(f"（提示：{notice}）")

        # 方案一：检索不对口时，明确指示模型"坦白 + 引导"，而不是把素材清单当答案
        low_relevance = _is_low_relevance(answer.metrics.top_score)
        if low_relevance:
            highlight = "、".join(
                f"{item['source'].rsplit(chr(92), 1)[-1].rsplit('/', 1)[-1]}"
                f"（第 {item['page']} 页）"
                for item in metadata["sources"][:3]
            )
            metadata["low_relevance"] = True
            metadata["low_relevance_hint"] = {
                "top_score": round(float(answer.metrics.top_score), 4),
                "threshold": low_relevance_threshold(),
                "candidates": highlight,
            }
            lines.append("")
            lines.append(
                "（重要提示：检索到的资料与问题相关性不高"
                f"（最高相关度 {answer.metrics.top_score:.2f}，低于 "
                f"{low_relevance_threshold():.2f} 阈值）。"
                "请**不要**把上面的素材清单当作答案，而是如实告知："
                "本地知识库中未找到直接依据；再说明你可能想问的是哪一个"
                f"（命中的文档是：{highlight or '无'}），或请用户补充更具体的对象"
                "（哪篇论文 / 哪个方法 / 哪个概念的什么方面）。）"
            )

        return ToolResult(
            ok=True,
            content="\n".join(lines),
            metadata=metadata,
            error="",
        )

    def _run_context(
        self, pipeline: Any, query: str, top_n: Optional[int], session_id: str
    ) -> ToolResult:
        retriever = pipeline.retriever
        with self._lock:
            retrieval = retriever.retrieve(query, top_n=top_n) if top_n else retriever.retrieve(query)

        if retrieval.is_empty:
            return ToolResult(
                ok=True,
                content=(
                    f"知识库中没有检索到与「{query}」相关的片段。\n"
                    "可能原因：知识库为空，或问题用词与文献差异过大。"
                ),
                metadata={
                    "mode": "context",
                    "question": query,
                    "hits": [],
                    "top_score": 0.0,
                    "latency_ms": round(retrieval.latency_ms, 1),
                    "index_size": self.index_size(),
                },
            )

        lines: List[str] = [f"检索到 {len(retrieval.hits)} 个相关片段（query={query}）：", ""]
        hits_payload: List[Dict[str, Any]] = []
        for hit in retrieval.hits:
            snippet = hit.chunk.text.strip().replace("\n", " ")
            if len(snippet) > self._max_snippet:
                snippet = snippet[: self._max_snippet] + "…"
            source = hit.chunk.source.rsplit("/", 1)[-1].rsplit("\\", 1)[-1] or hit.chunk.source
            location = f"{source} 第 {hit.chunk.page} 页" if hit.chunk.page else source
            lines.append(f"[{hit.rank}] {location}（score={hit.score:.4f}）：{snippet}")
            hits_payload.append(
                {
                    "rank": hit.rank,
                    "score": round(hit.score, 4),
                    "source": hit.chunk.source,
                    "page": hit.chunk.page,
                    "chunk_id": hit.chunk.chunk_id,
                    "snippet": snippet,
                }
            )

        # 方案一（context 模式同样适用）：不对口时给出"坦白 + 引导"的指示。
        # context 模式本来就是返回素材，模型很容易把它当答案 —— 实测问「局限性」
        # 时模型直接把"南农大校报模板 第 1 页"的片段当作回答吐给用户。
        low_relevance = _is_low_relevance(retrieval.top_score)
        if low_relevance:
            names = []
            for hit in retrieval.hits[:3]:
                name = hit.chunk.source.rsplit("/", 1)[-1].rsplit("\\", 1)[-1]
                if name not in names:
                    names.append(f"{name}（第 {hit.chunk.page} 页）")
            lines.append("")
            lines.append(
                "（重要提示：以上片段与问题相关性不高"
                f"（最高相关度 {retrieval.top_score:.2f}，低于 {low_relevance_threshold():.2f} 阈值）。"
                "请**不要**直接把片段当答案，而是如实告知：本地知识库中未找到直接依据，"
                f"并说明这些片段可能属于哪个话题（命中：{'、'.join(names) or '无'}），"
                "或请用户补充更具体的对象。）"
            )

        return ToolResult(
            ok=True,
            content="\n".join(lines),
            metadata={
                "mode": "context",
                "question": query,
                "hits": hits_payload,
                "top_score": retrieval.top_score,
                "latency_ms": round(retrieval.latency_ms, 1),
                "index_size": self.index_size(),
                "low_relevance": low_relevance,
                "low_relevance_threshold": low_relevance_threshold(),
            },
        )
