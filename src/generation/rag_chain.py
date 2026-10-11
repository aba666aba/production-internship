"""模块二 · RAG 生成主链路（模块二的对外总入口）。

把「检索 → Prompt 拼接 → 生成 → 引用解析 → 降级 → 缓存 → 日志」串成一条链路，
对应方案 5.2.1 ~ 5.2.4 的全部要求。

三级降级策略（方案 5.2.3 明确要求）：

==============  ==========================  ==========================================
级别             触发条件                      行为
==============  ==========================  ==========================================
一级降级         检索结果为空                  改用降级 Prompt，明确告知"未找到相关
                                              文档"，并要求模型标注回答未经验证
二级降级         检索结果相关性低              正常生成，但附加提示，并把检索到的
                （Top-1 分数 < 阈值）          内容一并展示供用户确认
三级降级         模型调用失败                  不抛异常，返回友好的错误说明与重试
                                              建议；若配置了备用客户端则自动重试
==============  ==========================  ==========================================

流式输出（方案 5.2.2）：先流式输出答案正文，引用列表在生成结束后统一返回
（引用必须等答案完整才知道被引用了哪几条，因此不能提前给）。
"""

from __future__ import annotations

import re
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

from src.generation.cache import SemanticCache, index_fingerprint
from src.generation.citation import (
    CitationReport,
    build_citations,
    citation_footnote,
    filter_citations,
    realign_citations,
    resolve_citations,
    strip_citation_markers,
    keep_best_source,
    validate_citations,
)
from src.generation.llm_client import (
    BaseLLMClient,
    GenerationState,
    LLMError,
    build_llm_client,
)
from src.generation.logging_utils import RequestLogger
from src.generation.prompts import (
    PROMPT_VERSION,
    BuiltPrompt,
    build_degraded_prompt,
    build_qa_prompt,
)
from src.models import (
    Citation,
    GenerationMetrics,
    RagAnswer,
    RetrievalResult,
    RetrievedChunk,
)
from src.retrieval.hybrid import HybridRetriever


@dataclass
class RagConfig:
    """RAG 生成层配置。"""

    max_context_tokens: int = 3000      # 拼接进 Prompt 的上下文预算
    max_chunks: Optional[int] = 5       # 最多纳入几条资料（None 表示不限）
    context_order: str = "relevance"    # relevance | source
    temperature: float = 0.1
    # 采样参数（Top-p / Top-k）。方案 5.2.1 要求对比 Temperature / Top-p / Top-k 三个参数，
    # 因此三个都显式暴露为配置项 —— 此前 top_p / top_k 只存在于 llm_client 的默认值里，
    # 评测脚本改了环境变量也传不进来，导致"参数对比实验"实际上三组跑的是同一套参数。
    top_p: float = 0.9
    top_k: int = 40
    max_tokens: int = 2048
    # 二级降级的阈值。为 None 时按检索配置自动推断（见 _auto_low_threshold）——
    # 因为不同档位的分数不可直接比较：重排分约 0~1，而 RRF 融合分上限约
    # 2/(k+1) ≈ 0.033，用同一个阈值会把混合检索误判为"全部低相关"。
    low_relevance_threshold: Optional[float] = None
    use_cache: bool = True
    cache_threshold: float = 0.92
    validate_citations: bool = True     # 是否自动筛查可疑引用
    realign_citations: bool = True      # 是否把 [n] 校正为真正支撑该结论的资料
    # 引用列表的展示下限：低于该分数的检索条目视为噪声，不进引用列表。
    # 实测相关性极低时仍会返回条目（相似度可低至 0.0014），它们只会污染来源列表。
    # 置 0 可关闭该过滤（沿用旧行为）。
    citation_min_score: float = 0.05
    # 主导来源过滤：答案的结论由单一文献支撑时，剔除检索顺带召回的其他论文来源
    # （实测：用三篇无关论文的页码去支撑 Pipe-YOLO 的训练超参）。置 False 可关闭。
    citation_source_filter: bool = True
    retry_with_fallback: bool = True    # 三级降级时是否尝试备用客户端

    def to_dict(self) -> Dict[str, Any]:
        return {
            "max_context_tokens": self.max_context_tokens,
            "max_chunks": self.max_chunks,
            "context_order": self.context_order,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "top_k": self.top_k,
            "low_relevance_threshold": self.low_relevance_threshold,
            "use_cache": self.use_cache,
            "realign_citations": self.realign_citations,
            "citation_min_score": self.citation_min_score,
            "citation_source_filter": self.citation_source_filter,
            "prompt_version": PROMPT_VERSION,
        }


def _one_line(text: str, limit: int = 60) -> str:
    """把多行片段压成一行（用于 notices 里显示被校正的句子）。"""
    return " ".join((text or "").split())[:limit]


def _normalize_for_repeat_check(text: str) -> str:
    """句子归一化：用于重复判定（忽略空白、引用编号与标点差异）。"""
    cleaned = re.sub(r"\[\d+(?:\s*[,\-–]\s*\d+)*\]", "", text or "")
    cleaned = re.sub(r"[\s\u3000]+", "", cleaned)
    cleaned = re.sub(r"[，。；：、,.;:!！?？\"'“”‘’（）()【】\[\]—\-…·]", "", cleaned)
    return cleaned


def dedupe_repeats(text: str, *, min_chars: int = 12,
                   max_repeat: int = 1) -> Tuple[str, int]:
    """去掉**重复输出的句子/段落**（同一句话只保留首次出现）。

    背景（实测）：小模型在上下文里出现多段高度相似资料时，会整段重复输出 ——
    最严重的一条把同一条来源重复了 54 次，答案不可用、Token 与耗时都被放大几十倍。

    规则：按句子切分后归一化（去空白、去引用标记与标点），归一化结果相同且长度达到
    ``min_chars`` 的句子，最多保留前 ``max_repeat`` 次；列表编号（如 ``14. ``）不参与比较。

    返回 ``(去重后的文本, 删除的句子数)``；未发现重复时原样返回。
    """
    if not text:
        return text, 0
    pieces = re.split(r"(?<=[。！？；!?;])|\n", text)
    kept: List[str] = []
    seen: Dict[str, int] = {}
    removed = 0
    for piece in pieces:
        if not piece.strip():
            continue
        body = re.sub(r"^\s*(\d+[.、)]|[-*•])\s*", "", piece.strip())
        key = _normalize_for_repeat_check(body)
        if len(key) >= min_chars and seen.get(key, 0) >= max_repeat:
            removed += 1
            continue
        if len(key) >= min_chars:
            seen[key] = seen.get(key, 0) + 1
        kept.append(piece.strip())
    if removed == 0:
        return text, 0
    joined = "\n".join(kept)
    if not joined.endswith(("。", "！", "？", "；", ".", "!", "?")):
        joined += "。"
    return joined, removed


def check_citations(
    config: RagConfig,
    text: str,
    citations: Sequence[Citation],
) -> Tuple[str, List[Citation], List[str], List[Dict[str, Any]]]:
    """引用处理流水线：**① 校正编号 → ② 筛查可疑**（模块级函数，便于测试与复用）。

    为什么做成模块级：它只依赖 ``config`` 与入参，不依赖流水线实例状态；
    这样单元测试可以直接调用，不必构造整个 ``RagPipeline``。

    返回 ``(校正后的答案文本, 引用列表, 提示信息, 可疑明细)``。

    顺序说明：调用方应**先过滤噪声条目（filter_citations）再调本函数** ——
    被过滤掉的低分条目不应该再作为"校正候选依据"，否则会把编号改指到噪声上。
    """
    citations = list(citations)
    notices: List[str] = []
    suspicious: List[Dict[str, Any]] = []
    if not text or not citations:
        return text, citations, notices, suspicious

    report = resolve_citations(text, citations, keep_uncited=True)

    # 引用校正：把 [n] 改指**真正支撑该句**的资料。
    # 只按"检索排名"给编号会出现"答案对、引用指到页首标题块"的情况
    # （实测：首句标 [1][2]，而这两条正文只有一个"神经网络"，真正的出处是排第 3 的正文块）。
    if config.realign_citations:
        aligned_text, changes, unsupported = realign_citations(text, report.citations)
        if changes:
            text = aligned_text
            report = resolve_citations(text, citations, keep_uncited=True)
            notices.append(
                f"已校正 {len(changes)} 处引用编号，使其指向真正支撑该结论的资料。"
            )
            for change in changes:
                notices.append(
                    f"　引用校正：{_one_line(change['sentence'], 40)}… {change['from']} → "
                    f"[{change['to']}] {change['source']}"
                )
        if unsupported:
            suspicious.extend(unsupported)
            notices.append(
                f"有 {len(unsupported)} 处结论未能定位到明确来源，已标记为可疑引用。"
            )

    if config.validate_citations:
        # 注意用 += ：这里若写成赋值，会把上面 realign 得到的 unsupported 明细
        # 整个覆盖掉（实测踩过：标疑信息凭空消失）
        suspicious += validate_citations(text, report.citations)
    if suspicious:
        reasons = sorted({item.get("reason", "") for item in suspicious if item.get("reason")})
        detail = f"（{'；'.join(reasons)}）" if reasons else ""
        notices.append(f"检测到 {len(suspicious)} 处引用可能不准确{detail}，建议核对来源。")
    if report.invalid_indices:
        notices.append(
            f"模型引用了不存在的编号 {report.invalid_indices}，已自动剔除。"
        )
    return text, report.citations, notices, suspicious


def auto_low_threshold(retriever: HybridRetriever, config: RagConfig) -> float:
    """按检索档位推断"低相关"阈值。

    - 启用 Rerank：交叉编码器分数大致落在 0~1，取 0.30
    - 混合检索（RRF）：分数上限约 2/(k+1)，取该上限的约 1/5
    - 纯向量检索：余弦相似度，取 0.30
    """
    if config.low_relevance_threshold is not None:
        return float(config.low_relevance_threshold)

    retrieval_cfg = retriever.config
    if retrieval_cfg.use_reranker and retriever.reranker.enabled:
        if retriever.reranker.name == "lexical":
            return 0.12          # 启发式重排的分数分布更集中
        return 0.30
    if retrieval_cfg.use_bm25:
        upper_bound = (retrieval_cfg.vector_weight + retrieval_cfg.bm25_weight) / (
            retrieval_cfg.rrf_k + 1
        )
        return upper_bound * 0.2
    return 0.30


# --------------------------------------------------------------------------- #
# 流式事件
# --------------------------------------------------------------------------- #
@dataclass
class StreamEvent:
    """流式生成过程中向前端推送的事件。"""

    kind: str                       # retrieval | chunk | notice | error | done
    text: str = ""
    data: Optional[Dict[str, Any]] = None
    answer: Optional[RagAnswer] = None

    def to_dict(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = {"kind": self.kind, "text": self.text}
        if self.data is not None:
            payload["data"] = self.data
        if self.answer is not None:
            payload["answer"] = self.answer.to_dict()
        return payload


class RagPipeline:
    """RAG 问答主链路。

    典型用法::

        pipeline = RagPipeline(retriever=retriever, llm=client)
        answer = pipeline.ask("这篇论文用了什么数据集？")
        print(answer.answer, [c.label() for c in answer.citations])

        # 流式
        for event in pipeline.stream("论文A和论文B的方法有什么区别？"):
            if event.kind == "chunk":
                print(event.text, end="", flush=True)
    """

    def __init__(
        self,
        *,
        retriever: HybridRetriever,
        llm: Optional[BaseLLMClient] = None,
        fallback_llm: Optional[BaseLLMClient] = None,
        cache: Optional[SemanticCache] = None,
        logger: Optional[RequestLogger] = None,
        config: Optional[RagConfig] = None,
        cache_path: Optional[str | Path] = "data/cache/semantic_cache.json",
    ) -> None:
        self.retriever = retriever
        self.llm = llm or build_llm_client()
        self.fallback_llm = fallback_llm
        self.config = config or RagConfig()
        self.logger = logger or RequestLogger()

        if cache is not None:
            self.cache = cache
        elif self.config.use_cache:
            fingerprint = index_fingerprint(
                [c.chunk_id for c in retriever.store.all_chunks()]
            )
            self.cache = SemanticCache(
                retriever.embedder,
                threshold=self.config.cache_threshold,
                index_fingerprint=fingerprint,
                path=cache_path,
            )
        else:
            self.cache = None

    # ------------------------------------------------------------------ #
    # 内部工具
    # ------------------------------------------------------------------ #
    def _refresh_cache_fingerprint(self) -> None:
        """知识库变化后让缓存失效（避免答旧内容）。"""
        if self.cache is None:
            return
        fingerprint = index_fingerprint(
            [c.chunk_id for c in self.retriever.store.all_chunks()]
        )
        self.cache.invalidate(index_fingerprint=fingerprint)

    def _prepare(self, question: str, retrieval: RetrievalResult) -> Tuple[BuiltPrompt, List[Citation], List[str], bool]:
        """根据检索结果决定 Prompt 与降级标记。"""
        notices: List[str] = []
        degraded = False

        if retrieval.is_empty:
            prompt = build_degraded_prompt(question, reason="检索无结果")
            notices.append("当前知识库中未找到相关文档，回答未基于本地文献。")
            return prompt, [], notices, True

        prompt = build_qa_prompt(
            question,
            retrieval.hits,
            max_context_tokens=self.config.max_context_tokens,
            max_chunks=self.config.max_chunks,
            order=self.config.context_order,
        )
        used = prompt.context.used_hits if prompt.context else list(retrieval.hits)
        citations = build_citations(used)

        # 二级降级：相关性低
        threshold = auto_low_threshold(self.retriever, self.config)
        if retrieval.top_score < threshold:
            degraded = True
            notices.append(
                f"检索结果相关性较低（Top-1 分数 {retrieval.top_score:.4f} < "
                f"阈值 {threshold:.4f}），"
                f"回答可能不完全对口，请核对下方来源。"
            )
        if prompt.context and prompt.context.dropped:
            notices.append(
                f"上下文超长，已省略 {prompt.context.dropped} 条较弱资料。"
            )
        return prompt, citations, notices, degraded

    def check_citations(
        self,
        text: str,
        citations: Sequence[Citation],
    ) -> Tuple[str, List[Citation], List[str], List[Dict[str, Any]]]:
        """对一段答案做引用校正 + 可疑引用筛查（实例方法，转发到模块级函数）。

        **必须同时用于"新生成"和"缓存命中"两条路径**：语义缓存只存答案文本与引用，
        如果只在生成路径做校正，缓存命中的答案是**上一次跑的旧文本**，
        用户会看到"明明修好了却还是错编号"（实测踩过：缓存命中时整段校正被跳过）。
        """
        return check_citations(self.config, text, citations)

    def _collect(
        self,
        state: GenerationState,
        prompt: BuiltPrompt,
        citations: List[Citation],
        notices: List[str],
        retrieval: RetrievalResult,
        *,
        cached: bool,
        degraded: bool,
        retrieval_ms: float,
        error: str = "",
    ) -> RagAnswer:
        """把生成状态汇总为最终答案对象。

        引用处理流水线（**顺序固定**）：
        ① 去重重复句 → ② 过滤低分/同页重复条目 → ③ 剔除跨论文顺带召回的来源 →
        ④ 校正编号 → ⑤ 筛查可疑引用。
        """
        # ① 重复输出兜底：小模型在相似资料堆叠时会整段重复（实测最严重的一条重复 54 次）。
        # 放在最前面，避免重复内容干扰后续的引用校正与统计。
        state.text, repeats = dedupe_repeats(state.text)
        if repeats > 0:
            notices = list(notices) + [f"已去除 {repeats} 处重复表述，只保留首次出现的结论。"]

        # ② 先过滤噪声：实测"相关性低"时噪声引用最多（Top-1 仅 0.15 时其余条目
        # 相似度可低至 0.0014），它们既污染来源列表、也不该被当作校正的候选依据。
        # 注意即使 degraded 也要过滤 —— 恰恰是降级时噪声最多。
        citations = list(citations)
        before = len(citations)
        citations = filter_citations(citations, min_score=self.config.citation_min_score)
        dropped = before - len(citations)
        if dropped > 0:
            notices = list(notices) + [
                f"已过滤 {dropped} 条低相关或同页重复的来源"
                f"（相似度下限 {self.config.citation_min_score:.2f}）。"
            ]

        # ③ 主导来源过滤：剔除"顺带被检索进来"的其他论文页码
        # （实测：用三篇无关论文的页码去支撑 Pipe-YOLO 的训练超参）。
        if self.config.citation_source_filter and citations:
            citations, removed = keep_best_source(state.text, citations)
            if removed:
                names = "、".join(sorted({Path(c.source).name for c in removed}))
                notices = list(notices) + [
                    f"已剔除 {len(removed)} 条与结论无关的其他文献来源（{names}）："
                    f"答案的结论由单一文献支撑，其余条目属检索顺带召回。"
                ]

        suspicious: List[Dict[str, Any]] = []
        if citations and not degraded:
            state.text, citations, check_notices, suspicious = check_citations(
                self.config, state.text, citations
            )
            notices = list(notices) + check_notices

        metrics = GenerationMetrics(
            retrieval_ms=retrieval_ms,
            generation_ms=state.elapsed_ms,
            total_ms=retrieval_ms + state.elapsed_ms,
            prompt_tokens=state.prompt_tokens or prompt.estimated_tokens,
            completion_tokens=state.completion_tokens or 0,
            cached=cached,
            degraded="检索无结果" if (degraded and retrieval.is_empty) else (
                "相关性低" if degraded else ""
            ),
            model=state.model or self.llm.name,
            top_score=retrieval.top_score,
            hit_count=len(retrieval.hits),
        )
        answer = RagAnswer(
            question=retrieval.query,
            answer=state.text,
            citations=citations,
            retrieval=retrieval,
            metrics=metrics,
            degraded=degraded,
            notices=notices + ([f"模型调用异常：{error}"] if error else []),
            suspicious=suspicious,
        )
        return answer

    def _friendly_error(self, exc: Exception, retrieval: RetrievalResult) -> str:
        """把异常转成对用户友好的说明（三级降级）。"""
        suggestion = getattr(exc, "suggestion", "")
        detail = str(exc)
        lines = [
            "抱歉，回答生成失败。",
            "",
            f"原因：{detail}",
        ]
        if suggestion:
            lines += ["", f"建议：{suggestion}"]
        if retrieval.hits:
            lines += ["", "以下是与问题相关的资料，供你直接查阅："]
            for hit in retrieval.hits[:3]:
                name = hit.chunk.source.rsplit("/", 1)[-1].rsplit("\\", 1)[-1]
                location = f"{name} 第 {hit.chunk.page} 页" if hit.chunk.page else name
                lines.append(f"- {location}：{hit.chunk.text[:100].strip()}…")
        return "\n".join(lines)

    def _call_llm(
        self,
        prompt: BuiltPrompt,
        state: GenerationState,
        retrieval: RetrievalResult,
    ) -> bool:
        """调用 LLM 并驱动 state；成功返回 True，失败返回 False 并填入错误说明。

        三级降级：首选客户端失败后，若配置了备用客户端则自动切换重试一次。
        """
        messages = prompt.to_messages()
        for client in self._client_chain():
            try:
                iterator, inner_state = client.stream(
                    messages,
                    temperature=self.config.temperature,
                    max_tokens=self.config.max_tokens,
                    top_p=self.config.top_p,
                    top_k=self.config.top_k,
                )
                for piece in iterator:
                    state.append(piece)
                    # 自定义回调点：由 stream() 注入
                    if self._on_chunk is not None:
                        self._on_chunk(piece)
                state.model = inner_state.model or client.name
                state.prompt_tokens = inner_state.prompt_tokens or state.prompt_tokens
                state.completion_tokens = inner_state.completion_tokens
                state.attempts = inner_state.attempts
                if inner_state.error:
                    raise LLMError(inner_state.error)
                state.finish("stop")
                return True
            except Exception as exc:
                last_error = exc
                continue

        state.error = str(last_error)
        state.finish("error")
        fallback_text = self._friendly_error(last_error, retrieval)
        state.append(fallback_text)
        return False

    def _client_chain(self) -> List[BaseLLMClient]:
        chain = [self.llm]
        if self.fallback_llm is not None and self.config.retry_with_fallback:
            chain.append(self.fallback_llm)
        return chain

    # ------------------------------------------------------------------ #
    # 对外接口
    # ------------------------------------------------------------------ #
    _on_chunk: Optional[Callable[[str], None]] = None

    def ask(
        self,
        question: str,
        *,
        session_id: str = "",
        use_cache: Optional[bool] = None,
        on_chunk: Optional[Callable[[str], None]] = None,
    ) -> RagAnswer:
        """同步问答，返回完整答案（含引用与指标）。"""
        started = time.perf_counter()
        question = (question or "").strip()
        if not question:
            return RagAnswer(question="", answer="请输入你的问题。")

        cache_enabled = self.config.use_cache if use_cache is None else use_cache
        retrieval_start = time.perf_counter()
        retrieval = self.retriever.retrieve(question)
        retrieval_ms = (time.perf_counter() - retrieval_start) * 1000

        # ---- 缓存命中 ----
        if cache_enabled and self.cache is not None:
            cached = self.cache.get(question)
            if cached is not None:
                # 缓存里存的是**上一次**的答案文本与引用：必须同样过一遍
                # ① 过滤噪声引用 ② 校正编号，否则修好的逻辑对缓存命中的问题完全不生效
                # （实测踩过：缓存把旧编号一直返回，看起来像"改了对不上"）。
                cached_citations = [Citation.from_dict(c) for c in cached.citations]
                filtered_cached = filter_citations(
                    cached_citations, min_score=self.config.citation_min_score
                )
                cached_notices = [f"命中语义缓存（相似度 {cached.similarity:.3f}），未重新生成。"]
                dropped_cached = len(cached_citations) - len(filtered_cached)
                if dropped_cached > 0:
                    cached_notices.append(
                        f"已过滤 {dropped_cached} 条低相关或同页重复的来源"
                        f"（相似度下限 {self.config.citation_min_score:.2f}）。"
                    )
                cached_text, cached_citations, check_notices, cached_suspicious = (
                    check_citations(self.config, cached.answer, filtered_cached)
                )
                cached_notices += check_notices
                answer = RagAnswer(
                    question=question,
                    answer=cached_text,
                    citations=cached_citations,
                    retrieval=(
                        RetrievalResult.from_dict(cached.retrieval)
                        if cached.retrieval else retrieval
                    ),
                    metrics=GenerationMetrics(
                        retrieval_ms=retrieval_ms,
                        total_ms=(time.perf_counter() - started) * 1000,
                        cached=True,
                        model=self.llm.name,
                        top_score=cached.similarity,
                        hit_count=len(cached_citations),
                    ),
                    notices=cached_notices,
                    suspicious=cached_suspicious,
                )
                self.logger.log_answer(answer, session_id=session_id)
                return answer

        prompt, citations, notices, degraded = self._prepare(question, retrieval)
        state = GenerationState(model=self.llm.name)
        state.prompt_tokens = prompt.estimated_tokens
        self._on_chunk = on_chunk
        try:
            self._call_llm(prompt, state, retrieval)
        finally:
            self._on_chunk = None

        answer = self._collect(
            state, prompt, citations, notices, retrieval,
            cached=False, degraded=degraded, retrieval_ms=retrieval_ms,
            error=state.error,
        )
        if cache_enabled and self.cache is not None and not state.error:
            self.cache.put(question, state.text, citations=answer.citations,
                           retrieval=retrieval)
        self.logger.log_answer(answer, session_id=session_id)
        return answer

    def stream(
        self,
        question: str,
        *,
        session_id: str = "",
        use_cache: Optional[bool] = None,
    ) -> Iterator[StreamEvent]:
        """流式问答。逐个事件产出，最后一个事件携带完整答案对象。

        事件类型：``retrieval``（检索结果）→ ``chunk``（逐段文本）
        → ``notice``（提示语）→ ``done``（最终答案，含引用与指标）。
        """
        started = time.perf_counter()
        question = (question or "").strip()
        if not question:
            yield StreamEvent(kind="error", text="请输入你的问题。")
            return

        cache_enabled = self.config.use_cache if use_cache is None else use_cache
        retrieval_start = time.perf_counter()
        retrieval = self.retriever.retrieve(question)
        retrieval_ms = (time.perf_counter() - retrieval_start) * 1000
        yield StreamEvent(
            kind="retrieval",
            data={
                "latency_ms": round(retrieval_ms, 1),
                "top_score": retrieval.top_score,
                "hits": [
                    {
                        "rank": h.rank,
                        "score": round(h.score, 4),
                        "source": h.chunk.source,
                        "page": h.chunk.page,
                        "preview": h.chunk.text[:100].replace("\n", " "),
                    }
                    for h in retrieval.hits
                ],
            },
        )

        if cache_enabled and self.cache is not None:
            cached = self.cache.get(question)
            if cached is not None:
                answer = RagAnswer(
                    question=question,
                    answer=cached.answer,
                    citations=[Citation.from_dict(c) for c in cached.citations],
                    retrieval=retrieval,
                    metrics=GenerationMetrics(
                        retrieval_ms=retrieval_ms,
                        total_ms=(time.perf_counter() - started) * 1000,
                        cached=True,
                        model=self.llm.name,
                        top_score=cached.similarity,
                    ),
                    notices=[f"命中语义缓存（相似度 {cached.similarity:.3f}）。"],
                )
                for piece in _chunk_text(cached.answer):
                    yield StreamEvent(kind="chunk", text=piece)
                self.logger.log_answer(answer, session_id=session_id)
                yield StreamEvent(kind="done", answer=answer)
                return

        prompt, citations, notices, degraded = self._prepare(question, retrieval)
        for notice in notices:
            yield StreamEvent(kind="notice", text=notice)

        state = GenerationState(model=self.llm.name)
        state.prompt_tokens = prompt.estimated_tokens
        messages = prompt.to_messages()
        failed = False
        for client in self._client_chain():
            try:
                iterator, inner_state = client.stream(
                    messages,
                    temperature=self.config.temperature,
                    max_tokens=self.config.max_tokens,
                    top_p=self.config.top_p,
                    top_k=self.config.top_k,
                )
                for piece in iterator:
                    state.append(piece)
                    yield StreamEvent(kind="chunk", text=piece)
                state.model = inner_state.model or client.name
                state.prompt_tokens = inner_state.prompt_tokens or state.prompt_tokens
                state.completion_tokens = inner_state.completion_tokens
                state.attempts = inner_state.attempts
                if inner_state.error:
                    raise LLMError(inner_state.error)
                state.finish("stop")
                failed = False
                break
            except Exception as exc:
                last_error = exc
                failed = True
                continue
        else:
            last_error = None

        if failed:
            state.error = str(last_error)
            state.finish("error")
            message = self._friendly_error(last_error, retrieval)
            state.append(message)
            yield StreamEvent(kind="error", text=message)

        answer = self._collect(
            state, prompt, citations, notices, retrieval,
            cached=False, degraded=degraded, retrieval_ms=retrieval_ms,
            error=state.error,
        )
        if cache_enabled and self.cache is not None and not state.error:
            self.cache.put(question, state.text, citations=answer.citations,
                           retrieval=retrieval)
        self.logger.log_answer(answer, session_id=session_id)
        yield StreamEvent(kind="done", answer=answer)

    # ------------------------------------------------------------------ #
    # 质量自评
    # ------------------------------------------------------------------ #
    def quality_report(self, *, low_confidence_threshold: float = 0.3) -> Any:
        """按请求日志生成检索质量自评报告（对应 5.2.4）。"""
        from src.generation.logging_utils import summarize_logs

        return summarize_logs(
            self.logger.read_all(), low_confidence_threshold=low_confidence_threshold
        )

    def stats(self) -> Dict[str, Any]:
        return {
            "llm": self.llm.describe(),
            "fallback_llm": self.fallback_llm.describe() if self.fallback_llm else None,
            "retriever": self.retriever.stats(),
            "cache": self.cache.stats if self.cache else {"enabled": False},
            "config": self.config.to_dict(),
        }


def _chunk_text(text: str, size: int = 24) -> List[str]:
    """把文本切成适合前端打字机效果的小块。"""
    if not text:
        return []
    return [text[i:i + size] for i in range(0, len(text), size)]


def build_pipeline(
    *,
    retriever: Optional[HybridRetriever] = None,
    store_directory: str | Path = "data/vectorstore",
    preset: str = "hybrid_rerank",
    llm_provider: str = "auto",
    llm_model: str = "qwen2.5:7b",
    embedder_model: str = "bge-large-zh",
    embedder_prefer: Optional[str] = None,
    log_path: str | Path = "data/logs/rag_requests.jsonl",
    **config_overrides: Any,
) -> RagPipeline:
    """一站式构造 RAG 链路（供脚本与前端调用）。"""
    from src.retrieval import build_retriever

    if retriever is None:
        retriever = build_retriever(
            preset=preset,
            embedder_model=embedder_model,
            embedder_prefer=embedder_prefer,
            store_directory=store_directory,
        )
        try:
            retriever.load(store_directory)
        except FileNotFoundError:
            pass         # 尚未建索引，检索时返回空结果并走一级降级
    llm = build_llm_client(llm_provider, model=llm_model)
    pipeline = RagPipeline(
        retriever=retriever,
        llm=llm,
        logger=RequestLogger(log_path),
        config=RagConfig(**config_overrides),
    )
    # 知识库自上次运行后若有变化，旧缓存立即失效
    pipeline._refresh_cache_fingerprint()
    return pipeline
