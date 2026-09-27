"""单元测试：RAG 链路里的引用校正接线（含**缓存命中**这条容易漏的路径）。

实测两次踩坑，都在这里锁住：
1. 「答案对、引用指向页首标题块」—— 校正逻辑必须真的挂在链路上，不能只做工具函数；
2. 语义缓存命中时，旧实现**直接返回缓存文本**，把校正整段跳过 ——
   表现就是"代码明明改好了，界面还是老编号"。
"""

from __future__ import annotations

from src.generation.llm_client import GenerationOutput
from src.generation.rag_chain import RagConfig, RagPipeline
from src.models import Chunk, Citation, RetrievalResult, RetrievedChunk
from src.retrieval.embeddings import HashEmbedder

THIN = "神经网络"
BODY_P93 = (
    "第4 章前馈神经网络  神经网络是一种大规模的并行分布式处理器,天然具有存储并使用经验知识的能力."
    "它从两个方面上模拟大脑: (1)网络 获取的知识是通过学习来获取的;(2)内部神经元的连接强度,"
    "即突触权重,用于储存获取的知识."
)
BODY_P18 = (
    "神经网络是由人工神经元以及神经元之间的连接构成的,其中有两类特殊的神经元:一类接收外部信息,"
    "另一类输出信息.这样,神经网络可以看作信息从输入到输出的信息处理系统."
)

#: 模型给的答案：首句标 [1][2]（两条都是标题式薄片段），真正的出处是 [3]/[4]
MISALIGNED_ANSWER = (
    "神经网络是一种大规模的并行分布式处理器，天然具有存储并使用经验知识的能力。[1][2]\n\n"
    "神经网络可以看作信息从输入到输出的信息处理系统。[4]"
)


def _hits() -> list[RetrievedChunk]:
    return [
        RetrievedChunk(chunk=Chunk(chunk_id="c1", text=THIN, doc_id="d1",
                                   source="chap4-前馈神经网络.pdf", page=3),
                       score=0.9996, rank=1, origin="vector"),
        RetrievedChunk(chunk=Chunk(chunk_id="c2", text=THIN, doc_id="d2",
                                   source="chap1-绪论.pdf", page=30),
                       score=0.9996, rank=2, origin="vector"),
        RetrievedChunk(chunk=Chunk(chunk_id="c3", text=BODY_P93, doc_id="d3",
                                   source="神经网络和深度学习_教材.pdf", page=93),
                       score=0.9995, rank=3, origin="vector"),
        RetrievedChunk(chunk=Chunk(chunk_id="c4", text=BODY_P18, doc_id="d4",
                                   source="神经网络和深度学习_教材.pdf", page=18),
                       score=0.9989, rank=4, origin="vector"),
    ]


class _StubRetriever:
    """只实现 pipeline 用到的那几件事。"""

    def __init__(self) -> None:
        self.embedder = HashEmbedder(dimension=64)
        # auto_low_threshold 会读 config.use_reranker 与 reranker.enabled 判定档位
        self.config = type("Cfg", (), {"use_reranker": True})()
        self.reranker = type("Reranker", (), {"enabled": True,
                                              "name": "BAAI/bge-reranker-base"})()

    def retrieve(self, query: str, top_n: int | None = None) -> RetrievalResult:
        hits = _hits()
        return RetrievalResult(query=query, hits=hits[: (top_n or 5)],
                               top_score=hits[0].score, latency_ms=1.0)

    class _Store:
        def all_chunks(self):
            return [hit.chunk for hit in _hits()]

    store = _Store()


class _ScriptedLLM:
    name = "scripted"

    def __init__(self, text: str) -> None:
        self.text = text

    def is_available(self) -> bool:
        return True

    def generate(self, messages, **kwargs) -> GenerationOutput:
        return GenerationOutput(text=self.text, model=self.name, prompt_tokens=10,
                                completion_tokens=5, latency_ms=1.0, finish_reason="stop")

    def stream(self, messages, **kwargs):
        """链路走的是 stream：必须返回 (iterator, state) 这个顺序。"""
        from src.generation.llm_client import GenerationState

        state = GenerationState(model=self.name)

        def iterator():
            state.append(self.text)
            yield self.text

        return iterator(), state


def _pipeline(tmp_path, *, answer: str, use_cache: bool = False) -> RagPipeline:
    return RagPipeline(
        retriever=_StubRetriever(),
        llm=_ScriptedLLM(answer),
        config=RagConfig(use_cache=use_cache, realign_citations=True),
        cache_path=tmp_path / "cache.json",
    )


class TestCheckCitations:
    def test_helper_is_wired_into_pipeline(self, tmp_path) -> None:
        """校正结果必须体现在返回的答案文本里（不只是函数自测通过）。"""
        pipeline = _pipeline(tmp_path, answer=MISALIGNED_ANSWER)
        text, citations, notices, suspicious = pipeline.check_citations(
            MISALIGNED_ANSWER,
            [Citation(index=i, chunk_id=hit.chunk.chunk_id, source=hit.chunk.source,
                      page=hit.chunk.page, snippet=hit.chunk.text, score=hit.score)
             for i, hit in enumerate(_hits(), start=1)],
        )
        assert "[3]" in text.split("\n")[0]          # 首句改指真正的正文块
        assert "[1][2]" not in text
        assert any("已校正" in n for n in notices)
        assert suspicious == []

    def test_disabled_by_config(self, tmp_path) -> None:
        pipeline = _pipeline(tmp_path, answer=MISALIGNED_ANSWER)
        pipeline.config.realign_citations = False
        text, _citations, _notices, _suspicious = pipeline.check_citations(
            MISALIGNED_ANSWER,
            [Citation(index=1, chunk_id="c1", source="a.pdf", page=3, snippet=THIN),
             Citation(index=3, chunk_id="c3", source="b.pdf", page=93, snippet=BODY_P93)],
        )
        assert text == MISALIGNED_ANSWER              # 关掉就不动


class TestAskAppliesRealignment:
    def test_fresh_generation_is_realigned(self, tmp_path) -> None:
        pipeline = _pipeline(tmp_path, answer=MISALIGNED_ANSWER)
        answer = pipeline.ask("什么是神经网络")
        assert "[3]" in answer.answer
        assert "[1][2]" not in answer.answer
        assert any("已校正" in n for n in answer.notices)

    def test_cache_hit_is_also_realigned(self, tmp_path) -> None:
        """缓存命中的旧文本同样要过校正 —— 这条路径曾经整段跳过。

        做法：先用 pipeline 自己的缓存写入"旧答案"，再问一次，确保走的就是缓存分支
        （不能自己另建一个 SemanticCache 预填：index_fingerprint 与内部键对不上会静默 miss，
        那样测试会假绿）。
        """
        pipeline = _pipeline(tmp_path, answer="（不该用到模型）", use_cache=True)
        assert pipeline.cache is not None
        pipeline.cache.put(
            "什么是神经网络",
            MISALIGNED_ANSWER,
            citations=[
                {"index": i, "chunk_id": hit.chunk.chunk_id, "source": hit.chunk.source,
                 "page": hit.chunk.page, "snippet": hit.chunk.text, "score": hit.score}
                for i, hit in enumerate(_hits(), start=1)
            ],
            retrieval=RetrievalResult(query="什么是神经网络", hits=_hits()),
        )

        answer = pipeline.ask("什么是神经网络")

        assert any("命中语义缓存" in n for n in answer.notices)   # 确实走了缓存
        assert "[3]" in answer.answer                            # 但答案已被校正
        assert "[1][2]" not in answer.answer
        assert any("已校正" in n for n in answer.notices)

    def test_uncertain_sentences_are_reported_as_suspicious(self, tmp_path) -> None:
        """既改了能定的，也标了定不了的（引用错误不再静默）。"""
        answer = (
            "神经网络是一种大规模的并行分布式处理器，天然具有存储并使用经验知识的能力。[1][2]\n\n"
            "作者认为学习率应随训练轮次指数衰减并在第十轮后固定。[3]"
        )
        pipeline = _pipeline(tmp_path, answer=answer)
        result = pipeline.ask("什么是神经网络")
        reasons = [item["reason"] for item in result.suspicious]
        assert any("未找到与句子内容重叠足够" in reason for reason in reasons)
        assert any("可疑引用" in n for n in result.notices)
