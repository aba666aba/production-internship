"""引用质量链路验证脚本（开发自检用，不需要模型与网络）。

覆盖"答案能不能溯源"这条链路上**容易悄悄坏掉、又不会被业务测试发现**的环节：

    配置绑定 → 数据模型传递 → 引用过滤规则 → 管道装配 → 端到端（可选）

每一节都对应一个实际发生过的缺陷，改动相关代码后跑一遍即可确认没有回退：

    第 1 节  CITATION_MIN_SCORE 必须真的绑定到运行时 RagConfig
              （曾出现"配置加了字段但没接到 Settings.from_env"，静默失效）
    第 2 节  RagAnswer.suspicious 必须存在且可序列化
              （曾出现"validate_citations 算出结果后赋给局部变量直接丢弃"）
    第 3 节  引用过滤的两条规则：低分噪声丢弃、同页重复只留最高分，且编号不重排
    第 4 节  管道级联调：RagPipeline._collect 的过滤顺序与降级路径行为
              （曾出现"过滤与解析放在 not degraded 分支里，最需要清理时反而不清理"）
    第 5 节  kb_search 工具的 metadata 必须携带 suspicious 与引用统计
    第 6 节  真实问答（可选，需 Ollama/Qwen2.5）—— 端到端引用质量观察

用法::

    python scripts/verify_citation_quality.py                # 离线自检（默认，约 2 秒）
    python scripts/verify_citation_quality.py --llm ollama   # 追加真实模型端到端观察
    python scripts/verify_citation_quality.py --min-score 0.1  # 覆盖引用分数下限再验证

退出码：全部通过为 0，存在失败为 1（可直接用于 CI 或提交前检查）。
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

# 提交包根 / 仓库根定位（提交包内源码在 code/ 下，脚本与测试在包根同级）
_HERE = Path(__file__).resolve().parent
PACKAGE, ROOT = _HERE.parent, None
for _candidate in (_HERE, *_HERE.parents):
    for _repo in (_candidate / 'code', _candidate):
        if (_repo / 'src' / '__init__.py').exists():
            PACKAGE, ROOT = _candidate, _repo
            break
    if ROOT is not None:
        break
if ROOT is None:                       # 兜底：避免把盘符根当成仓库
    PACKAGE, ROOT = _HERE.parent, _HERE.parent / 'code'
sys.path.insert(0, str(ROOT))

# Windows 控制台默认 GBK，避免打印 ✓ / ✗ / 中文标点时崩溃
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")     # type: ignore[union-attr]
    except (AttributeError, ValueError):                            # pragma: no cover
        pass


class Checker:
    """极简断言收集器：不抛异常，跑完统一汇报。"""

    def __init__(self) -> None:
        self.passed = 0
        self.failed: List[str] = []

    def check(self, name: str, condition: Any, detail: str = "") -> bool:
        ok = bool(condition)
        if ok:
            self.passed += 1
            print(f"  [✓] {name}" + (f" —— {detail}" if detail else ""))
        else:
            self.failed.append(name)
            print(f"  [✗] {name}" + (f" —— {detail}" if detail else ""))
        return ok

    def summary(self) -> int:
        total = self.passed + len(self.failed)
        print()
        print("=" * 74)
        if self.failed:
            print(f"结果：{self.passed}/{total} 项通过，失败 {len(self.failed)} 项：")
            for name in self.failed:
                print(f"  - {name}")
            return 1
        print(f"结果：全部 {total} 项通过 ✓")
        return 0


def section(title: str) -> None:
    print()
    print("=" * 74)
    print(title)
    print("=" * 74)


def _hit(cid: str, text: str, *, page: int = 1, score: float = 1.0,
         source: str = "paperA.pdf"):
    from src.models import Chunk, RetrievedChunk

    return RetrievedChunk(
        chunk=Chunk(chunk_id=cid, text=text, doc_id="d1", source=source, page=page),
        score=score, rank=1, origin="vector",
    )


# --------------------------------------------------------------------------- #
# 第 1 节：配置绑定
# --------------------------------------------------------------------------- #
def check_config_binding(checker: Checker, min_score: Optional[float]) -> float:
    section("1. 配置绑定（CITATION_MIN_SCORE → 运行时 RagConfig）")
    from src.config import load_settings, settings
    from src.generation.rag_chain import RagConfig

    default = RagConfig().citation_min_score
    checker.check("RagConfig 有 citation_min_score 字段并给出默认值",
                  isinstance(default, float) and default > 0, f"默认 {default}")

    bound = settings.rag.citation_min_score
    checker.check("Settings.rag 与 RagConfig 默认值一致", bound == default,
                  f"settings.rag={bound} ｜ RagConfig={default}")

    runtime = settings.rag_config()
    checker.check("settings.rag_config() 把该值传给运行时配置",
                  runtime.citation_min_score == bound,
                  f"runtime={runtime.citation_min_score}")

    # 环境变量覆盖路径必须真的生效（否则改了环境变量却毫无作用）
    probe = 0.123
    os.environ["CITATION_MIN_SCORE"] = str(probe)
    try:
        overridden = load_settings().rag_config().citation_min_score
        checker.check("环境变量 CITATION_MIN_SCORE 能覆盖该值",
                      overridden == probe, f"读到 {overridden}")
    finally:
        if min_score is None:
            os.environ.pop("CITATION_MIN_SCORE", None)
        else:
            os.environ["CITATION_MIN_SCORE"] = str(min_score)

    effective = float(os.environ.get("CITATION_MIN_SCORE", default))
    print(f"  本次校验使用的引用分数下限：{effective}")
    return effective


# --------------------------------------------------------------------------- #
# 第 2 节：数据模型传递
# --------------------------------------------------------------------------- #
def check_model_plumbing(checker: Checker) -> None:
    section("2. 数据模型传递（RagAnswer.suspicious 是否可承载并可序列化）")
    from src.models import RagAnswer

    answer = RagAnswer(question="q", answer="a")
    checker.check("RagAnswer 具备 suspicious 字段", hasattr(answer, "suspicious"),
                  f"默认值 {getattr(answer, 'suspicious', None)!r}")

    sample = [{"sentence": "某句[1]", "index": 1,
               "reason": "引用内容与被引资料重叠度过低", "similarity": 0.03}]
    answer.suspicious = sample
    payload = answer.to_dict()
    checker.check("suspicious 进入 to_dict（可传给工具/前端/评测）",
                  payload.get("suspicious") == sample)

    citation = RagAnswer(question="q", answer="a").to_dict()
    checker.check("未命中可疑引用时字段仍存在且为列表",
                  isinstance(citation.get("suspicious"), list)
                  and citation["suspicious"] == [])


# --------------------------------------------------------------------------- #
# 第 3 节：引用过滤规则
# --------------------------------------------------------------------------- #
def check_filter_rules(checker: Checker, min_score: float) -> None:
    section("3. 引用过滤规则（低分噪声 / 同页重复 / 编号稳定）")
    from src.generation.citation import build_citations, filter_citations

    noise = build_citations([
        _hit("c1", "注意力机制在图像分类上有效", page=1, score=0.87),
        _hit("c2", "与问题无关的条目", page=9, score=0.0049),
        _hit("c3", "另一个无关条目", page=11, score=0.0014),
    ])
    kept = filter_citations(noise, min_score=max(min_score, 0.05))
    checker.check("低于下限的噪声引用被丢弃",
                  [c.chunk_id for c in kept] == ["c1"],
                  f"保留 {[c.chunk_id for c in kept]}")

    same_page = build_citations([
        _hit("c1", "同页低分", page=37, score=0.28),
        _hit("c2", "同页高分", page=37, score=0.75),
        _hit("c3", "另一页", page=38, score=0.60),
    ])
    kept = filter_citations(same_page, min_score=0.05)
    checker.check("同页重复只保留分数最高的一条",
                  [c.chunk_id for c in kept] == ["c2", "c3"],
                  f"保留 {[c.chunk_id for c in kept]}")

    sparse = build_citations([
        _hit("c1", "待删", page=9, score=0.001),
        _hit("c2", "保留", page=10, score=0.90),
    ])
    kept = filter_citations(sparse, min_score=0.05)
    checker.check("过滤后不重排编号（答案正文的 [n] 才不会指错来源）",
                  [c.index for c in kept] == [2],
                  f"编号 {[c.index for c in kept]}")

    all_kept = filter_citations(noise, min_score=0.0, dedupe_page=False)
    checker.check("下限置 0 且关闭去重时退回旧行为（不丢任何条目）",
                  len(all_kept) == 3, f"保留 {len(all_kept)} 条")

    real = build_citations([
        _hit("c1", "相关内容", page=155, score=0.9885),
        _hit("c2", "相关内容", page=116, score=0.967),
        _hit("c3", "同页重复", page=116, score=0.9571),
    ])
    kept = filter_citations(real, min_score=0.05)
    checker.check("高分资料不会被误伤，仅去掉同页重复",
                  [c.chunk_id for c in kept] == ["c1", "c2"],
                  f"保留 {[c.chunk_id for c in kept]}")


# --------------------------------------------------------------------------- #
# 第 4 节：管道级联调
# --------------------------------------------------------------------------- #
def _collect(pipeline_cls, owner, text: str, citations, *, degraded: bool, validate: bool):
    from types import SimpleNamespace

    from src.models import RetrievalResult

    state = SimpleNamespace(text=text, elapsed_ms=1.0, prompt_tokens=1,
                            completion_tokens=1, model="fake")
    prompt = SimpleNamespace(estimated_tokens=1)
    retrieval = RetrievalResult(query="q", hits=[], top_score=0.5)
    return pipeline_cls._collect(
        owner, state, prompt, citations, [], retrieval,
        cached=False, degraded=degraded, retrieval_ms=0.0,
    )


def check_pipeline_wiring(checker: Checker, min_score: float) -> None:
    section("4. 管道级联调（过滤顺序 / 降级路径 / suspicious 落地）")
    from types import SimpleNamespace

    from src.generation.citation import build_citations
    from src.generation.rag_chain import RagConfig, RagPipeline

    def owner(validate: bool = True):
        return SimpleNamespace(
            config=RagConfig(validate_citations=validate,
                             citation_min_score=max(min_score, 0.05)),
            llm=SimpleNamespace(name="fake"),
        )

    cites = build_citations([_hit("c1", "图像分类的注意力机制与准确率提升", score=0.9)])
    answer = _collect(RagPipeline, owner(), "合同法中违约责任条款的规定十分明确[1]",
                      cites, degraded=False, validate=True)
    # 合并后引用流水线是「先校正 realign → 再语义校验 validate」，所以第一条明细可能来自
    # realign（"未找到与句子内容重叠足够的资料"）或 validate（"引用内容与被引片段重叠过低"）；
    # 两者都算正确判定，这里只要求"有明细且 reason 可读"。
    reasons = " ".join(item.get("reason", "") for item in answer.suspicious)
    checker.check("引用与内容对不上时，明细落在 RagAnswer.suspicious",
                  bool(answer.suspicious)
                  and ("引用内容" in reasons or "未找到与句子内容重叠" in reasons),
                  f"{len(answer.suspicious)} 条：{reasons[:60]}")

    clean = build_citations([_hit("c1", "注意力机制在图像分类任务上效果良好", score=0.9)])
    answer = _collect(RagPipeline, owner(), "注意力机制在图像分类任务上效果良好[1]",
                      clean, degraded=False, validate=True)
    checker.check("引用正确时不误报", answer.suspicious == [])

    mixed = build_citations([
        _hit("c1", "还过得去的资料", page=1, score=0.80),
        _hit("c2", "纯噪声", page=9, score=0.004),
    ])
    answer = _collect(RagPipeline, owner(validate=False), "结论[1][2]",
                      mixed, degraded=False, validate=False)
    checker.check("正常路径过滤噪声并留提示",
                  [c.chunk_id for c in answer.citations] == ["c1"]
                  and any("已过滤" in n for n in answer.notices))

    degraded_cites = build_citations([
        _hit("c1", "还过得去的资料", page=1, score=0.15),
        _hit("c2", "纯噪声", page=9, score=0.004),
        _hit("c3", "也是噪声", page=11, score=0.0014),
    ])
    answer = _collect(RagPipeline, owner(validate=False), "某个结论[1]",
                      degraded_cites, degraded=True, validate=False)
    checker.check("降级（相关性低）路径同样过滤——这是噪声最多的场景",
                  [c.chunk_id for c in answer.citations] == ["c1"],
                  f"保留 {[c.chunk_id for c in answer.citations]}")

    empty = _collect(RagPipeline, owner(validate=False), "没有引用的答案", [],
                     degraded=False, validate=False)
    checker.check("无引用时给出空列表而非报错", empty.citations == [])

    # 缓存命中分支必须同样过滤：缓存条目可能是过滤逻辑上线前写入的
    from src.generation.cache import CacheEntry

    stale = CacheEntry(
        key="k1", query="什么是BatchNormalization", answer="结论[1][2]",
        citations=[
            {"index": 1, "chunk_id": "c1", "source": "p.pdf", "page": 42,
             "snippet": "还算相关", "score": 0.1557},
            {"index": 2, "chunk_id": "c2", "source": "p.pdf", "page": 155,
             "snippet": "纯噪声", "score": 0.0049},
        ],
        retrieval=None,
    )
    stale.similarity = 1.0

    class _StaleCache:
        @staticmethod
        def get(_query: str):
            return stale

    from src.models import RetrievalResult

    cache_owner = SimpleNamespace(
        config=RagConfig(use_cache=True, citation_min_score=max(min_score, 0.05)),
        llm=SimpleNamespace(name="fake"),
        cache=_StaleCache(),
        logger=SimpleNamespace(log_answer=lambda *a, **k: None),
        retriever=SimpleNamespace(
            retrieve=lambda q: RetrievalResult(query=q, hits=[], top_score=1.0)
        ),
    )
    cached_answer = RagPipeline.ask(cache_owner, "什么是BatchNormalization", session_id="s")
    checker.check("缓存命中分支同样过滤脏引用（旧缓存不会绕过过滤）",
                  [c.chunk_id for c in cached_answer.citations] == ["c1"],
                  f"保留 {[c.chunk_id for c in cached_answer.citations]}")


# --------------------------------------------------------------------------- #
# 第 5 节：kb_search 工具透传
# --------------------------------------------------------------------------- #
def check_tool_metadata(checker: Checker) -> None:
    section("5. kb_search 工具的 metadata 透传")
    from src.models import Citation, GenerationMetrics, RagAnswer
    from src.tools.kb_search import KnowledgeBaseSearchTool

    class FakePipeline:
        name = "fake"

        class llm:                       # noqa: N801 - 模拟属性结构
            name = "fake-llm"

        def ask(self, query: str, session_id: str = "") -> RagAnswer:
            return RagAnswer(
                question=query,
                answer="结论[1]",
                citations=[Citation(index=1, chunk_id="c1", source="p.pdf",
                                    page=3, snippet="片段", score=0.8)],
                metrics=GenerationMetrics(top_score=0.8, hit_count=1),
                suspicious=[{"sentence": "结论[1]", "index": 1, "reason": "tests"}],
            )

    tool = KnowledgeBaseSearchTool(pipeline_factory=lambda: FakePipeline())
    result = tool.run("tests", mode="answer", session_id="s")
    metadata: Dict[str, Any] = result.metadata or {}

    checker.check("metadata 携带 suspicious（不再只留在提示文本里）",
                  metadata.get("suspicious") == [{"sentence": "结论[1]", "index": 1, "reason": "tests"}])
    stats = metadata.get("citation_stats") or {}
    checker.check("metadata 携带引用质量统计",
                  stats.get("count") == 1 and stats.get("min_score") == 0.8,
                  f"citation_stats={stats}")


# --------------------------------------------------------------------------- #
# 第 6 节：真实问答（可选）
# --------------------------------------------------------------------------- #
def check_live_answer(checker: Checker, provider: str, question: str,
                      min_score: float, embedder: str = "") -> None:
    section(f"6. 真实问答端到端观察（{provider}）")
    from src.agent import build_agent
    from src.config import settings
    from src.generation import build_pipeline

    store = Path(settings.vector_store_dir)
    if not store.exists():
        checker.check("知识库索引存在", False,
                      f"未找到 {store}，先运行 python scripts/build_index.py")
        return

    # 显式传 embedder_model：build_pipeline 不会自动读取 EMBEDDING_MODEL 环境变量，
    # 本机 Ollama 通常没有 bge-large-zh，不指定就会编码 404。默认沿用索引实际使用的模型。
    embedder_model = embedder or settings.model.embedding_model
    if embedder_model == "bge-large-zh":
        embedder_model = "BAAI/bge-small-zh-v1.5"
        print("  提示：默认嵌入模型 bge-large-zh 本机多半未缓存，已改用 bge-small-zh-v1.5")
    print(f"  嵌入模型：{embedder_model}")

    pipeline = build_pipeline(
        store_directory=str(store),
        preset=settings.retrieval.preset,
        llm_model=settings.model.llm_model,
        embedder_model=embedder_model,
    )
    print(f"  索引规模：{pipeline.retriever.store.size} 块 ｜ 下限 {min_score}")
    agent = build_agent(pipeline=pipeline, include_web_search=False)
    result = agent.run(question, session_id="verify-citation-quality")

    citations = result.citations
    scores = [c.score for c in citations]
    print(f"  停止原因={result.stopped_reason} ｜ 迭代={result.iterations} "
          f"｜ 耗时={result.elapsed_ms / 1000:.1f}s ｜ Token={result.total_tokens}")
    print(f"  引用 {len(citations)} 条" +
          (f"，分数 {min(scores):.4f}~{max(scores):.4f}" if scores else ""))
    for c in citations[:5]:
        print(f"    [{c.index}] {c.score:.4f} {c.label()}")
    if result.suspicious:
        print(f"  可疑引用 {len(result.suspicious)} 处：")
        for item in result.suspicious[:3]:
            print(f"    - {item.get('reason')}（相似度 {item.get('similarity')}）")
    print(f"  答案：{result.answer[:160].replace(chr(10), ' ')}")

    checker.check("真实问答能产出答案", bool(result.answer.strip()))
    checker.check("真实问答引用列表可用（编号与内容可溯源）",
                  all(c.label() for c in citations),
                  f"{len(citations)} 条")
    checker.check("过滤后不再出现低于下限的噪声引用",
                  all(c.score >= min_score for c in citations) if min_score > 0 else True,
                  f"最低分 {min(scores):.4f}" if scores else "无引用")


# --------------------------------------------------------------------------- #
def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="引用质量链路验证")
    parser.add_argument("--llm", default="", choices=["", "ollama", "local", "extractive"],
                        help="非空时追加真实模型端到端观察")
    parser.add_argument("--question", default="残差连接为什么能缓解梯度消失？")
    parser.add_argument("--min-score", type=float, default=None,
                        help="覆盖引用分数下限（不传则用仓库默认值）")
    parser.add_argument("--embedding", default="",
                        help="真实问答时使用的嵌入模型（默认沿用索引实际使用的模型）")
    args = parser.parse_args(argv)

    print("=" * 74)
    print("引用质量链路验证（模块一/二 · 引用溯源与质量）")
    print("=" * 74)

    checker = Checker()
    min_score = check_config_binding(checker, args.min_score)
    check_model_plumbing(checker)
    check_filter_rules(checker, min_score)
    check_pipeline_wiring(checker, min_score)
    check_tool_metadata(checker)

    if args.llm:
        check_live_answer(checker, args.llm, args.question, min_score, args.embedding)
    else:
        section("6. 真实问答端到端观察")
        print("  已跳过（未指定 --llm）。需要时运行：")
        print("    python scripts/verify_citation_quality.py --llm ollama")

    return checker.summary()


if __name__ == "__main__":
    raise SystemExit(main())
