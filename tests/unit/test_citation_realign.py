"""单元测试：引用编号校正（realign_citations / is_thin_snippet）。

背景（实测踩坑）：1.5B 模型给出的编号只反映"检索排序"，不反映"哪条资料支撑这句话"。
真实样例里首句引用 ``[1][2]``，而这两条是 PDF 页首标题块（正文只有一个"神经网络"，
却被查询词命中到最高相似度 0.9996）；这句话真正的出处是排在第 3、4 位的正文块。
本文件用这段真实数据锁住修正行为。
"""

from __future__ import annotations

from src.generation.citation import (
    is_thin_snippet,
    parse_citation_indices,
    realign_citations,
    validate_citations,
)
from src.models import Citation

# ---- 真实样例（来自 1.5B 的实际输出与真实检索结果）----
THIN_HEADING = "神经网络"
BODY_P93 = (
    "第4 章前馈神经网络  神经网络是一种大规模的并行分布式处理器,天然具有存储并使用经验知识的能力."
    "它从两个方面上模拟大脑: (1)网络 获取的知识是通过学习来获取的;(2)内部神经元的连接强度,"
    "即突触权重,用于储存获取的知识."
)
BODY_P18 = (
    "神经网络是由人工神经元以及神经元之间的连接构成,其中有两类特殊的神经元:一类用来接收外部的信息,"
    "另一类用来输出信息.这样,神经网络可以看作信息从输入到输出的信息处理系统."
)


def _citations() -> list[Citation]:
    return [
        Citation(index=1, chunk_id="c1", source="chap4-前馈神经网络.pdf", page=3,
                 snippet=THIN_HEADING, score=0.9996),
        Citation(index=2, chunk_id="c2", source="chap1-绪论.pdf", page=30,
                 snippet=THIN_HEADING, score=0.9996),
        Citation(index=3, chunk_id="c3", source="神经网络和深度学习_教材.pdf", page=93,
                 snippet=BODY_P93, score=0.9995),
        Citation(index=4, chunk_id="c4", source="神经网络和深度学习_教材.pdf", page=18,
                 snippet=BODY_P18, score=0.9989),
    ]


class TestThinSnippet:
    def test_title_only_chunk_is_thin(self) -> None:
        assert is_thin_snippet(THIN_HEADING) is True
        assert is_thin_snippet("") is True
        assert is_thin_snippet("   ") is True

    def test_real_body_chunk_is_not_thin(self) -> None:
        assert is_thin_snippet(BODY_P93) is False
        assert is_thin_snippet(BODY_P18) is False

    def test_short_but_real_sentence_is_not_thin(self) -> None:
        # 有实义内容就不算薄：阈值只用于剔除"标题式"碎片
        assert is_thin_snippet("卷积神经网络有三个结构上的特性:局部连接、权重共享与汇聚。") is False


class TestRealignCitations:
    def test_wrong_number_pointing_to_thin_heading_is_corrected(self) -> None:
        answer = (
            "神经网络是一种大规模的并行分布式处理器，天然具有存储并使用经验知识的能力。"
            "它从两个方面上模拟大脑：(1) 网络获取的知识是通过学习来获取的；"
            "(2) 内部神经元的连接强度，即突触权重，用于储存获取的知识。[3]"
        )
        # 模型误标到 [1]（页首标题块）→ 应校正为 [3]（真正的正文块）
        broken = answer.replace("[3]", "[1]")
        fixed, changes, unsupported = realign_citations(broken, _citations())

        assert "[3]" in fixed and "[1]" not in fixed
        assert not unsupported
        assert len(changes) == 1
        assert changes[0]["from"] == [1]
        assert changes[0]["to"] == 3
        assert changes[0]["source"] == "神经网络和深度学习_教材.pdf 第 93 页"
        # 改写后编号仍然合法（不会凭空造出不存在的编号）
        assert all(1 <= i <= 4 for i in parse_citation_indices(fixed))

    def test_correct_number_is_left_alone(self) -> None:
        answer = ("神经网络是一种大规模的并行分布式处理器，天然具有存储并使用经验知识的能力。[3]")
        fixed, changes, unsupported = realign_citations(answer, _citations())
        assert fixed == answer
        assert changes == [] and unsupported == []

    def test_multi_marker_pointing_to_thin_chunks_is_corrected(self) -> None:
        """一段里多个编号**全都指向标题式薄片段**时，整组改指最佳支撑来源。

        这是真实样例：首句标 ``[1][2]``，两条都是页首标题块（正文只有一个"神经网络"），
        真正的出处是排在第 3 位的正文块。此时"多个编号"不是"无法判定"，
        而是"整组都错"，改成 [3] 有明确收益。
        """
        answer = "神经网络是一种大规模的并行分布式处理器。[1][2]"
        fixed, changes, unsupported = realign_citations(answer, _citations())
        assert fixed.endswith("[3]")
        assert not unsupported
        assert len(changes) == 1
        assert changes[0]["from"] == [1, 2] and changes[0]["to"] == 3
        assert "不支撑该结论" in changes[0]["reason"]

    def test_multi_marker_with_one_supporting_number_is_left_alone(self) -> None:
        """多个编号里只要有一个能支撑该段，就整段不动。

        为什么：此时无法判断"另外那几个编号是多余还是指代句中其它结论"，
        改动可能把原本正确的引用改错。句子取自教材第 93 页真实内容，
        ``[3]`` 正是它的出处。
        """
        answer = "神经网络是一种大规模的并行分布式处理器，天然具有存储并使用经验知识的能力。[3][1]"
        fixed, changes, unsupported = realign_citations(answer, _citations())
        assert fixed == answer
        assert changes == [] and unsupported == []

    def test_single_marker_pointing_to_thin_chunk_is_corrected(self) -> None:
        """单编号指向薄片段同样要纠正（这是最常见的一种）。"""
        answer = "神经网络是一种大规模的并行分布式处理器，天然具有存储并使用经验知识的能力。[1]"
        fixed, changes, _unsupported = realign_citations(answer, _citations())
        assert fixed.endswith("[3]")
        assert len(changes) == 1 and changes[0]["from"] == [1] and changes[0]["to"] == 3

    def test_sentence_without_matching_source_is_flagged(self) -> None:
        """找不到支撑资料（纯改写/归纳）→ 标疑，不改写、不伪造来源。"""
        answer = "这本书作者认为学习率应当随着训练轮次指数衰减，并在第十轮后固定。[3]"
        fixed, changes, unsupported = realign_citations(answer, _citations())
        assert fixed == answer
        assert changes == []
        assert unsupported and "未找到与句子内容重叠足够的资料" in unsupported[0]["reason"]

    def test_all_thin_sources_flagged(self) -> None:
        thin_only = [c for c in _citations() if c.index <= 2]
        answer = "神经网络是一种大规模的并行分布式处理器。[1]"
        fixed, changes, unsupported = realign_citations(answer, thin_only)
        assert fixed == answer and changes == []
        assert unsupported and "薄片段" in unsupported[0]["reason"]

    def test_numbering_stays_within_range_and_format_preserved(self) -> None:
        answer = (
            "第一句结论。[1]\n\n"
            "1. 列表项结论一。[2]\n"
            "2. 列表项结论二。[4]\n"
        )
        fixed, _changes, _unsupported = realign_citations(answer, _citations())
        # 换行与列表结构必须原样保留
        assert fixed.count("\n") == answer.count("\n")
        assert "1. " in fixed and "2. " in fixed
        assert all(1 <= i <= 4 for i in parse_citation_indices(fixed))

    def test_no_citations_or_no_answer_returns_unchanged(self) -> None:
        assert realign_citations("", _citations()) == ("", [], [])
        assert realign_citations("答案文本", []) == ("答案文本", [], [])

    def test_flagged_sentences_feed_suspicious_report(self) -> None:
        """标疑结果的结构要能被"可疑引用"消费方直接使用。

        注意两条路径是**互补**的，不能互相替代：
        - ``realign_citations`` 抓结构性来源问题（引用指向标题式薄片段 / 整组编号都错）；
        - ``validate_citations`` 抓语义不匹配（句与被引片段词项重叠过低）。

        实测反例：句子与薄片段 ``"神经网络"`` 的 Jaccard 并不低（因为句子里就含这个词），
        所以 ``validate_citations`` 会放行 —— 只有"薄片段"这条判据能发现它是空来源。
        """
        # 该句在任何资料里都找不到支撑（纯改写）→ 必然进入标疑列表
        answer = "作者认为学习率应随训练轮次指数衰减并在第十轮后固定。[3]"
        _fixed, _changes, unsupported = realign_citations(answer, _citations())
        assert unsupported
        assert {"sentence", "reason", "indices"} <= set(unsupported[0])
        # 说明词项重叠判据不足：薄片段场景下 validate_citations 会漏掉
        thin_case = "神经网络是一种大规模的并行分布式处理器。[1][2]"
        assert validate_citations(thin_case, _citations()) == []
