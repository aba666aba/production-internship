"""回归：指标类问法不能再被判成 `unknown`。

背景（用户实测发现）：界面显示 `unknown → kb_search（置信度 0.40）`。
查证后发现评测集里有 9 条问法只提到**指标名**（mAP50 / FPS / 精度 / 参数量），
原 `knowledge_base` 词表不含这些词 → 落 unknown 兜底。
兜底选中的工具仍是 kb_search（结果正确、工具准确率不受影响），但置信度只有 0.4，
界面上看着像"判定失败"。

修法：在 knowledge_base 规则里补指标/度量类词。本文件钉住这些问法不再落 unknown，
并**确保兜底行为不变**（没有明确特征的模糊问法仍然 unknown → kb_search）。
"""

from __future__ import annotations

from pathlib import Path

import pytest

CODE = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def router():
    from src.agent.router import ToolRouter

    return ToolRouter()


#: 实测评测集里"只提指标名"的问法 —— 修好后应被判为 knowledge_base
METRIC_QUESTIONS = [
    "EFFNet 的 mAP50 是多少？",
    "EFFNet 的 mAP50 和查准率分别达到了多少？",
    "FSS-YOLO 坚果计数模型的平均精度均值和轻量化效果如何？",
    "语料中有哪些研究明确报告了实时性（FPS 或推理耗时）？",
    "为什么坚果计数模型要优先追求参数量与计算量的下降？",
    "水工结构位移监测模型 CC-YOLO 的位移解算精度如何？",
]

#: 这些没有明确特征，判 unknown 是**设计如此**（兜底去检索，比让模型凭记忆答更安全）
VAGUE_QUESTIONS = [
    "帮我看看这个",
    "还有别的吗",
    "再详细一点",
]


class TestMetricQuestionsRouted:
    @pytest.mark.parametrize("question", METRIC_QUESTIONS)
    def test_metric_question_is_not_unknown(self, router, question: str) -> None:
        decision = router.route(question)
        assert decision.question_type != "unknown", (
            f"指标类问法仍被判为 unknown：{question}"
        )
        assert decision.tool == "kb_search"
        assert decision.confidence >= 0.7, "指标类问法的置信度应回到规则档位，不应是 0.4 兜底"

    def test_does_not_steal_other_types(self, router) -> None:
        """补词后不能把别的类型抢走。"""
        assert router.route("对比 Pipe-YOLO 和排水管道量化研究两篇论文的方法").question_type == "comparison"
        assert router.route("现在几点？").question_type == "time"
        assert router.route("3.14 乘以 2.56 等于多少？").question_type == "arithmetic"
        assert router.route("帮我提取关键词").question_type == "keywords"


class TestUnknownFallbackIntact:
    @pytest.mark.parametrize("question", VAGUE_QUESTIONS)
    def test_vague_question_still_unknown_with_kb_tool(self, router, question: str) -> None:
        decision = router.route(question)
        assert decision.question_type == "unknown"
        assert decision.tool == "kb_search", "兜底必须指向检索"
        assert decision.confidence == pytest.approx(0.4)
        assert decision.shortcut is False, "低置信度不允许短路，必须交回 ReAct 循环"
