"""单元测试：OCR 文本规范化与页面判定（模块一 5.1.1 的 OCR 扩展）。

重点覆盖**实测发现的字面错乱**——这些错误会让 BM25 精确匹配失效，
是 OCR 接入后最隐蔽的坑。
"""

from __future__ import annotations

import pytest

from src.ingestion.ocr import (
    OcrEngine,
    available_ocr_engines,
    normalize_ocr_text,
    ocr_available,
)


class TestNormalizeOcrText:
    """规范化的目标与**能力边界**。

    设计取舍（重要）：区分"OCR 在术语内插入的空格"与"正常英文词间空格"
    本身是**有歧义**的（``Re sNet`` 该合并，``on self`` 不该）。靠启发式规则
    无法稳妥解决，且**过度合并会破坏正常文本，比不合并更危险**。

    因此这里只做**可靠**的规范化：
    1. 全角 → 半角（实测确实出现 ``８ 5．2%`` 这类）
    2. CJK 与 ASCII 字母数字之间的空格（OCR 与排版都不会这样写）
    3. 数字被切开（``5 0`` → ``50``）与 ``数字 %`` 之间
    4. 保守地合并"短碎片 + 大写开头"（``I + mageNet``）

    **不追求**还原 ``Ima géNét`` → ``ImageNet`` 这类元音加变音符的错乱 ——
    那需要依赖对术语的猜测。实测表明这类残留错误由**语义检索**兜住
    （见 scripts/verify_ocr_retrieval.py 的对比数据）。
    """

    @pytest.mark.parametrize("raw,expected", [
        # 实测样例：全角数字与全角句点（可靠修复，必然要做）
        ("８ 5．2%", "8 5.2%"),
        # 实测样例：数字簇被切开（两侧都短且都是纯数字）
        ("ResNet-5 0", "ResNet-50"),
        # CJK 与拉丁/数字之间（OCR 与排版都不产生这种空格）
        ("在 ImageNet 上", "在ImageNet上"),
        ("使用 ResNet 模型", "使用ResNet模型"),
        # 数字与百分号之间
        ("85.2 %", "85.2%"),
        ("达到 85.2 % 的准确率", "达到85.2%的准确率"),
    ])
    def test_fixes_reliable_artifacts(self, raw: str, expected: str) -> None:
        assert normalize_ocr_text(raw) == expected

    @pytest.mark.parametrize("raw", [
        "Re sNet",         # 字母碎片 —— 合并有歧义，不强行猜
        "Ima géNét",       # 元音被加变音符 —— 还原需要猜术语，不猜
    ])
    def test_does_not_guess_ambiguous_cases(self, raw: str) -> None:
        """有歧义的情况必须原样保留 —— 猜错比不猜危害更大。"""
        assert normalize_ocr_text(raw) == raw

    def test_single_letter_token_is_not_merged(self) -> None:
        """正常英文里的单字母词（a / I）不能被合并。"""
        assert normalize_ocr_text("is a test") == "is a test"
        assert normalize_ocr_text("I am here") == "I am here"

    @pytest.mark.parametrize("text", [
        "BatchNormalization",
        "基于注意力机制的图像分类",
        "卷积神经网络通过局部感受野降低参数量",
        "实验表明，正则化策略有效。",
        "The transformer architecture relies on self attention",
    ])
    def test_preserves_clean_text(self, text: str) -> None:
        """已经正确的文本不能被改坏（过度规范化比不规范化更危险）。"""
        assert normalize_ocr_text(text) == text

    def test_cjk_latin_spacing_is_normalized_by_design(self) -> None:
        """CJK 与拉丁之间的空格会被规范化掉 —— 这是**有意行为**。

        理由：该空格对 BM25 分词无影响，但会让语义模型产生
        ``在 ``+``Image`` 这类跨语言垃圾 n-gram，反而降低相似度。
        因此统一约定为"CJK 与拉丁之间不留空格"。
        """
        assert normalize_ocr_text("ResNet-50 在 ImageNet 上达到 85.2%") \
            == "ResNet-50在ImageNet上达到85.2%"

    def test_keeps_english_word_spacing(self) -> None:
        """英文单词之间的正常空格必须保留。"""
        text = "The transformer architecture relies on self attention"
        assert normalize_ocr_text(text) == text

    def test_keeps_chinese_punctuation(self) -> None:
        """中文标点保持全角，不能被转成英文标点。"""
        text = "实验表明，正则化策略有效。"
        assert normalize_ocr_text(text) == text

    def test_removes_cjk_latin_space(self) -> None:
        assert normalize_ocr_text("使用 ResNet 模型") == "使用ResNet模型"
        assert normalize_ocr_text("在 ImageNet 上") == "在ImageNet上"

    def test_handles_empty_input(self) -> None:
        assert normalize_ocr_text("") == ""
        assert normalize_ocr_text("   ") == ""

    def test_collapses_excess_blank_lines(self) -> None:
        assert "\n\n\n" not in normalize_ocr_text("第一段\n\n\n\n第二段")

    def test_strips_invisible_characters(self) -> None:
        assert normalize_ocr_text("文\u200b本\ufeff内容") == "文本内容"

    def test_fullwidth_letters_converted(self) -> None:
        assert normalize_ocr_text("ＡＢＣ１２３") == "ABC123"

    def test_number_percent_space_removed(self) -> None:
        assert normalize_ocr_text("85.2 %") == "85.2%"


class TestOcrAvailability:
    def test_ocr_available_returns_bool(self) -> None:
        assert isinstance(ocr_available(), bool)

    def test_engine_status_reports_known_keys(self) -> None:
        status = available_ocr_engines()
        assert "rapidocr_onnxruntime" in status
        assert all(isinstance(v, bool) for v in status.values())


@pytest.mark.skipif(not ocr_available(),
                    reason="需要 rapidocr-onnxruntime")
class TestOcrEngine:
    def test_engine_is_lazy(self) -> None:
        """构造引擎时不应加载模型（否则未用 OCR 的流程会被拖慢）。"""
        engine = OcrEngine(dpi=150)
        assert engine.is_ready is False
        assert engine.total_pages == 0

    def test_stats_shape(self) -> None:
        engine = OcrEngine()
        stats = engine.stats()
        for key in ("pages", "total_seconds", "avg_seconds_per_page", "dpi", "available"):
            assert key in stats
        assert stats["avg_seconds_per_page"] == 0.0

    def test_recognize_blank_image_returns_empty(self) -> None:
        """纯白图片应返回空文本而非崩溃。"""
        import io

        from PIL import Image

        engine = OcrEngine()
        image = Image.new("RGB", (400, 200), "white")
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        text, blocks, _ = engine.recognize(buffer.getvalue())
        assert text == ""
        assert blocks == 0
