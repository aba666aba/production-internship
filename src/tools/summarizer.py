"""摘要生成工具（方案 5.3.2 第 5 项）—— 结构化摘要（背景-方法-结果-结论）。

两条路径
--------
- **离线路径（默认）**：把四个小节各自当作一次"内部检索"，
  用小节线索词（如"我们提出/框架/准确率/未来工作"）在论文里挑证据句，
  每句都带页码 —— 输出是**可核查的摘录**，不是编造的综述。
- **LLM 路径（可选）**：把论文正文（按字符预算截断）交给模型，
  要求输出四段式摘要；模型不可用时自动降级为离线路径并在提示中说明。

为什么默认不用模型：本机没有 GPU，1.5B 模型对长文的归纳能力有限且可能编造
数据；先给可核查的摘录，再按需叠加模型归纳，是这个项目的既定降级思路
（与模块二的"离线抽取式生成器"一致）。
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from src.tools._corpus import PaperRef, evidence_sentences, list_papers, match_papers
from src.tools.base import BaseTool, ToolError, ToolResult

# 四个小节 → 线索词（既用于内部检索，也用于给模型下指令）
SECTION_CUES: List[Tuple[str, str]] = [
    ("背景", "研究背景 现状 挑战 问题 难点 动机 随着 background challenge motivation"),
    ("方法", "我们提出 本文提出 方法 框架 模型 算法 结构 architecture method approach"),
    ("结果", "实验结果 准确率 提升 性能 数据集 表明 accuracy improvement results"),
    ("结论", "结论 总结 局限 未来工作 展望 conclusion limitation future work"),
]
_SECTION_EVIDENCE = 3
DEFAULT_TEXT_BUDGET = 4000


def _default_retriever_factory() -> Any:
    from src.config import settings
    from src.retrieval import build_retriever

    retriever = build_retriever(
        preset=settings.retrieval.preset,
        embedder_model=settings.model.embedding_model,
        store_directory=str(settings.vector_store_dir),
    )
    try:
        retriever.load(settings.vector_store_dir)
    except FileNotFoundError:
        pass
    return retriever


class StructuredSummarizerTool(BaseTool):
    """生成"背景-方法-结果-结论"四段式结构化摘要。"""

    name = "summarizer"
    description = (
        "为论文生成结构化摘要，输出固定的四个小节：背景、方法、结果、结论。"
        "paper 填论文文件名（从知识库取正文），或直接用 text 参数传入待摘要的文本。"
    )
    parameters = {
        "type": "object",
        "properties": {
            "paper": {"type": "string", "description": "论文文件名或其中片段。"},
            "text": {"type": "string", "description": "直接待摘要的文本（与 paper 二选一）。"},
            "max_chars": {"type": "integer", "description": f"读取正文的字符上限，默认 {DEFAULT_TEXT_BUDGET}。"},
        },
        "required": [],
    }
    aliases = {"name": "paper", "file": "paper", "document": "paper", "content": "text", "doc": "paper"}
    primary_parameter = "text"

    def __init__(
        self,
        retriever: Optional[Any] = None,
        *,
        llm: Optional[Any] = None,
        retriever_factory: Optional[Callable[[], Any]] = None,
    ) -> None:
        self._retriever = retriever
        self._llm = llm
        self._factory = retriever_factory or _default_retriever_factory
        self._build_error = ""

    # ------------------------------------------------------------------ #
    @property
    def retriever(self) -> Any:
        if self._retriever is None and not self._build_error:
            try:
                self._retriever = self._factory()
            except Exception as exc:                 # noqa: BLE001
                self._build_error = f"{type(exc).__name__}: {exc}"
        return self._retriever

    def attach_retriever(self, retriever: Any) -> "StructuredSummarizerTool":
        self._retriever = retriever
        self._build_error = ""
        return self

    def attach_llm(self, llm: Any) -> "StructuredSummarizerTool":
        self._llm = llm
        return self

    def is_available(self) -> bool:
        return not self._build_error

    def unavailable_reason(self) -> str:
        return self._build_error

    # ------------------------------------------------------------------ #
    def run(
        self,
        paper: str = "",
        text: str = "",
        max_chars: Any = DEFAULT_TEXT_BUDGET,
        **kwargs: Any,
    ) -> ToolResult:
        try:
            budget = int(max_chars)
        except (TypeError, ValueError):
            budget = DEFAULT_TEXT_BUDGET
        budget = max(500, min(budget, 20000))

        raw_text = (text or "").strip()
        target: Optional[PaperRef] = None
        if not raw_text:
            papers = list_papers(self.retriever)
            if not papers:
                raise ToolError(
                    "知识库中没有论文，也没有传入 text",
                    suggestion="请用 paper 指定已入库论文，或直接用 text 参数传入待摘要文本。",
                )
            hint = (paper or "").strip()
            if not hint:
                lines = ["请指定要摘要的论文（paper 参数）："]
                lines += [f"- {item.name}" for item in papers[:20]]
                return ToolResult(
                    ok=False,
                    content="\n".join(lines),
                    error="未指定论文",
                    metadata={"papers": [item.to_dict() for item in papers]},
                )
            matches = match_papers(papers, hint, limit=3)
            if not matches:
                raise ToolError(
                    f"没有匹配「{hint}」的论文",
                    suggestion="可用论文：" + "、".join(item.name for item in papers[:10]),
                )
            if len(matches) > 1 and matches[0].score < 0.9:
                lines = [f"「{hint}」匹配到多篇论文，无法确定："]
                lines += [f"- {item.name}（{item.score:.2f}）" for item in matches]
                return ToolResult(
                    ok=False,
                    content="\n".join(lines),
                    error="论文指称不唯一",
                    metadata={"candidates": [item.to_dict() for item in matches]},
                )
            target = matches[0]

        # ---- 离线路径：按小节线索抽证据句 ----
        sections: List[Dict[str, Any]] = []
        if target is not None:
            for title, cues in SECTION_CUES:
                evidence = evidence_sentences(target.chunks, cues, top_k=_SECTION_EVIDENCE)
                sections.append({"section": title, "cues": cues, "evidence": evidence})
            source_label = target.name
            available_chars = target.char_count
        else:
            from src.models import Chunk

            chunk = Chunk.create(raw_text, source="(inline text)")
            for title, cues in SECTION_CUES:
                evidence = evidence_sentences([chunk], cues, top_k=_SECTION_EVIDENCE)
                sections.append({"section": title, "cues": cues, "evidence": evidence})
            source_label = "(inline text)"
            available_chars = len(raw_text)

        lines = [f"结构化摘要：{source_label}", ""]
        empty_sections: List[str] = []
        for section in sections:
            lines.append(f"## {section['section']}")
            if section["evidence"]:
                for item in section["evidence"]:
                    location = f"{item['name']} 第 {item['page']} 页" if item.get("page") else item["name"]
                    lines.append(f"- {item['sentence']}（{location}）")
            else:
                lines.append("- 未在原文中检索到该小节对应的内容（证据不足，不臆测）。")
                empty_sections.append(section["section"])
            lines.append("")

        llm_info = self._maybe_llm_summary(target, raw_text, budget, lines)
        degraded = bool(empty_sections) or not any(s["evidence"] for s in sections)

        return ToolResult(
            ok=True,
            content="\n".join(lines).strip(),
            error="" if not degraded else f"以下小节证据不足：{empty_sections}",
            metadata={
                "source": source_label,
                "paper": target.to_dict() if target else None,
                "sections": sections,
                "empty_sections": empty_sections,
                "available_chars": available_chars,
                "llm": llm_info,
                "degraded": degraded,
            },
        )

    # ------------------------------------------------------------------ #
    def _maybe_llm_summary(
        self,
        target: Optional[PaperRef],
        raw_text: str,
        budget: int,
        lines: List[str],
    ) -> Dict[str, Any]:
        if self._llm is None:
            return {"used": False, "reason": "未提供 LLM，返回可核查的证据摘录"}

        body = raw_text if raw_text else (target.text(max_chars=budget) if target else "")
        if not body.strip():
            return {"used": False, "reason": "没有可用的正文"}

        prompt = (
            "你是科研文献摘要助手。请仅依据下面给出的论文正文，输出四段式结构化摘要，"
            "严格使用四个小标题：背景、方法、结果、结论。每段 2-3 句话，"
            "不要编造正文中没有的数据或结论；正文未提及的部分请写「原文未提及」。\n\n"
            f"【论文正文】\n{body[:budget]}"
        )
        try:
            output = self._llm.generate(
                [{"role": "user", "content": prompt}], temperature=0.2, max_tokens=700
            )
        except Exception as exc:                     # noqa: BLE001
            lines.append(f"（提示：LLM 摘要生成失败，已返回离线证据摘录。原因：{exc}）")
            return {"used": False, "error": f"{type(exc).__name__}: {exc}"}

        text = (getattr(output, "text", "") or "").strip()
        if text:
            lines.append("## 模型归纳摘要（基于同一份正文）")
            lines.append(text)
        return {
            "used": bool(text),
            "model": getattr(output, "model", ""),
            "prompt_tokens": getattr(output, "prompt_tokens", 0),
            "completion_tokens": getattr(output, "completion_tokens", 0),
            "text": text,
        }
