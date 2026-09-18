"""论文对比工具（方案 5.3.2 第 3 项）。

输入两篇论文（文件名或其中片段），按维度对比 **研究方法 / 数据集 / 实验结果**。

两条路径，默认优先"可溯源"的那条
--------------------------------
- **离线路径（默认）**：在每篇论文内部做 BM25 检索，抽出与每个维度最相关的
  原文句子，拼成左右对照的证据表 —— 只摘录、不编造，每格都可回溯到页码。
- **LLM 路径（可选）**：额外让模型基于上面的证据写一段综合对比。
  模型不可用时**自动降级回证据表**并给出提示，不会让整个工具失败。

为什么不做成"直接把两篇全文丢给模型"：4GB 显存内的 1.5B 模型面对两篇长文会
严重超上下文，且容易编造数据。证据表先压缩、再让模型归纳，才跑得动也可核查。
"""

from __future__ import annotations

import re
from typing import Any, Callable, Dict, List, Optional, Sequence

from src.tools._corpus import (
    PaperRef,
    evidence_sentences,
    list_papers,
    match_papers,
    search_within,
)
from src.tools.base import BaseTool, ToolError, ToolResult

DEFAULT_ASPECTS = ["研究方法", "数据集", "实验结果"]
_ASPECT_QUERIES: Dict[str, str] = {
    "研究方法": "方法 框架 模型 算法 我们提出 本文提出 architecture method",
    "数据集": "数据集 语料 训练集 测试集 ImageNet dataset benchmark",
    "实验结果": "实验结果 准确率 性能 提升 对比 accuracy result improvement",
}
_EVIDENCE_PER_CELL = 2


def _cell(text: str, *, max_chars: int = 220) -> str:
    """把证据文本压成适合放进 Markdown 表格的单元格。"""
    flat = re.sub(r"\s+", " ", (text or "").strip())
    flat = flat.replace("|", "/")
    if len(flat) > max_chars:
        flat = flat[:max_chars].rstrip() + "…"
    return flat or "—"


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


class PaperCompareTool(BaseTool):
    """对比两篇论文的方法、数据集与实验结果。"""

    name = "paper_compare"
    description = (
        "对比两篇论文，按指定维度（默认：研究方法、数据集、实验结果）给出带页码溯源的左右对照表。"
        "paper_a / paper_b 填论文文件名或其中片段。"
    )
    parameters = {
        "type": "object",
        "properties": {
            "paper_a": {"type": "string", "description": "第一篇论文的文件名或片段。"},
            "paper_b": {"type": "string", "description": "第二篇论文的文件名或片段。"},
            "aspects": {
                "type": "array",
                "items": {"type": "string"},
                "description": f"对比维度，默认 {DEFAULT_ASPECTS}。",
            },
        },
        "required": ["paper_a", "paper_b"],
    }
    aliases = {
        "paper1": "paper_a", "paperA": "paper_a", "first": "paper_a", "a": "paper_a",
        "paper2": "paper_b", "paperB": "paper_b", "second": "paper_b", "b": "paper_b",
        "dimensions": "aspects", "fields": "aspects",
    }
    primary_parameter = "paper_a"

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

    def attach_retriever(self, retriever: Any) -> "PaperCompareTool":
        self._retriever = retriever
        self._build_error = ""
        return self

    def attach_llm(self, llm: Any) -> "PaperCompareTool":
        self._llm = llm
        return self

    def is_available(self) -> bool:
        return not self._build_error

    def unavailable_reason(self) -> str:
        return self._build_error

    # ------------------------------------------------------------------ #
    def _resolve(self, hint: str, papers: Sequence[PaperRef], role: str) -> PaperRef:
        matches = match_papers(papers, hint, limit=3)
        if not matches:
            raise ToolError(
                f"{role}「{hint}」在知识库中找不到",
                suggestion="可用论文：" + "、".join(p.name for p in papers[:10]),
            )
        if len(matches) > 1 and matches[0].score < 0.9:
            options = "；".join(f"{m.name}（{m.score:.2f}）" for m in matches)
            raise ToolError(
                f"{role}「{hint}」匹配到多篇论文：{options}",
                suggestion="请给出更完整的文件名。",
            )
        return matches[0]

    def _aspect_evidence(self, paper: PaperRef, aspect: str) -> List[Dict[str, Any]]:
        query = _ASPECT_QUERIES.get(aspect, aspect)
        hits = search_within(paper.chunks, query, top_k=6)
        if hits:
            chunks = [hit.chunk for hit in hits]
        else:
            chunks = paper.ordered_chunks()[:8]
        return evidence_sentences(chunks, query, top_k=_EVIDENCE_PER_CELL)

    def run(
        self,
        paper_a: str,
        paper_b: str,
        aspects: Optional[Any] = None,
        **kwargs: Any,
    ) -> ToolResult:
        papers = list_papers(self.retriever)
        if not papers:
            raise ToolError(
                "知识库中没有论文，无法对比",
                suggestion="请先导入文献并建立索引。",
            )

        first = self._resolve((paper_a or "").strip(), papers, "第一篇论文")
        second = self._resolve((paper_b or "").strip(), papers, "第二篇论文")
        if first.doc_id == second.doc_id:
            raise ToolError(
                "两篇论文是同一篇，无法对比",
                suggestion="请给出两篇不同的论文。",
            )

        aspect_list = [
            str(item).strip() for item in (aspects or DEFAULT_ASPECTS) if str(item).strip()
        ] or DEFAULT_ASPECTS
        aspect_list = aspect_list[:6]

        rows: List[Dict[str, Any]] = []
        for aspect in aspect_list:
            left = self._aspect_evidence(first, aspect)
            right = self._aspect_evidence(second, aspect)
            rows.append({"aspect": aspect, "a": left, "b": right})

        lines: List[str] = [
            f"《{first.name}》 vs 《{second.name}》对比",
            "",
            f"| 维度 | {first.name} | {second.name} |",
            "| --- | --- | --- |",
        ]
        for row in rows:
            left_text = " ".join(item["sentence"] for item in row["a"]) or "未检索到相关内容"
            right_text = " ".join(item["sentence"] for item in row["b"]) or "未检索到相关内容"
            lines.append(f"| {row['aspect']} | {_cell(left_text)} | {_cell(right_text)} |")

        lines.append("")
        lines.append("证据出处：")
        for row in rows:
            for side, label in ((row["a"], first.name), (row["b"], second.name)):
                for item in side:
                    location = f"{item['name']} 第 {item['page']} 页" if item.get("page") else item["name"]
                    lines.append(f"- [{row['aspect']}] {label}：{location} —— {_cell(item['sentence'], max_chars=120)}")

        llm_note = self._maybe_llm_summary(first, second, rows, lines)
        degraded = not bool(first.chunks and second.chunks)

        return ToolResult(
            ok=True,
            content="\n".join(lines),
            error="" if not degraded else "有一侧论文没有可用正文，对比结果不完整",
            metadata={
                "papers": [first.to_dict(), second.to_dict()],
                "aspects": aspect_list,
                "rows": rows,
                "llm": llm_note,
                "degraded": degraded,
            },
        )

    # ------------------------------------------------------------------ #
    def _maybe_llm_summary(
        self,
        first: PaperRef,
        second: PaperRef,
        rows: Sequence[Dict[str, Any]],
        lines: List[str],
    ) -> Dict[str, Any]:
        """有 LLM 时追加一段综合对比；失败则如实标注并保留证据表。"""
        if self._llm is None:
            return {"used": False, "reason": "未提供 LLM，仅返回可溯源的证据表"}

        evidence_block: List[str] = []
        for row in rows:
            evidence_block.append(f"【{row['aspect']}】")
            for item in row["a"]:
                evidence_block.append(f"- A（{item['name']} 第 {item['page']} 页）：{item['sentence']}")
            for item in row["b"]:
                evidence_block.append(f"- B（{item['name']} 第 {item['page']} 页）：{item['sentence']}")

        prompt = (
            "你是科研文献对比助手。仅依据下面提供的原文证据，对比两篇论文的差异，"
            "不要引入证据之外的信息；证据不足的维度请直接写「证据不足」。\n\n"
            f"论文 A：{first.name}\n论文 B：{second.name}\n\n"
            + "\n".join(evidence_block)
            + "\n\n请用 4-6 条要点给出对比结论，每条注明维度。"
        )
        try:
            output = self._llm.generate(
                [{"role": "user", "content": prompt}], temperature=0.2, max_tokens=600
            )
        except Exception as exc:                     # noqa: BLE001
            lines.append("")
            lines.append(f"（提示：LLM 综合对比生成失败，已保留证据表。原因：{exc}）")
            return {"used": False, "error": f"{type(exc).__name__}: {exc}"}

        text = (getattr(output, "text", "") or "").strip()
        if text:
            lines.append("")
            lines.append("综合对比（模型基于上述证据归纳）：")
            lines.append(text)
        return {
            "used": bool(text),
            "model": getattr(output, "model", ""),
            "prompt_tokens": getattr(output, "prompt_tokens", 0),
            "completion_tokens": getattr(output, "completion_tokens", 0),
            "text": text,
        }
