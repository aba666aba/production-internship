"""模块二 5.2.1 · RAG 专用 Prompt 模板。

对应方案要求：Prompt 模板应包含 **系统角色设定 + 检索上下文 + 用户问题 +
输出格式要求** 四个部分，并支持"上下文智能拼接"与"引用溯源"。

模板设计的三条核心约束（写入《Prompt 模板设计文档》）：

1. **只用给定资料** —— 明确禁止用模型自身知识补充，这是把幻觉从"不可见"
   变成"可核查"的前提；检索无结果时走独立的降级模板，而不是让模型自由发挥。
2. **强制引用标记** —— 要求每句结论后附 ``[n]``，指向给定资料的编号。
   编号由本模块在拼接上下文时生成，与 :mod:`src.generation.citation`
   的解析逻辑一一对应。
3. **承认不知道** —— 显式给出"资料不足"这一合法输出，避免模型编造。
   实践表明这一条对科研场景的引用准确性影响最大。

模板带版本号（``PROMPT_VERSION``），便于实验记录"Prompt 迭代前后"的对比数据。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from src.models import RetrievedChunk
from src.text_utils import estimate_tokens, truncate_by_tokens

PROMPT_VERSION = "rag-v1.3"

# --------------------------------------------------------------------------- #
# 模板正文
# --------------------------------------------------------------------------- #
SYSTEM_PROMPT = """你是一名严谨的科研助手，负责基于用户提供的文献资料回答问题。

必须遵守的规则：
1. 只依据【资料】部分的内容作答，不得使用你的先验知识补充或推测。
2. 每个事实性结论后面必须标注来源编号，格式为 [1]、[2]，可同时标注多个如 [1][3]。
3. 如果【资料】不足以回答问题，必须明确回答"根据当前知识库中的资料，无法确定……"，
   并说明缺少哪方面的信息。禁止编造文献、作者、数据或结论。
4. 当资料之间存在冲突时，分别列出各方观点及其来源编号，不要擅自取舍。
5. 使用简洁、专业的中文作答；保留专业术语的英文原文（如 BatchNormalization）。
6. 引用编号只能使用【资料】中实际出现的编号，不得引用不存在的编号。
7. **数值与结论必须与资料逐字一致**：百分比、误差值、速度（如每秒帧数）、参数量、
   超参数等一律照抄资料原文，不得换算、不得取整、不得由"原始值 + 提升幅度"自行相加
   推断新值。若资料没有直接给出某个数值，就不要给出该数值。
8. **资料里出现编号、`[n]` 之类的标记属于原文内容**，不要把它们当作你要输出的引用编号，
   也不要照抄进答案。
9. **答案不得重复**：同一个结论只陈述一次，不要整段或整句重复输出；
   回答控制在必要长度内，列点不超过 6 条。
10. **不得把参考文献列表当作答案依据**：资料里若出现参考文献列表、引用格式（含作者、刊名、
    卷期、页码）等条目，那是原论文的参考文献信息，**不能用来回答用户问题**，
    也不得据此罗列或推测作者姓名与文献标题。遇到这种情况直接说明"资料中未见直接相关说明"。"""

QA_TEMPLATE = """【资料】
{context}

【用户问题】
{question}
【资料结束】

【输出格式要求】
- 先给出直接回答（不要以"根据资料"开头）
- 每个结论后标注来源编号，如 [1]
- 若需要对比多个来源，用分点列出
- 资料不足时直接说明缺少什么信息，不要编造
- 只使用上面【资料】中标注了编号的内容，不要引用其他编号"""

DEGRADED_TEMPLATE = """【用户问题】
{question}

【当前情况】
知识库中没有检索到与该问题相关的文献资料。

【输出格式要求】
- 首先明确说明"当前知识库中未找到相关文档"
- 然后仅基于你自己的通用知识给出简要说明，并明确标注这部分内容未经验证、
  不来自知识库
- 建议用户上传相关论文或换个问法"""


# --------------------------------------------------------------------------- #
# 上下文拼接
# --------------------------------------------------------------------------- #
@dataclass
class ContextBuildResult:
    """拼接结果：上下文字符串 + 实际纳入的来源编号映射。"""

    text: str
    used_hits: List[RetrievedChunk] = field(default_factory=list)
    dropped: int = 0
    truncated: bool = False
    tokens: int = 0

    @property
    def labels(self) -> List[str]:
        return [f"[{i}]" for i in range(1, len(self.used_hits) + 1)]


#: 资料块进入 Prompt 前需要剔除的排版噪声（模式, 替换文本）。
#: 这些内容对模型没有信息价值，却会占 Token、并在抽取式生成时被误当成答案
#: （例如 "## Results" 会被切成一个"句子"）。
_CONTEXT_NOISE: Tuple[Tuple[re.Pattern, str], ...] = (
    (re.compile(r"(?m)^[ \t]*#{1,6}[ \t]*.*$"), ""),                    # Markdown 标题行
    (re.compile(r"(?m)^[ \t]*\|.*\|[ \t]*$"), ""),                      # Markdown 表格行
    (re.compile(r"(?m)^[ \t]*[-=]{3,}[ \t]*$"), ""),                    # 水平分割线
    (re.compile(r"[ \t]*##[ \t]+(?=[\u4e00-\u9fffA-Za-z])"), "\n"),     # 句中残留的标题符
    (re.compile(r"(?m)^\s*[|>][ \t]*"), ""),                            # 行首表格/引用符
)


def clean_context_text(text: str) -> str:
    """剔除资料块中的 Markdown 排版噪声。"""
    for pattern, replacement in _CONTEXT_NOISE:
        text = pattern.sub(replacement, text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def format_context_block(index: int, hit: RetrievedChunk) -> str:
    """把单条检索结果格式化为带编号与出处的资料条目。

    出处标注（文件名 + 页码）直接写进 Prompt，让模型在组织答案时
    能够把"这个结论来自哪里"一并说清楚，而不是事后由程序猜测。
    """
    chunk = hit.chunk
    name = chunk.source.rsplit("/", 1)[-1].rsplit("\\", 1)[-1] or "未知文档"
    location = f"{name} 第 {chunk.page} 页" if chunk.page else name
    body = clean_context_text(chunk.text)
    return f"[{index}] 出处：{location}\n{body}"


def build_context(
    hits: Sequence[RetrievedChunk],
    *,
    max_tokens: int = 3000,
    max_chunks: Optional[int] = None,
    order: str = "relevance",
) -> ContextBuildResult:
    """智能拼接检索上下文。

    对应方案"实现上下文的智能拼接策略：按相关性排序、动态截断超长上下文"：

    - **按相关性排序** —— 检索结果本就按分数降序；``order="source"`` 时
      按文档聚合，便于模型做跨篇对比（同一篇论文的内容相邻）。
    - **动态截断** —— 逐条累加，超出 ``max_tokens`` 即停止；单条超长时
      按句边界截断而不是直接丢弃，尽量保住信息。
    """
    selected = list(hits)
    if order == "source":
        # 稳定排序：分数高的文档排前面，同文档内保持原有名次
        selected.sort(key=lambda h: (h.chunk.source, h.rank))
    if max_chunks is not None:
        selected = selected[:max_chunks]

    blocks: List[str] = []
    used: List[RetrievedChunk] = []
    dropped = 0
    truncated = False
    budget = max_tokens

    for hit in selected:
        index = len(used) + 1
        block = format_context_block(index, hit)
        cost = estimate_tokens(block)

        if cost <= budget:
            blocks.append(block)
            used.append(hit)
            budget -= cost
            continue

        if budget > 120:                       # 还有余量，截断后纳入
            trimmed = truncate_by_tokens(hit.chunk.text, max(budget - 20, 40))
            if trimmed:
                blocks.append(
                    f"[{index}] 出处：{hit.chunk.source}（内容因长度限制被截断）\n{trimmed}"
                )
                used.append(hit)
                truncated = True
                budget = 0
                dropped += len(selected) - len(used)
                break

        dropped += 1

    text = "\n\n".join(blocks) if blocks else "（无资料）"
    return ContextBuildResult(
        text=text,
        used_hits=used,
        dropped=dropped,
        truncated=truncated,
        tokens=max_tokens - budget,
    )


# --------------------------------------------------------------------------- #
# Prompt 组装
# --------------------------------------------------------------------------- #
@dataclass
class BuiltPrompt:
    """最终送入模型的 Prompt。"""

    system: str
    user: str
    version: str = PROMPT_VERSION
    degraded: bool = False
    context: Optional[ContextBuildResult] = None
    extra: Dict[str, Any] = field(default_factory=dict)

    @property
    def estimated_tokens(self) -> int:
        return estimate_tokens(self.system) + estimate_tokens(self.user)

    def to_messages(self) -> List[Dict[str, str]]:
        """转为 OpenAI / Ollama 通用的消息格式。"""
        return [
            {"role": "system", "content": self.system},
            {"role": "user", "content": self.user},
        ]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "version": self.version,
            "system": self.system,
            "user": self.user,
            "degraded": self.degraded,
            "estimated_tokens": self.estimated_tokens,
            "context_chunks": len(self.context.used_hits) if self.context else 0,
            "context_dropped": self.context.dropped if self.context else 0,
            "context_truncated": self.context.truncated if self.context else False,
        }


def build_qa_prompt(
    question: str,
    hits: Sequence[RetrievedChunk],
    *,
    max_context_tokens: int = 3000,
    max_chunks: Optional[int] = None,
    order: str = "relevance",
    system_prompt: str = SYSTEM_PROMPT,
) -> BuiltPrompt:
    """构造正常的 RAG 问答 Prompt。"""
    context = build_context(hits, max_tokens=max_context_tokens,
                            max_chunks=max_chunks, order=order)
    user = QA_TEMPLATE.format(context=context.text, question=question.strip())
    return BuiltPrompt(system=system_prompt, user=user, context=context)


def build_degraded_prompt(
    question: str,
    *,
    system_prompt: str = SYSTEM_PROMPT,
    reason: str = "检索无结果",
) -> BuiltPrompt:
    """构造降级 Prompt（检索无结果时使用，对应 5.2.3 一级降级）。"""
    user = DEGRADED_TEMPLATE.format(question=question.strip())
    return BuiltPrompt(
        system=system_prompt,
        user=user,
        degraded=True,
        extra={"reason": reason},
    )


#: 供前端展示与文档说明
TEMPLATE_CATALOG: Tuple[Dict[str, str], ...] = (
    {"name": "rag_qa", "version": PROMPT_VERSION,
     "desc": "标准 RAG 问答：强制引用编号、禁止使用先验知识"},
    {"name": "rag_qa_degraded",
     "desc": "检索无结果时的降级模板：明确告知资料缺失并标注未验证内容"},
)
