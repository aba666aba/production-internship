"""模块三 · 工具选择路由（方案 5.3.3 第一项）。

要解决的问题
------------
ReAct 循环每多走一轮 LLM 推理就多花一次 Token。而有一类问题**根本不需要推理**：

- "今天几号" → 直接调 ``current_time``，不需要检索、也不需要模型
- "3.14 乘以 2.56 等于多少" → 直接调 ``calculator``（这正是方案里说的
  "省 80% Token" 的场景）
- "帮我提取这段文字的关键词" → 直接调 ``keyword_extract``

路由分两级，**保守优先**：

============  ==========================================================
级别           行为
============  ==========================================================
提示（hint）   把判断结果作为"路由提示"写进 System Prompt，
               模型仍可自主改主意 —— 置信度中等时只做这一步
短路（shortcut） 置信度 ≥ ``shortcut_confidence`` 且规则唯一时，
               循环层直接执行该工具、跳过 LLM 推理，省下全部推理 Token
============  ==========================================================

规则用正则 + 关键词，不用模型：路由本身要是"零成本"的，否则省不出 Token。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from src.tools.calculator import normalize_expression

# 规则表：(问题类型, 目标工具, 正则, 基础置信度, 是否允许短路)
# 顺序即优先级：越靠前越先判定（同类多个规则取最高分）
_RULES: Tuple[Tuple[str, str, str, float, bool], ...] = (
    (
        "time",
        "current_time",
        r"(今天|今日|现在|当前|此刻)[^。？?]{0,6}(几号|几点|日期|时间|星期|礼拜|周几)"
        r"|现在是(几号|几点)|current\s+time|what\s+time|今天星期几|今年是哪一?年",
        0.95,
        True,
    ),
    (
        "arithmetic",
        "calculator",
        r"(计算|算一下|算算|等于多少|等于几|求值|相乘|相除|乘以|除以|的平方|的立方|开方|阶乘)",
        0.88,
        True,
    ),
    (
        "metadata",
        "paper_meta",
        r"(论文的?)?(标题|题目)(是什么|叫什么|是)"
        r"|(作者|第一作者|通讯作者)是谁|谁(写|发表)的|(发表|出版|投稿)年份|哪一年发表"
        r"|DOI|doi|数字对象标识|期刊名|会议名",
        0.85,
        False,
    ),
    (
        "comparison",
        "paper_compare",
        r"(对比|比较|区别|差异|不同(之处|点)?|谁更好|哪个更好|vs\.?|versus|相比)",
        0.85,
        False,
    ),
    (
        "keywords",
        "keyword_extract",
        r"(提取|抽|找|给).{0,6}(关键词|关键字|主题词)|关键词(有哪些|是什么)|核心词",
        0.85,
        False,
    ),
    (
        "summarizing",
        "summarizer",
        r"(总结|概括|归纳|速览|介绍一下|讲了什么|主要(内容|贡献)|写个摘要|生成摘要|文献综述)",
        0.82,
        False,
    ),
    (
        "web",
        "web_search",
        r"(联网|上网|网上|搜索一下|查一下最新|最新进展|新闻|官网|百度|谷歌|google|github)",
        0.72,
        False,
    ),
    (
        "knowledge_base",
        "kb_search",
        r"(论文|文献|文章|资料|知识库|数据集|准确率|实验结果|消融|方法|模型|算法|架构"
        r"|训练|推理|公式|图表|结论|创新点|作者提出|文中|书里|教材"
        # 指标/度量类词：评测集里有 9 条问法只提指标名（如"EFFNet 的 mAP50 是多少"、
        # "FSS-YOLO 的平均精度均值和轻量化效果如何"）。原词表不含这些词 → 一律落到
        # unknown 兜底（工具仍是 kb_search，但置信度只有 0.4，看着像判定失败）。
        r"|指标|精度|参数量|计算量|平均精度均值|查准率|召回率"
        r"|mAP\d*|AP\d*|FPS|IoU|PSNR|BLEU)",
        0.78,
        False,
    ),
    (
        "smalltalk",
        "",
        r"^(你好|您好|hi|hello|hey|在吗|谢谢|感谢|你是谁|你叫什么|介绍一下你自己|再见|拜拜)[！!。.？?~]*$",
        0.9,
        True,
    ),
    (
        "domain_definition",
        "kb_search",
        # 句式（什么是/解释一下/介绍一下/…）+ 领域词，两者都命中才成立；
        # 用「.*」连接是因为连接词不固定（什么是｜解释一下｜什么）。
        r"(什么是|什么叫|啥是|解释一下|讲讲|说说|简述|介绍一下|科普).*"
        r"(神经网络|深度学习|机器学习|人工智能|卷积|池化|汇聚|感受野|激活函数|反向传播"
        r"|梯度|损失函数|过拟合|正则化|前馈|感知机|残差|循环|注意力|自注意力|多头"
        r"|Transformer|编码器|解码器|词向量|嵌入|预训练|微调|迁移学习|扩散|生成对抗|GAN"
        r"|优化器|学习率|批大小|数据集|准确率|召回率|评测指标|消融|模型结构|网络结构"
        r"|算法|公式|教材)",
        0.8,
        False,
    ),
    (
        "general",
        "",
        r"^(什么是|什么是叫做|解释一下|科普|讲讲|说说)",
        0.62,
        False,
    ),
)

_COMPILED: Tuple[Tuple[str, str, re.Pattern, float, bool], ...] = tuple(
    (kind, tool, re.compile(pattern, re.IGNORECASE), confidence, shortcut)
    for kind, tool, pattern, confidence, shortcut in _RULES
)

# 纯算式：只有数字与运算符（去掉口语噪声后）
_PURE_MATH_RE = re.compile(r"^[\d\s\.\+\-\*/%\(\)\^]+$")
_HAS_OPERATOR_RE = re.compile(r"[\+\-\*/%^]|乘以|除以|加|减")

# 多意图信号：出现这些词或两个以上问号，说明一句话里问了好几件事，
# 此时**不允许短路**（短路只执行一个工具，会漏掉其余诉求）
_MULTI_INTENT_RE = re.compile(r"(顺便|同时|还要|并且|以及|另外|然后|再帮|顺便帮)|[？?][^？?]*[？?]")

# 「为什么…要…」这类**解释原因**的句式：即使句子里出现「计算」字样（如"计算量"）
# 也不是要真的算数，不能交给计算器。
# 实测踩坑：问题「为什么坚果计数模型要优先追求参数量与计算量的下降？」被判成算式，
# 路由把检索题交给了 calculator（工具选择准确率因此 33/34）。
_WHY_QUESTION_RE = re.compile(r"为什么|为何|什么原因|原因是什么|怎么(会|能)|有何好处|有何意义")

# 语料覆盖的领域词表：命中说明问题**在本地知识库里能查到**，应先检索再回答。
# 用途：把「什么是神经网络」这类"看着像通用概念"的问题从"直接回答"改判为检索 ——
# 否则路由不给检索建议，模型就会自己乱挑工具（实测它挑了 current_time 并重复调用，
# 最后被死循环保护终止，用户只拿到一句"未能形成完整回答"）。
_DOMAIN_TERMS = (
    # 神经网络家族
    "神经网络", "深度学习", "机器学习", "人工智能", "卷积", "池化", "汇聚", "感受野",
    "激活函数", "反向传播", "梯度", "损失函数", "过拟合", "正则化", "Dropout", "批量归一化",
    "批归一化", "前馈", "感知机", "多层", "残差", "循环神经网络", "长短期记忆", "LSTM", "GRU",
    "注意力机制", "自注意力", "多头", "Transformer", "transformer", "transformer架构",
    "编码器", "解码器", "词向量", "嵌入", "表示学习", "预训练", "微调", "迁移学习",
    "卷积神经网络", "CNN", "RNN", "GAN", "扩散模型", "ViT", "Swin", "DETR",
    # 训练与评测
    "优化器", "学习率", "随机梯度下降", "SGD", "Adam", "批大小", "epoch", "迭代",
    "数据集", "准确率", "精确率", "召回率", "F1", "损失", "评测指标", "消融",
    # 教材/论文用语
    "教材", "论文", "文献", "书里", "文中", "模型结构", "网络结构", "算法", "公式",
)

# 「什么是 X / 解释一下 X / X 是什么」这类**请求解释**的句式
_DEFINITION_RE = re.compile(
    r"什么是|什么叫|啥是|是何含义|是什么(意思)?|解释一下|讲讲|简述|介绍一下"
)

# 非领域词表：命中说明是通用/生活类问题，不该为了它去检索知识库
_NON_DOMAIN_RE = re.compile(
    r"HTTP|CSS|咖啡|天气|股票|股票市场|足球|篮球|演唱|电影|明星|菜谱|做饭|旅游"
)

# --------------------------------------------------------------------------- #
# 对象约束（BC-D01）：元信息类规则必须"有明确对象"才成立
# --------------------------------------------------------------------------- #
# 明确指代某一篇文献的说法。
#
# 注意："这篇论文"算**指代**，但要区分"问这篇论文本身"还是"问这篇论文里的内容"：
# 前者（标题/DOI/发表在哪个期刊）才该走元信息工具；后者（作者是谁、实验结果如何）
# 的答案在正文里，走检索工具。当前语料 58 题里唯一被判错的一条就是后者：
# 「小麦三种叶部病害检测这篇论文的作者是谁，发表在什么期刊」——答案在题首块正文里。
_SINGLE_PAPER_RE = re.compile(
    r"这(一)?(篇|部|份)?(论文|文献|文章|研究)|该(篇|论文|文献|研究)|本(篇|论文|文献|研究)"
    r"|上面(那|这)?篇|刚才(那|这)?(篇|论文)|这篇|那篇|此文"
)

# 「论文」本身作为被提问对象（"这篇论文的标题/DOI/期刊名是什么"）——此时才走元信息工具。
# 只列**首页标注类**字段（标题 / DOI / 期刊名 / 年份），且**排除"作者"**：
#
# 为什么排除作者（BC-D01 的关键）：作者、实验数值这类信息要从正文/题首块读出，
# 用检索就能准确回答；而 `paper_meta` 是按论文名定位的工具，问"作者是谁"却没有对象时
# 它只能猜最相似的一篇，反而把本该走检索的问题抢走 —— 当前语料 58 题里唯一被判错的
# 就是「小麦三种叶部病害检测这篇论文的作者是谁，发表在什么期刊」。
#
# 写法说明：字段与问法之间允许**任意空白**（用户会写「DOI 是多少」），
# 但整句里一旦出现"作者"，说明问的是正文事实，直接判为不成立。
_PAPER_AS_OBJECT_RE = re.compile(
    r"(?:论文|文献|文章)\s*的?\s*(?:标题|题目|DOI|doi|期刊名|会议名|发表年份|出版年份)"
    r"|(?:标题|题目|DOI|doi|期刊名|会议名)\s*(?:是|为|是什么|是多少|多少)"
)

# 对比需要"两侧对象"信号：显式比较词，或 X 与/和 Y 之间的不同/差异。
# 排除"这个技术有什么优势"这类单侧提问——它只是问事实，不是对比任务。
_TWO_SIDE_RE = re.compile(
    r"对比|比较|相比|vs\.?|versus|谁更好|哪个更好|两者的?(区别|差异|不同)"
    r"|.{2,40}(与|和|跟).{2,40}(的)?(区别|差异|不同)"
)


def corpus_paper_terms() -> Tuple[str, ...]:
    """从**本地语料**里取论文名片段，作为"问题是否指向某篇论文"的词表。

    为什么要读语料而不是写死词表：元信息工具（`paper_meta`）是"按论文名查元数据"，
    路由要判断"问句里有没有点出某一篇"。把语料文件名切片后即可覆盖任意语料，
    换方向重跑时无需改代码。

    切片规则：按标点切成片段 → 去掉通用套话（基于/的/研究/方法…）→ 保留 ≥5 字的片段，
    例如 `基于改进YOLO的坚果计数方法` → `改进YOLO的坚果计数`。
    读不到语料时返回空元组，路由退化为"仅按明确指代判断"，不会报错。
    """
    global _CORPUS_TERMS
    if _CORPUS_TERMS is not None:
        return _CORPUS_TERMS

    terms: List[str] = []
    try:
        from src.config import settings

        candidates = [Path(settings.vector_store_dir).resolve().parent / "raw",
                      Path(settings.vector_store_dir).parent / "raw"]
        raw_dir = next((p for p in candidates if p.is_dir()), None)
        if raw_dir is not None:
            for pdf in sorted(raw_dir.glob("*.pdf")):
                for segment in re.split(r"[_\-—,，.。:：;；()（）\[\]【】\s]+", pdf.stem):
                    cleaned = _strip_generic_words(segment.strip())
                    if len(cleaned) >= 5:
                        terms.append(cleaned)
    except Exception:                                            # noqa: BLE001
        terms = []

    _CORPUS_TERMS = tuple(dict.fromkeys(terms))
    return _CORPUS_TERMS


def _strip_generic_words(segment: str) -> str:
    """去掉论文标题里的通用套话，保留有区分度的核心片段。"""
    text = segment
    for word in _GENERIC_TITLE_WORDS:
        text = text.replace(word, "")
    for word in _GENERIC_TRAILING_WORDS:
        if text.endswith(word):
            text = text[: -len(word)]
    # 去掉片段中间的连接助词（如「改进YOLO的坚果计数」里的「的」）
    text = text.replace("的", "").strip()
    return text


#: 论文标题里的通用套话（去掉后剩下的片段才有区分度）
_GENERIC_TITLE_WORDS = frozenset({
    "基于", "一种", "深度学习", "机器视觉", "神经网络", "人工智能", "图像", "目标",
})

#: 常见结尾套话
_GENERIC_TRAILING_WORDS = ("研究", "方法", "算法", "技术", "应用", "分析", "设计",
                           "试验", "进展", "综述", "模型", "系统", "调查")

_CORPUS_TERMS: Optional[Tuple[str, ...]] = None


def has_paper_object(question: str) -> bool:
    """元信息工具（`paper_meta`）的**对象约束**：问句是否真的在问"某篇论文本身"。

    成立条件：问句里出现**首页标注类**字段（标题 / DOI / 期刊名 / 年份）作为被提问对象。

    **不成立**的典型情形（BC-D01 的教训）：
    - 「作者是谁」—— 没有对象，无法定位到哪一篇；
    - 「小麦三种叶部病害检测这篇论文的作者是谁，发表在什么期刊」——
      虽然点出了论文名、也问了期刊，但**作者信息在正文题首块里**，
      答案应由检索给出；硬判元信息会把本该走检索的问题抢走
      （当前语料 58 题里唯一被判错的一条就是它）。
    - 「EFFNet 是什么模型」—— 点出了模型名，但问题不是元数据查询。

    换句话说：**点名论文 ≠ 元数据任务**，只有"问这篇论文本身叫什么 / 发在哪"才是。
    另外 `paper_meta` 是按论文名查元数据的工具，没有具体对象时它只能猜最相似的一篇，
    与其让它猜，不如交给检索工具按正文回答。
"""
    text = question or ""
    return bool(_PAPER_AS_OBJECT_RE.search(text))


def has_two_sides(question: str) -> bool:
    """问句里是否出现"两侧对象"信号（用于对比工具的成立条件）。"""
    return bool(_TWO_SIDE_RE.search(question or ""))


def has_domain_terms(question: str) -> bool:
    """问题里是否出现语料覆盖的领域词（说明检索知识库有意义）。"""
    text = question or ""
    return any(term in text for term in _DOMAIN_TERMS)


def looks_like_definition(question: str) -> bool:
    """是否是"请求解释某个概念"的句式（什么是 X / 解释一下 X / X 是什么）。"""
    return bool(_DEFINITION_RE.search(question or ""))


def detect_multi_intent(question: str) -> bool:
    """判断问题是否包含多个诉求。"""
    return bool(_MULTI_INTENT_RE.search(question or ""))


def looks_like_arithmetic(question: str) -> Tuple[bool, str]:
    """判断是否是"可以直接算"的算式，返回 (是否, 归一后的表达式)。"""
    expression = normalize_expression(question)
    if not expression:
        return False, ""
    if not _HAS_OPERATOR_RE.search(expression):
        return False, expression
    if _PURE_MATH_RE.match(expression) and re.search(r"\d", expression):
        return True, expression
    return False, expression


@dataclass
class RoutingDecision:
    """一次路由决策的结果。"""

    tool: str = ""                 # 建议工具（空串 = 不需要工具，直接回答）
    question_type: str = "unknown"
    confidence: float = 0.0
    reason: str = ""
    candidates: List[str] = field(default_factory=list)
    shortcut: bool = False         # 是否允许跳过 LLM 推理直接执行
    matched: str = ""              # 命中的正则片段（便于调试与实验记录）
    expression: str = ""           # 算术问题归一后的表达式
    multi_intent: bool = False     # 一句话里是否含多个诉求（含则禁止短路）

    @property
    def needs_tool(self) -> bool:
        return bool(self.tool)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "tool": self.tool,
            "question_type": self.question_type,
            "confidence": round(self.confidence, 3),
            "reason": self.reason,
            "candidates": list(self.candidates),
            "shortcut": self.shortcut,
            "matched": self.matched,
            "expression": self.expression,
            "multi_intent": self.multi_intent,
        }


class ToolRouter:
    """基于规则的轻量路由器（零 Token 成本）。"""

    def __init__(
        self,
        registry: Optional[Any] = None,
        *,
        enable_shortcut: bool = True,
        shortcut_confidence: float = 0.8,
        default_tool: str = "kb_search",
        paper_terms: Optional[Tuple[str, ...]] = None,
    ) -> None:
        self.registry = registry
        self.enable_shortcut = enable_shortcut
        self.shortcut_confidence = float(shortcut_confidence)
        self.default_tool = default_tool
        #: 论文名片段（对象约束用）。默认惰性读取本地语料；显式传入便于测试与换语料。
        self.paper_terms = paper_terms if paper_terms is not None else corpus_paper_terms()

    # ------------------------------------------------------------------ #
    def with_registry(self, registry: Any) -> "ToolRouter":
        self.registry = registry
        return self

    def has_paper_object(self, question: str) -> bool:
        """对象约束：问句是否在问"某篇论文本身的首页标注信息"。

        成立：标题 / DOI / 期刊名 / 年份这类**首页标注字段**被当作提问对象。
        不成立：问作者、实验数值等正文事实（答案应由检索给出），
        也不成立：句子里出现"作者"（问的是正文事实）—— 见 BC-D01。
        """
        text = question or ""
        if "作者" in text:              # 问"作者是谁"属于正文事实，交给检索工具
            return False
        return bool(_PAPER_AS_OBJECT_RE.search(text))

    def available(self, name: str) -> bool:
        """工具存在且可用才允许路由过去（例如离线环境下 web_search 不可用）。"""
        if not name:
            return True
        if self.registry is None:
            return True
        tool = self.registry.get(name)
        if tool is None:
            return False
        return bool(tool.is_available())

    # ------------------------------------------------------------------ #
    def route(self, question: str) -> RoutingDecision:
        """对问题做路由判定。"""
        text = (question or "").strip()
        if not text:
            return RoutingDecision(reason="空问题", confidence=0.0)

        multi_intent = detect_multi_intent(text)
        best: Optional[RoutingDecision] = None
        guard_fallback: Optional[RoutingDecision] = None       # 对象约束未满足时的改判结果

        # 0) 纯算式优先：比关键词更可靠（"1+1等于多少" 两个规则都会命中）
        #    但"为什么…计算量…"这类**解释原因**的问题不是算式，跳过这一档。
        is_math, expression = looks_like_arithmetic(text)
        if is_math and _WHY_QUESTION_RE.search(text):
            is_math = False
        if is_math and self.available("calculator"):
            decision = RoutingDecision(
                tool="calculator",
                question_type="arithmetic",
                confidence=0.95,
                reason=f"问题归一后是纯算式「{expression}」，直接计算即可，无需检索与推理",
                candidates=["calculator"],
                shortcut=True,
                matched=expression,
                expression=expression,
                multi_intent=multi_intent,
            )
            decision.shortcut = self.shortcut_allowed(decision)
            return decision

        # 1) 规则表
        for kind, tool, pattern, confidence, shortcut in _COMPILED:
            match = pattern.search(text)
            if not match:
                continue
            if tool and not self.available(tool):
                continue
            # "为什么…计算量…"这类解释型问题：即使关键词命中"计算"，也不该交给计算器
            if kind == "arithmetic" and _WHY_QUESTION_RE.search(text):
                continue
            # 对象约束（BC-D01）：元信息/对比工具要求问句里真的有对应对象，
            # 否则按问法硬判会把"答案在正文里"的问题抢走（实测 Q008 因此判错）。
            if kind == "metadata" and not self.has_paper_object(text):
                # 记录"应改走检索"的意图，但继续扫描后续规则：
                # 若后面有更强的命中（如"总结一下"→summarizer）应优先采用。
                if guard_fallback is None and self.available("kb_search"):
                    guard_fallback = RoutingDecision(
                        tool="kb_search",
                        question_type="knowledge_base",
                        confidence=0.7,
                        reason="问的是元信息但**没有指明是哪篇论文**，交给检索工具按正文回答",
                        candidates=self._candidates("kb_search"),
                        matched=match.group(0)[:40],
                        multi_intent=multi_intent,
                    )
                continue
            if kind == "comparison" and not has_two_sides(text):
                continue
            decision = RoutingDecision(
                tool=tool,
                question_type=kind,
                confidence=confidence,
                reason=self._reason(kind, tool, match.group(0)),
                candidates=self._candidates(tool),
                shortcut=shortcut and bool(tool),
                matched=match.group(0)[:40],
                multi_intent=multi_intent,
            )
            if best is None or decision.confidence > best.confidence:
                best = decision
            if best.confidence >= 0.9:
                break

        if best is not None:
            best.shortcut = self.shortcut_allowed(best)
            return best

        if guard_fallback is not None:
            guard_fallback.shortcut = self.shortcut_allowed(guard_fallback)
            return guard_fallback

        # 2) 兜底：默认走知识库（但它只是提示，不短路）
        tool = self.default_tool if self.available(self.default_tool) else ""
        return RoutingDecision(
            tool=tool,
            question_type="unknown",
            confidence=0.4,
            reason="没有命中明确特征，默认优先检索本地知识库；若检索不到再考虑直接回答",
            candidates=self._candidates(tool),
            shortcut=False,
            multi_intent=multi_intent,
        )

    def shortcut_allowed(self, decision: RoutingDecision) -> bool:
        """是否允许"跳过 LLM 直接执行工具"。

        除置信度阈值外，还要求问题**只有一个诉求**：若一句话里问了多件事
        （"现在几点？顺便提取关键词"），短路只会办第一件，必须交回 ReAct 循环。
        """
        if not self.enable_shortcut or not decision.tool:
            return False
        if not decision.shortcut or decision.multi_intent:
            return False
        return decision.confidence >= self.shortcut_confidence and self.available(decision.tool)

    # ------------------------------------------------------------------ #
    def prompt_hint(self, decision: RoutingDecision) -> str:
        """把路由结果渲染成注入 Prompt 的提示行。

        经验（实测）：只写"建议优先使用某工具"时，7B 模型仍会在首轮自行改用
        元信息工具处理"某篇论文的作者与期刊"这类问题（Q008/Q014/Q016 三条都是如此，
        答案其实在正文题首块里）。因此这里给出**硬约束措辞**：首轮必须经由推荐工具，
        需要其它工具时放在后续轮次。
        """
        if decision.tool:
            return (
                f"问题类型判定：{decision.question_type}（置信度 {decision.confidence:.2f}）。\n"
                f"**本轮首轮必须调用工具 `{decision.tool}`**（路由结论，不要改用其它工具；"
                f"若确有需要，可在得到该工具结果后的下一轮再调用别的工具）。\n"
                f"理由：{decision.reason}"
            )
        return (
            f"问题类型判定：{decision.question_type}（置信度 {decision.confidence:.2f}）。"
            "该问题**不需要任何工具**，请直接用 final_answer 作答。"
        )

    # ------------------------------------------------------------------ #
    @staticmethod
    def _reason(kind: str, tool: str, matched: str) -> str:
        labels = {
            "time": "时间类问题，实时信息不在知识库里",
            "arithmetic": "算术问题应精确计算，检索或心算都不可靠",
            "metadata": "论文元信息类问题，适合用元信息工具直接抽取",
            "comparison": "对比类问题，需要两篇论文的并列证据",
            "keywords": "关键词抽取请求，离线算法即可完成",
            "summarizing": "归纳/摘要类问题，适合结构化摘要工具",
            "web": "需要知识库之外的最新信息",
            "knowledge_base": "论文内容类问题，应先检索本地知识库",
            "domain_definition": "领域概念类问题，本地教材/论文里通常有明确定义，应先检索再回答",
            "smalltalk": "寒暄类问题，无需工具",
            "general": "通用概念问题，可由模型直接回答",
        }
        base = labels.get(kind, "按问题特征路由")
        return f"{base}（命中「{matched}」）"

    def _candidates(self, tool: str) -> List[str]:
        if not tool or self.registry is None:
            return [tool] if tool else []
        return [name for name in self.registry.names() if name == tool]

    def describe_rules(self) -> List[Dict[str, Any]]:
        """导出规则表（供文档与实验记录使用）。"""
        return [
            {
                "question_type": kind,
                "tool": tool or "(直接回答)",
                "pattern": pattern.pattern,
                "confidence": confidence,
                "shortcut": shortcut,
            }
            for kind, tool, pattern, confidence, shortcut in _COMPILED
        ]
