"""模块三（Agent 决策层）端到端离线验证脚本。

在没有 Ollama、没有网络的环境下，用自包含示例语料跑通模块三的全部能力：

    工具注册与参数校验 → 8 个工具 → 工具路由 → 执行器（并行/超时/重试/替代工具）
    → 记忆（会话隔离/滑动窗口/摘要压缩）→ 手写 ReAct 循环（Thought→Action→Observation）
    → 四种终止条件 → 可选：接真实模型再跑一次

与 ``scripts/verify_backend.py`` 一样，本脚本**不依赖 data/ 下的真实语料与向量库**，
所有内容现场生成到临时目录，因此任何机器上都能复现。

用法::

    python scripts/verify_agent.py                 # 纯离线（脚本化 LLM）
    python scripts/verify_agent.py --llm ollama    # 额外接真实模型跑一轮
    python scripts/verify_agent.py --verbose       # 打印轨迹细节
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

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

# Windows 控制台默认是 GBK，打印 ✓/⚠ 之类的符号会抛 UnicodeEncodeError。
# 这里显式把 stdout 切到 UTF-8（无法编码的字符降级为替代符），
# 保证脚本在任何终端下都能跑完，而不是中途崩在 print 上。
for stream in (sys.stdout, sys.stderr):
    try:
        stream.reconfigure(encoding="utf-8", errors="replace")     # type: ignore[union-attr]
    except (AttributeError, ValueError):                            # pragma: no cover
        pass

# 两篇示例"论文"：中英混排 + 规范首页（标题/作者/年份/DOI/摘要/关键词）
SAMPLE_A = """基于注意力机制的图像分类方法研究
张三、李四、王五
南京农业大学学报 2023 年第 4 期
摘要：针对图像分类中小目标识别困难的问题，本文提出一种基于注意力机制的分类框架，
在 ImageNet 数据集上取得 85.2% 的 Top-1 准确率。
关键词：注意力机制；图像分类；深度学习
DOI: 10.1234/jnau.2023.0412

1 引言
卷积神经网络通过局部感受野降低参数量，但在细粒度分类上仍有局限。
本文的动机是让小目标也能获得足够的注意力权重。

2 方法
本文提出一种多尺度注意力模块，将其嵌入 ResNet-50 主干网络，采用 Adam 优化器训练，
并在每个残差块后引入 BatchNormalization 以加速收敛。

3 实验
实验使用 ImageNet 数据集，训练集 120 万张图像，测试集 5 万张图像。
实验结果表明，所提方法的 Top-1 准确率达到 85.2%，相比基线模型提升 2.3 个百分点。

4 结论
消融实验验证了注意力模块的有效性，未来工作将扩展到目标检测任务。
"""

SAMPLE_B = """扩散模型在图像生成中的研究综述
赵六、钱七
计算机学报 2022 年第 9 期
摘要：扩散模型通过逐步去噪的方式生成图像，在图像生成任务上取得突破，
但其采样速度较慢，限制了实际部署。
关键词：扩散模型；图像生成；采样加速
DOI: 10.5678/jsc.2022.0088

1 引言
生成模型长期由 GAN 主导，扩散模型以更稳定的训练过程受到关注。

2 方法
本文系统梳理 DDPM 与 DDIM 两种扩散模型框架，比较各自的采样策略与去噪网络结构，
并采用 U-Net 作为低分辨率层的去噪网络。

3 实验
综述涉及的实验主要使用 CIFAR-10 与 LSUN 数据集。
对比结果显示，DDIM 在保持生成质量的同时把采样步数从 1000 步降到 50 步。

4 结论
扩散模型的主要局限是采样成本，未来工作聚焦蒸馏与一致性模型。
"""


# --------------------------------------------------------------------------- #
# 检查器
# --------------------------------------------------------------------------- #
class Checker:
    """收集检查结果，最后统一汇总（脚本化验证的核心工具）。"""

    def __init__(self, verbose: bool = False) -> None:
        self.verbose = verbose
        self.passed = 0
        self.failed: List[str] = []

    def section(self, title: str) -> None:
        print(f"\n{'=' * 72}\n{title}\n{'=' * 72}")

    def check(self, name: str, condition: Any, detail: str = "") -> bool:
        ok = bool(condition)
        mark = "✓" if ok else "✗"
        line = f"  [{mark}] {name}"
        if detail:
            line += f" —— {detail}"
        print(line)
        if ok:
            self.passed += 1
        else:
            self.failed.append(name)
        return ok

    def note(self, text: str) -> None:
        print(f"      {text}")

    def summary(self) -> int:
        print(f"\n{'=' * 72}")
        total = self.passed + len(self.failed)
        if self.failed:
            print(f"结果：{self.passed}/{total} 项通过，失败 {len(self.failed)} 项：")
            for name in self.failed:
                print(f"  - {name}")
            return 1
        print(f"结果：全部 {total} 项通过 ✓")
        return 0


class ScriptedLLM:
    """按脚本返回预设输出，模拟一个"守规矩的模型"（离线验证用）。"""

    name = "scripted-llm"

    def __init__(self, outputs: List[str]) -> None:
        self.outputs = list(outputs)

    def is_available(self) -> bool:
        return True

    def generate(self, messages, *, temperature: float = 0.1, max_tokens: int = 2048, **kwargs: Any):
        from src.generation.llm_client import GenerationOutput

        text = self.outputs.pop(0) if self.outputs else '{"thought": "结束", "final_answer": "（脚本已用尽）"}'
        return GenerationOutput(text=text, model=self.name, prompt_tokens=120,
                                completion_tokens=25, latency_ms=1.0, finish_reason="stop")


class SlowTool:
    """占位：见 _slow_tool()（需要继承 BaseTool，故在函数内定义）。"""


def _slow_tool_class():
    from src.tools.base import BaseTool, ToolResult

    class SlowTool(BaseTool):                     # type: ignore[no-redef]
        name = "slow_tool"
        description = "睡眠指定秒数（验证并行与超时用）"
        parameters = {"type": "object", "properties": {"seconds": {"type": "number"}}, "required": []}

        def run(self, seconds: float = 0.3, **kwargs: Any) -> ToolResult:
            time.sleep(float(seconds))
            return ToolResult(ok=True, content=f"slept {seconds}s")

    return SlowTool


def _flaky_tool_class():
    from src.tools.base import BaseTool, ToolResult

    class FlakyTool(BaseTool):                    # type: ignore[no-redef]
        name = "flaky_tool"
        description = "前两次失败、之后成功（验证重试）"
        parameters = {"type": "object", "properties": {}, "required": []}

        def __init__(self) -> None:
            self.calls = 0

        def run(self, **kwargs: Any) -> ToolResult:
            self.calls += 1
            if self.calls <= 2:
                return ToolResult.failure(self.name, "连接超时（可重试）", retryable=True)
            return ToolResult(ok=True, content=f"第 {self.calls} 次成功")

    return FlakyTool


def main() -> int:
    parser = argparse.ArgumentParser(description="模块三 Agent 决策层离线验证")
    parser.add_argument("--llm", default="", help="额外验证的真实模型后端：auto/ollama/local/extractive")
    parser.add_argument("--verbose", action="store_true", help="打印轨迹与工具输出细节")
    args = parser.parse_args()

    from src.agent import (
        ConversationMemory,
        ReActAgent,
        RepeatedCallGuard,
        ToolCall,
        ToolExecutor,
        ToolRouter,
        build_system_prompt,
        parse_model_output,
    )
    from src.config import AgentConfig, MemoryConfig
    from src.generation import ExtractiveGenerator, RagPipeline
    from src.ingestion import load_batch, split_documents
    from src.retrieval import build_index, build_retriever, get_embedder
    from src.tools import ToolRegistry, build_default_registry

    checker = Checker(args.verbose)
    workdir = Path(tempfile.mkdtemp(prefix="agent_verify_"))

    try:
        # ---------------------------------------------------------------- #
        checker.section("1. 工具注册表与参数校验（模块三 5.3.2）")
        raw = workdir / "raw"
        raw.mkdir(parents=True)
        (raw / "attention_paper.md").write_text(SAMPLE_A, encoding="utf-8")
        (raw / "diffusion_paper.md").write_text(SAMPLE_B, encoding="utf-8")

        report = load_batch([raw])
        chunks, _ = split_documents(report.documents, strategy="recursive", chunk_size=256)
        # 刻意钉死"离线哈希 Embedding"：本脚本验证的是模块三的控制流，
        # 不该随机器上 Ollama / 语义模型的有无而变（否则同一脚本在不同机器上结论不同）。
        # 注：Ollama 服务在跑但缺少对应 embedding 模型时，get_embedder() 会选中 Ollama 后端
        # 并在 encode 时 404（已加 /api/tags 校验与修复指引，回归测试见
        # tests/unit/test_index_embedder_consistency.py）。
        embedder = get_embedder(prefer="hash")
        indexer, _ = build_index(
            [raw], embedder=embedder, strategy="recursive", chunk_size=256,
            store_directory=workdir / "vectorstore",
        )
        checker.check("自包含语料加载与索引", len(chunks) > 0 and indexer.store.size > 0,
                      f"{len(report.documents)} 篇 / {indexer.store.size} 块（Embedding={embedder.name}）")

        retriever = build_retriever(embedder=embedder, store_backend="numpy")
        retriever.index(indexer.store.all_chunks())
        pipeline = RagPipeline(retriever=retriever, llm=ExtractiveGenerator(),
                               config=None, cache_path=workdir / "cache.json")
        registry = build_default_registry(pipeline=pipeline, retriever=retriever)

        checker.check("默认注册表包含 8 个工具", len(registry) == 8, "、".join(registry.names()))
        checker.check("工具 schema 可渲染进 Prompt", "kb_search(" in registry.prompt_block())
        bad = registry.run("calculator", {"expression": "1+1", "unknown_arg": 1})
        checker.check("严格校验拒绝多余参数", bad.ok is False, bad.error[:60])
        alias = registry.run("calculator", {"input": "(1+2)*3"})
        checker.check("参数别名自动映射（input→expression）", alias.ok and "9" in alias.content,
                      alias.content)
        missing = registry.run("kb_search", {})
        checker.check("缺必填参数时返回用法提示", missing.ok is False and "参数用法" in missing.content)
        unknown = registry.run("no_such_tool", {})
        checker.check("未知工具不抛异常", unknown.ok is False and "可用工具" in unknown.error)

        # ---------------------------------------------------------------- #
        checker.section("2. 计算器 / 时间 / 关键词（离线工具）")
        calc = registry.run("calculator", {"expression": "3.14 乘以 2.56 等于多少"})
        checker.check("中文算式归一后计算正确",
                      calc.ok and abs(calc.metadata["value"] - 8.0384) < 1e-9, calc.content)
        injected = registry.run("calculator", {"expression": "__import__('os').system('dir')"})
        checker.check("拒绝代码注入（AST 白名单）", injected.ok is False, injected.error[:50])
        div_zero = registry.run("calculator", {"expression": "1/0"})
        checker.check("除零被捕获为失败结果", div_zero.ok is False and "0" in div_zero.error)

        now = registry.run("current_time", {})
        checker.check("当前时间工具", now.ok and now.metadata.get("date"), now.content)

        keywords = registry.run("keyword_extract", {"question": "注意力机制如何提升小目标分类准确率"})
        checker.check("关键词提取（离线 tf×长度×位置）",
                      keywords.ok and keywords.metadata["keywords"][0]["keyword"].startswith("注意力"),
                      "、".join(keywords.metadata["keyword_texts"][:4]))

        # ---------------------------------------------------------------- #
        checker.section("3. 论文类工具（元信息 / 对比 / 结构化摘要）")
        meta = registry.run("paper_meta", {"paper": "attention_paper"})
        fields = meta.metadata.get("fields", {})
        checker.check("元信息：标题", fields.get("title") == "基于注意力机制的图像分类方法研究",
                      str(fields.get("title")))
        checker.check("元信息：作者（首页被合并成一行仍能切出）",
                      fields.get("authors") == "张三、李四、王五", str(fields.get("authors")))
        checker.check("元信息：年份 / DOI",
                      fields.get("year") == "2023" and str(fields.get("doi", "")).startswith("10.1234"),
                      f"{fields.get('year')} / {fields.get('doi')}")
        checker.check("元信息：摘要与关键词",
                      "ImageNet" in str(fields.get("abstract")) and "注意力机制" in str(fields.get("keywords")))

        compare = registry.run("paper_compare", {
            "paper_a": "attention_paper", "paper_b": "diffusion_paper",
        })
        checker.check("论文对比：生成对照表", compare.ok and "| 维度 |" in compare.content)
        evidence = [item for row in compare.metadata["rows"] for item in (row["a"] + row["b"])]
        checker.check("论文对比：每条证据都带出处（文档名，PDF 语料还会带页码）",
                      bool(evidence) and all(item.get("name") for item in evidence),
                      "示例：" + (f"{evidence[0]['name']} 第 {evidence[0]['page']} 页" if evidence else "无"))

        summary = registry.run("summarizer", {"paper": "diffusion_paper"})
        sections = [name for name in ("背景", "方法", "结果", "结论") if f"## {name}" in summary.content]
        checker.check("结构化摘要：四个小节齐备", len(sections) == 4, "、".join(sections))

        # ---------------------------------------------------------------- #
        checker.section("4. 联网搜索工具的离线行为")
        web = registry.get("web_search")
        if web is not None:
            checker.check("离线时联网工具标记为不可用", web.is_available() is False,
                          web.unavailable_reason())
            checker.check("不可用工具不出现在 Prompt 工具清单",
                          "web_search" not in registry.prompt_block())
            offline_call = registry.run("web_search", {"query": "扩散模型最新进展"})
            checker.check("直接调用不可用工具返回失败结果", offline_call.ok is False,
                          offline_call.error[:60])

        # ---------------------------------------------------------------- #
        checker.section("5. 工具选择路由（5.3.3，省 Token 的关键）")
        router = ToolRouter(registry)
        cases = [
            ("3.14 乘以 2.56 等于多少？", "calculator"),
            ("现在几点了？", "current_time"),
            # 元信息工具只接"问论文本身"的首页标注信息（标题/DOI/期刊名）
            ("这篇论文的 DOI 是多少", "paper_meta"),
            ("对比这两篇论文的方法", "paper_compare"),
            ("帮我提取关键词", "keyword_extract"),
            ("总结一下这篇论文", "summarizer"),
            ("ViT 用了多大的 patch？", "kb_search"),
        ]
        routed = []
        for question, expected in cases:
            decision = router.route(question)
            routed.append(decision.tool == expected)
            if args.verbose:
                checker.note(f"{question} → {decision.tool}（{decision.confidence:.2f}）")
        checker.check("七类问题的路由判定", all(routed), f"{sum(routed)}/{len(cases)} 命中")

        # BC-D01 回归：问某篇论文的作者是谁时，答案在正文里，必须走检索而非元信息工具
        author_decision = router.route("小麦三种叶部病害检测这篇论文的作者是谁，发表在什么期刊？")
        checker.check("元信息工具的对象约束（问作者时改走检索）",
                      author_decision.tool == "kb_search" and author_decision.question_type != "metadata",
                      f"实际路由 = {author_decision.tool}")
        # 解释型问题（含"计算量"字样）不能被判成算式
        why_decision = router.route("为什么坚果计数模型要优先追求参数量与计算量的下降？")
        checker.check("解释型问题不交给计算器", why_decision.tool != "calculator",
                      f"实际路由 = {why_decision.tool}")

        math_decision = router.route("(0.852+0.831)/2 等于多少")
        checker.check("算术题允许短路（跳过 LLM 推理）", math_decision.shortcut is True)
        multi = router.route("现在几点？顺便提取关键词")
        checker.check("多意图问题禁止短路", multi.multi_intent is True and multi.shortcut is False)

        # ---------------------------------------------------------------- #
        checker.section("6. 执行器：并行 / 超时 / 重试 / 替代工具（5.3.3）")
        slow_cls, flaky_cls = _slow_tool_class(), _flaky_tool_class()
        exec_registry = ToolRegistry([slow_cls(), flaky_cls()])
        exec_registry.register_many(registry.tools())

        parallel_config = AgentConfig(tool_timeout=10, max_retries=0, parallel_tools=True, max_parallel=3)
        executor = ToolExecutor(exec_registry, config=parallel_config)
        calls = [ToolCall(action="slow_tool", action_input={"seconds": 0.3}, index=i) for i in range(3)]
        started = time.perf_counter()
        executions = executor.execute(calls)
        parallel_elapsed = time.perf_counter() - started
        checker.check("三个 0.3s 工具并行执行", all(item.ok for item in executions) and parallel_elapsed < 0.75,
                      f"耗时 {parallel_elapsed:.2f}s（串行需 ~0.9s）")

        timeout_config = AgentConfig(tool_timeout=1, max_retries=0)
        timeout_exec = ToolExecutor(exec_registry, config=timeout_config)
        timed = timeout_exec.execute([ToolCall(action="slow_tool", action_input={"seconds": 3}, index=0)])[0]
        checker.check("工具超时被如实报告", timed.timed_out and timed.ok is False, timed.result.error)

        retry_config = AgentConfig(tool_timeout=5, max_retries=2)
        retry_exec = ToolExecutor(exec_registry, config=retry_config)
        retried = retry_exec.execute([ToolCall(action="flaky_tool", action_input={}, index=0)])[0]
        checker.check("可重试失败自动重试至成功", retried.ok and retried.attempts == 3,
                      f"尝试 {retried.attempts} 次")

        fallback_config = AgentConfig(
            tool_timeout=5, max_retries=0, fallback_tools={"kb_search": "keyword_extract"})
        fallback_exec = ToolExecutor(exec_registry, config=fallback_config)
        fallback_registry = ToolRegistry([build_default_registry(
            pipeline=None, retriever=None, include_web_search=False).get("keyword_extract")])

        class BrokenKb:
            """故意失败的 kb_search，验证替代工具切换。"""

            name = "kb_search"
            description = "总是失败"
            parameters = {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}
            primary_parameter = "query"
            context_parameters = ()

            def safe_run(self, arguments: Any = None) -> Any:
                from src.tools.base import ToolResult

                return ToolResult.failure(self.name, "索引不可用", retryable=False)

        fallback_registry.register(BrokenKb(), replace=True)
        fallback_exec = ToolExecutor(fallback_registry, config=fallback_config)
        switched = fallback_exec.execute(
            [ToolCall(action="kb_search", action_input={"query": "注意力机制"}, index=0)])[0]
        checker.check("失败后切换到替代工具", switched.ok and switched.fallback_from == "kb_search",
                      f"替代工具={switched.result.tool}")

        guard = RepeatedCallGuard(max_repeats=2)
        repeat_call = ToolCall(action="kb_search", action_input={"query": "same"})
        guard.observe(repeat_call)
        guard.observe(repeat_call)
        checker.check("死循环检测（同一工具+参数重复）", guard.is_repeating(repeat_call), guard.describe())

        # ---------------------------------------------------------------- #
        checker.section("7. 记忆管理：会话隔离 / 滑动窗口 / 摘要压缩（5.3.4）")
        memory = ConversationMemory(config=MemoryConfig(window_tokens=60, summarize_threshold=2,
                                                        keep_recent_turns=1, summary_max_chars=200))
        memory.add_exchange("user-a", "第一篇论文用了什么数据集？", "使用 ImageNet 数据集。")
        memory.add_exchange("user-b", "扩散模型的缺点是什么？", "采样速度慢。")
        contexts_a = json.dumps(memory.get_context("user-a"), ensure_ascii=False)
        checker.check("会话隔离（A 看不到 B 的历史）",
                      "ImageNet" in contexts_a and "采样速度慢" not in contexts_a)
        checker.check("会话数量与统计", memory.stats()["sessions"] == 2)

        for index in range(3):
            memory.add_turn("user-a", "user", f"第 {index} 个补充问题：" + "细节" * 30)
        window_context = memory.get_context("user-a")
        token_budget = sum(len(item["content"]) for item in window_context)
        checker.check("滑动窗口按 Token 预算裁剪", len(window_context) < 8,
                      f"上下文 {len(window_context)} 条 / {token_budget} 字符")
        summary_text = memory.summarize("user-a")
        checker.check("无模型时摘要走离线抽取式路径",
                      bool(summary_text) and memory.session("user-a").summary_source == "extractive",
                      summary_text[:60])
        checker.check("摘要被注入后续上下文",
                      "此前对话摘要" in json.dumps(memory.get_context("user-a"), ensure_ascii=False))

        # ---------------------------------------------------------------- #
        checker.section("8. 手写 ReAct 循环（5.3.1）")
        checker.check("System Prompt 含角色/工具/格式/规则",
                      all(key in build_system_prompt(registry.prompt_block())
                          for key in ("角色", "可用工具", "输出格式", "行为规则", "final_answer")))

        parsed = parse_model_output(
            '```json\n{"thought": "先检索", "action": "kb_search", "action_input": {"query": "数据集"}}\n```')
        checker.check("解析 JSON 代码块中的动作",
                      parsed.kind == "action" and parsed.calls[0].action == "kb_search")
        text_parsed = parse_model_output("Thought: 需要查\nAction: kb_search\nAction Input: 数据集")
        checker.check("兼容经典文本 ReAct 格式",
                      text_parsed.kind == "action" and text_parsed.calls[0].arguments()["query"] == "数据集")
        invalid = parse_model_output("Action: （还没想好）")
        checker.check("非法输出被判为 invalid 并给出修正提示",
                      invalid.kind == "invalid" and "action_input" in invalid.error)

        react_config = AgentConfig(max_iterations=4, tool_timeout=10, max_retries=0,
                                   enable_routing=False)
        agent = ReActAgent(
            ScriptedLLM([
                '{"thought": "问题涉及数据集，先检索知识库", "action": "kb_search", '
                '"action_input": {"query": "这篇论文用了什么数据集"}}',
                '{"thought": "资料已足够", "final_answer": "该论文使用 ImageNet 数据集，'
                'Top-1 准确率 85.2%[1]。"}',
            ]),
            registry, react_config, memory=None, router=None,
        )
        result = agent.run("这篇论文用了什么数据集？", session_id="verify")
        checker.check("多步 ReAct 循环走到最终答案",
                      result.stopped_reason == "done" and "ImageNet" in result.answer,
                      f"迭代 {result.iterations} 轮 / 工具 {result.used_tools}")
        kb_step = next((step for step in result.steps if step.action == "kb_search"), None)
        checker.check("核心工具 kb_search 直接成功（未被替代工具兜底）",
                      kb_step is not None and kb_step.ok and not kb_step.fallback_from,
                      f"fallback_from={kb_step.fallback_from!r}" if kb_step else "未调用 kb_search")
        checker.check("轨迹包含 Thought→Action→Observation",
                      result.steps[0].thought and result.steps[0].action and result.steps[0].observation)
        checker.check("Token 消耗被累计", result.total_tokens > 0, f"{result.total_tokens} tokens")
        checker.check("答案引用可溯源", bool(result.citations),
                      result.citations[0].label() if result.citations else "（无引用）")
        if args.verbose:
            print()
            print(result.trace_text())

        loop_agent = ReActAgent(
            ScriptedLLM(['{"thought": "再查一次", "action": "kb_search", "action_input": {"query": "x"}}'] * 5),
            registry, AgentConfig(max_iterations=4, tool_timeout=10, max_retries=0, enable_routing=False),
        )
        loop_result = loop_agent.run("随便问问")
        checker.check("死循环被强制终止", loop_result.stopped_reason == "loop_detected",
                      f"停止原因={loop_result.stopped_reason}")

        max_agent = ReActAgent(
            ScriptedLLM([
                '{"thought": "查一", "action": "kb_search", "action_input": {"query": "数据集"}}',
                '{"thought": "查二", "action": "kb_search", "action_input": {"query": "准确率"}}',
                "根据已有资料，答案是 ImageNet 与 85.2%。",
            ]),
            registry, AgentConfig(max_iterations=2, tool_timeout=10, max_retries=0, enable_routing=False),
        )
        max_result = max_agent.run("数据集与准确率是多少？")
        checker.check("达到最大轮次后强制收尾作答",
                      max_result.stopped_reason == "max_iterations" and "ImageNet" in max_result.answer)

        shortcut_agent = ReActAgent(
            ScriptedLLM([]), registry,
            AgentConfig(max_iterations=3, enable_routing=True, routing_shortcut_confidence=0.8),
        )
        shortcut_result = shortcut_agent.run("3.14 乘以 2.56 等于多少？")
        checker.check("路由短路：零推理 Token 完成计算",
                      shortcut_result.stopped_reason == "routed" and shortcut_result.total_tokens == 0,
                      shortcut_result.answer.strip())

        # ---------------------------------------------------------------- #
        checker.section("9. 结论与能力边界（如实说明）")
        checker.note(f"Embedding 后端：{embedder.name}（语义模型={embedder.is_semantic}）")
        if not embedder.is_semantic:
            checker.note("当前为离线哈希 Embedding，只做词形匹配；本脚本的检索结论不代表语义检索效果。")
        checker.note("本脚本用脚本化 LLM 验证协议与控制流；真实模型的推理质量见第 10 节。")

        # ---------------------------------------------------------------- #
        if args.llm:
            checker.section(f"10. 真实模型验证（--llm {args.llm}）")
            from src.config import settings
            from src.generation import build_llm_client

            client = build_llm_client(
                args.llm, model=settings.model.llm_model,
                base_url=settings.model.ollama_base_url,
                local_model=settings.model.local_model,
            )
            checker.check("模型后端可用", client.is_available(),
                          f"{getattr(client, 'name', '?')} / {client.describe()}")
            # 无 GPU / 小模型时把单轮生成长度压下来：ReAct 一步只需一个 JSON，
            # 1024 token 的默认上限在 CPU 上会白等好几分钟
            real_agent = ReActAgent(client, registry, AgentConfig(
                max_iterations=3, tool_timeout=120, max_tokens=256, temperature=0.1,
            ))
            question = "这篇论文用了什么数据集？准确率是多少？"
            print(f"\n  问题：{question}")
            started = time.perf_counter()
            real = real_agent.run(question, session_id="verify-real")
            print(f"  耗时：{time.perf_counter() - started:.1f}s ｜ 停止原因：{real.stopped_reason} "
                  f"｜ 迭代：{real.iterations} ｜ Token：{real.total_tokens}")
            print(f"  答案：{real.answer[:200]}")
            checker.check("真实模型完成一次 ReAct 问答", bool(real.answer.strip()),
                          f"stopped_reason={real.stopped_reason}")
            checker.check("真实模型调用了工具", real.tool_calls >= 1, f"工具调用 {real.tool_calls} 次")
            if args.verbose:
                print()
                print(real.trace_text())

        return checker.summary()

    finally:
        import shutil

        shutil.rmtree(workdir, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
