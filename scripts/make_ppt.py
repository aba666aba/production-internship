"""生成演示 PPT（模块四前端 + 模块五评测 工作汇报）。

用法::

    python scripts/make_ppt.py

输出：``docs/演示PPT/演示PPT.pptx``（全中文，突出「我做了什么」的具体工作）。

负责人：刘丁夺（前端开发工程师）。
"""

from pathlib import Path

from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "docs" / "演示PPT"
OUT_DIR.mkdir(parents=True, exist_ok=True)

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)

TITLE_COLOR = RGBColor(0x1F, 0x3B, 0x73)
ACCENT = RGBColor(0x2E, 0x74, 0xB5)


def add_title_slide(title: str, subtitle: str, name: str) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])  # blank
    box = slide.shapes.add_textbox(Inches(0.8), Inches(2.2), Inches(11.7), Inches(1.6))
    tf = box.text_frame
    tf.text = title
    tf.paragraphs[0].font.size = Pt(44)
    tf.paragraphs[0].font.bold = True
    tf.paragraphs[0].font.color.rgb = TITLE_COLOR
    sub = slide.shapes.add_textbox(Inches(0.8), Inches(3.9), Inches(11.7), Inches(1.0))
    stf = sub.text_frame
    stf.text = subtitle
    stf.paragraphs[0].font.size = Pt(24)
    stf.paragraphs[0].font.color.rgb = ACCENT
    nm = slide.shapes.add_textbox(Inches(0.8), Inches(5.4), Inches(11.7), Inches(0.7))
    ntf = nm.text_frame
    ntf.text = name
    ntf.paragraphs[0].font.size = Pt(18)


def add_slide(title: str, bullets: list[tuple[str, int]]) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])  # blank
    tbox = slide.shapes.add_textbox(Inches(0.7), Inches(0.4), Inches(12.0), Inches(1.0))
    tf = tbox.text_frame
    tf.text = title
    tf.paragraphs[0].font.size = Pt(32)
    tf.paragraphs[0].font.bold = True
    tf.paragraphs[0].font.color.rgb = TITLE_COLOR

    body = slide.shapes.add_textbox(Inches(0.9), Inches(1.5), Inches(11.5), Inches(5.6))
    btf = body.text_frame
    btf.word_wrap = True
    for i, (text, level) in enumerate(bullets):
        p = btf.paragraphs[0] if i == 0 else btf.add_paragraph()
        p.text = text
        p.level = level
        p.font.size = Pt(22) if level == 0 else Pt(18)
        p.font.color.rgb = RGBColor(0x22, 0x22, 0x22) if level == 0 else RGBColor(0x44, 0x44, 0x44)
        p.space_after = Pt(12)


# ---- 第 1 页 封面 ----
add_title_slide(
    "智能科研助理",
    "基于 RAG + Agent 的论文知识库问答系统\n模块四（前端）与模块五（评测）工作汇报",
    "汇报人：刘丁夺 ｜ 前端开发工程师",
)

# ---- 第 2 页 项目概述 ----
add_slide("项目概述", [
    ("面向科研文献场景的私有知识库问答系统", 0),
    ("以 Agent 为大脑中枢、RAG 为核心知识工具", 0),
    ("全链路本地化部署（Ollama + Qwen2.5），数据不出本地", 0),
    ("3 人小组分工：后端（李俊贤）· Agent（王子璇）· 前端（我）", 0),
])

# ---- 第 3 页 技术架构（交付物 4 要求"含技术架构"）----
add_slide("技术架构：五层贯通", [
    ("前端层  Streamlit 三栏：文档管理 ｜ 流式对话 ｜ 推理轨迹树", 0),
    ("可观测层  轨迹记录 · 指标聚合 · 健康检查（不依赖 Streamlit，脚本可复用）", 0),
    ("Agent 决策层  手写 ReAct 循环 · 工具路由 · 并行调用 · 记忆管理", 0),
    ("工具层  8 个工具，其中 kb_search 封装 RAG 链路（answer / context 双模式）", 1),
    ("检索层  混合检索（向量 + BM25，RRF 融合）+ 交叉编码器重排", 0),
    ("生成层  四段式 Prompt · [n] 引用溯源 · 流式输出 · 语义缓存 · 三级降级", 0),
    ("数据流：提问 → 路由判定 → ReAct 循环 → 工具检索 → 生成带引用答案 → 轨迹回传前端", 1),
])

# ---- 第 3 页 我的工作总览 ----
add_slide("我的工作总览", [
    ("模块四：实现 Streamlit 三栏前端（文档管理 / 对话 / 轨迹树）", 0),
    ("模块四：实现可观测层（轨迹记录 / 指标统计 / 健康检查）", 0),
    ("模块五：构建 55 条真实问答对与 16 篇真实语料", 0),
    ("模块五：跑出检索评测数据并完成 Bad Case 四类分析", 0),
])

# ---- 第 4 页 前端三栏 ----
add_slide("实现 Streamlit 三栏前端", [
    ("左栏：文档上传 / 删除 / 建索引 + 系统健康状态", 0),
    ("中栏：流式对话（打字机效果 + 引用溯源）", 0),
    ("右栏：Agent 推理轨迹树（Thought → Action → Observation）", 0),
    ("直接消费 Agent 流式事件，实时渲染决策过程", 1),
])

# ---- 第 5 页 可观测层 ----
add_slide("实现可观测层三个模块", [
    ("tracer.py：记录 Agent 完整推理轨迹（内存 + JSONL 持久化）", 0),
    ("metrics.py：聚合 Token / 延迟 / 工具成功率 / 停止原因", 0),
    ("health.py：设备 / Ollama / Embedding / 向量库 / Agent 五类检查", 0),
    ("不依赖 Streamlit，可被评测脚本复用", 1),
])

# ---- 第 6 页 端到端打通 ----
add_slide("完成前端与 Agent 端到端打通", [
    ("流式消费 ReActAgent.stream() 事件流", 0),
    ("实时刷新右侧轨迹树 + 打字机渲染答案与引用", 0),
    ("无模型 / 无向量库环境也能完整降级运行", 0),
    ("AppTest 无头 smoke 验证通过（三栏正常渲染、无异常）", 1),
])

# ---- 第 7 页 评测集 ----
add_slide("构建 55 条真实问答对", [
    ("16 篇真实教材 / 课件 / 论文（约 60 万字符、1946 个文本块）", 0),
    ("覆盖四类问题：事实 15 / 对比 13 / 归纳 13 / 推理 14", 0),
    ("每条溯源到具体文档，答案可核查", 1),
    ("另保留 4 篇无关文档，检验对无关文档的鲁棒性", 1),
])

# ---- 第 8 页 检索评测 ----
add_slide("跑出检索三档对比数据", [
    ("语义 Embedding（bge-large-zh-v1.5，1024 维）：Hit@5 85% → 90% → 95%", 0),
    ("对照：离线哈希 Embedding（仅词形匹配）Hit@5 72.5% → 82.5% → 92.5%", 1),
    ("换语义模型让第①档提升 12.5 个百分点 —— 差距来自「同义不同词」的查询", 1),
    ("MRR 0.6258 → 0.7154 → 0.8083，三档递进清晰", 0),
    ("已超过方案目标「Top-5 命中率 65% → 85%+」", 1),
])

# ---- 第 9 页 Agent 决策层评测 ----
add_slide("补齐 Agent 决策层指标（5.5.2）", [
    ("工具选择准确率 76.36%（42/55）｜ 平均推理轮次 2.00 轮", 0),
    ("按类型：推理 100% ／ 事实 80% ／ 归纳 92.3% ／ 对比 30.8%", 1),
    ("13 条错判全是「本该检索却路由到专用工具」，其中 9 条被 comparison 规则误伤", 0),
    ("根因：路由只看问法、不看提问对象（「两个概念的区别」被当成「两篇论文的对比」）", 1),
    ("代价可量化：错判 → 参数校验拦截 → fallback 重试 3 次 → 单条 21.4 秒", 1),
])

# ---- 第 10 页 踩坑记录（交付物 4 要求"含踩坑记录"）----
add_slide("踩坑记录：18 条真实故障与修法（择要）", [
    ("Ollama 服务在跑 ≠ 模型已 pull：/api/embed 返回 404，把整条 RAG 链路拖崩 → 加模型存在性校验 + 降级", 0),
    ("索引维度不一致：换 Embedding 后端后 FAISS 只抛裸 AssertionError，numpy 后端静默算错 → 加维度护栏", 0),
    ("引用编号指向页首标题块：「神经网络」这种 4 字空块拿到 0.9996 相似度 → 薄片段剔除 + 编号校正", 0),
    ("语义缓存固化旧编号：缓存命中绕过了校正逻辑，看起来「改了对不上」 → 校正下沉到两条路径共用", 0),
    ("streamlit run 不注入 CWD：从别的目录启动报 No module named 'src' → 入口注入仓库根", 0),
    ("检索不对口时小模型硬编答案：命中校报模板却答成「论文的局限性在于题名要准确」 → 坦白 + 引导", 0),
    ("完整记录见 docs/开发交接指南.md 第 7 节（每条含现象 / 根因 / 修法 / 回归测试）", 1),
])

# ---- 第 11 页 Bad Case + 优化对比 ----
add_slide("Bad Case 四类分析与一轮迭代优化", [
    ("检索失败 3 条：规模不足 / 哈希反超 / 无关文档误召回", 0),
    ("生成错误 2 条：漏答关键信息 / 裁判偏宽松", 0),
    ("引用错误 2 条：无关文档进引用 / 页码不符", 0),
    ("Agent 决策错误 2 条：路由漏答（已修：多意图禁止短路）/ 参数校验拦截（已修：放行上下文参数）", 0),
    ("优化前后对比：语料 12 篇合成 → 16 篇真实；评测集 17 条 → 55 条", 1),
    ("引用质量：新增「噪声过滤 + 编号校正」两级流水线，可疑引用结构化暴露", 1),
])

# ---- 第 12 页 测试验证 ----
add_slide("测试与验证", [
    ("完整测试套件 414 项通过 / 0 失败 / 0 跳过（约 20 秒，无需模型与网络）", 0),
    ("后端离线链路 10 环节通过 ｜ Agent 端到端 47 项通过 ｜ 引用质量 20 项通过", 0),
    ("前端 AppTest 无头集成测试：三栏渲染 + 一轮问答的轨迹/答案/引用落盘", 1),
    ("文档完整性校验通过（链接 / 占位符 / 关键数字一致性）", 0),
])

# ---- 第 13 页 总结展望 ----
add_slide("总结与展望", [
    ("已完成：前端三栏 + 可观测层 + 55 问答对 + Agent 指标 + 4 张评测图表", 0),
    ("待完成（必须人工）：人工评分三列、55 条 gold_ids 复核", 0),
    ("待完成（可选）：Docker 构建验证、多用户并发测试、并行调用延迟收益", 0),
    ("下一步改进：路由增加「提问对象」约束，把工具选择准确率从 76% 提到 90%+", 1),
])

out = OUT_DIR / "演示PPT.pptx"
prs.save(out)
print("已生成：", out.resolve())
