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
    ("纯向量检索：Hit@5 = 72.5%", 0),
    ("混合检索（向量 + BM25 + RRF）：Hit@5 = 85.0%", 0),
    ("混合 + Rerank：Hit@5 = 92.5%", 0),
    ("命中率不再饱和，验证「混合检索 + Rerank」的收益", 1),
])

# ---- 第 9 页 Bad Case ----
add_slide("完成 Bad Case 四类分析", [
    ("检索失败 3 条：规模不足 / 哈希反超 / 无关文档误召回", 0),
    ("生成错误 2 条：漏答关键信息 / 裁判偏宽松", 0),
    ("引用错误 2 条：无关文档进引用 / 页码不符", 0),
    ("Agent 决策错误 2 条：路由漏答 / 参数校验拦截", 1),
])

# ---- 第 10 页 测试验证 ----
add_slide("测试与验证", [
    ("新增 21 项单元测试（可观测层 + 轨迹树渲染）", 0),
    ("完整测试套件 334 项通过 / 10 跳过（无回归）", 0),
    ("前端 AppTest smoke 验证通过", 1),
])

# ---- 第 11 页 总结展望 ----
add_slide("总结与展望", [
    ("已完成：前端三栏 + 可观测层 + 55 问答对 + 评测报告", 0),
    ("待完成：语义模型环境复测、Agent 指标、人工评分", 0),
    ("下一步：用户手册截图、Docker 部署验证", 0),
])

out = OUT_DIR / "演示PPT.pptx"
prs.save(out)
print("已生成：", out.resolve())
