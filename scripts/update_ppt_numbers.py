# -*- coding: utf-8 -*-
"""把演示 PPT 里过期的数字更新为当前实测值（只改文本，不动版式）。

背景：PPT 是早期按"55 问答对 / 16 篇教材 / 414 项测试 / 工具准确率 76.36%"那批数据做的，
本轮语料换版（15 篇论文）、评测集扩到 58 条、测试增至 429 项、路由修复后准确率 100%，
因此必须同步，否则 PPT 与评测报告互相矛盾。

用法：python scripts/update_ppt_numbers.py [--write]
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

from pptx import Presentation

PKG = Path(__file__).resolve().parent.parent
PPTX = PKG / "演示PPT.pptx"

#: 替换规则：(正则, 替换文本, 说明)；按顺序应用，先长后短避免误伤
RULES: list[tuple[str, str, str]] = [
    (r"55\s*条真实问答对", "58 条真实问答对", "评测集条数"),
    (r"16\s*篇真实教材\s*/\s*课件\s*/\s*论文", "15 篇 CNKI 期刊论文", "语料来源"),
    (r"约\s*60\s*万字符、1946\s*个文本块", "382,858 字符、895 个文本块", "语料规模"),
    (r"事实\s*15\s*/\s*对比\s*13\s*/\s*归纳\s*13\s*/\s*推理\s*14",
     "事实 26 / 对比 12 / 归纳 12 / 推理 8", "四类问题分布"),
    (r"另保留\s*4\s*篇无关文档[^\n]*", "语料指纹见 data/raw/MANIFEST.md，可校验同一性",
     "无关文档说明（当前语料已换版）"),
    (r"Hit@5\s*85%\s*→\s*90%\s*→\s*95%", "Hit@5 84.5% → 93.1% → 98.3%", "检索三档"),
    (r"Hit@5\s*72\.5%\s*→\s*82\.5%\s*→\s*92\.5%", "MRR 0.590 → 0.737 → 0.892", "哈希基线"),
    (r"工具选择准确率\s*76\.36%（42/55）", "工具选择准确率 100%（路由 34/34，修复后）", "工具准确率"),
    (r"平均推理轮次\s*2\.00\s*轮", "平均推理轮次 3.16 轮", "推理轮次"),
    (r"按类型：推理\s*100%\s*/\s*事实\s*80%\s*/\s*归纳\s*92\.3%\s*/\s*对比\s*30\.8%",
     "按类型：事实 26/26、推理 8/8 全部命中", "分类准确率"),
    (r"13\s*条错判全是[^\n]*", "原 2 条错判（Q008 元信息抢走检索、解释型问题判成算式）已通过对象约束修复",
     "错判说明"),
    (r"其中\s*9\s*条被\s*comparison\s*规则误伤", "修复后路由准确率 34/34", "错判说明2"),
    (r"614\s*项通过\s*/\s*0\s*失败\s*/\s*0\s*跳过", "429 项通过 / 0 失败 / 0 跳过", "测试数"),
    (r"414\s*项通过\s*/\s*0\s*失败\s*/\s*0\s*跳过", "429 项通过 / 0 失败 / 0 跳过", "测试数"),
    (r"完整测试套件\s*41\d\s*项通过", "完整测试套件 429 项通过", "测试数"),
    (r"待完成（必须人工）：人工评分三列、55\s*条\s*gold_ids\s*复核",
     "已完成（人工）：人工评分三列（58 条）、gold_ids 复核（58 条，平均 3.53 块/题）", "待完成项"),
    (r"已完成：前端三栏 \+ 可观测层 \+ 55\s*问答对 \+ Agent\s*指标 \+ 4\s*张评测图表",
     "已完成：前端三栏 + 可观测层 + 58 问答对 + Agent 指标 + 4 张评测图表 + 7B 全量实验", "已完成项"),
    (r"下一步改进：路由增加「提问对象」约束[^\n]*",
     "下一步改进：检索侧加 MMR 多样性重排、摘要级索引；生成侧支持 Top-k 参数对比", "下一步"),
]


def replace_in_paragraph(paragraph, pattern: str, replacement: str) -> int:
    """在段落内做替换；跨 run 的文本先合并到首 run（保留首个 run 的格式）。"""
    text = "".join(run.text for run in paragraph.runs)
    if not re.search(pattern, text):
        return 0
    new_text = re.sub(pattern, replacement, text)
    paragraph.runs[0].text = new_text
    for run in paragraph.runs[1:]:
        run.text = ""
    return 1


def main() -> int:
    parser = argparse.ArgumentParser(description="更新 PPT 里的过期数字")
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()

    prs = Presentation(str(PPTX))
    total = 0
    for slide_index, slide in enumerate(prs.slides, start=1):
        for shape in slide.shapes:
            if not shape.has_text_frame:
                continue
            for paragraph in shape.text_frame.paragraphs:
                for pattern, replacement, label in RULES:
                    if replace_in_paragraph(paragraph, pattern, replacement):
                        print(f"  第 {slide_index} 页 · {label}")
                        total += 1
                        break
    print(f"\n共修改 {total} 处")

    if not args.write:
        print("（预览模式，加 --write 保存）")
        return 0

    backup = PPTX.with_name(PPTX.stem + "_备份.pptx")
    if not backup.exists():
        backup.write_bytes(PPTX.read_bytes())
        print(f"已备份：{backup.name}")
    prs.save(str(PPTX))
    print(f"已保存：{PPTX.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
