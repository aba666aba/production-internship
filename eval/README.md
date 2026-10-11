# 模块五 · 评测与交付

本目录是课程方案"模块五：系统评测与交付"的成果部分：**评测集、评测结果与 Bad Case 分析**。

| 子目录 | 内容 |
| --- | --- |
| `dataset/` | 评测集：`qa_pairs.jsonl`（58 条问答对，含人工复核的 `gold_ids` 金标准块）、`papers.md`（15 篇语料清单） |
| `results/` | 评测结果：三档检索对比、Embedding 选型、Agent 指标、并发与并行收益、答案质量（LLM 裁判 + 人工评分表）、生成参数对比、MMR 增删对照、4 张报告图表 |
| `bad_cases/` | Bad Case 分析报告（四类归因 + 改进方案） |

结论汇总见《系统评测报告》。

## 结果文件对照

| 结果文件 | 对应实验 | 报告章节 |
| --- | --- | --- |
| `results/retrieval_comparison.json` / `.md` | 检索三档 + 分块策略对比 | 3.0 检索质量、3.1 分块策略 |
| `results/embedding_comparison.json` / `.md` | 四后端 Embedding 选型 | 3.2 Embedding 选型 |
| `results/agent_evaluation.json` / `.md` | Agent 工具选择与推理轮次 | 4 Agent 决策层 |
| `results/concurrency_evaluation.json` / `.md` | 会话隔离 + 并行加速比 | 5 端到端性能 |
| `results/answer_quality_judge_7b.json` | 真实模型答案质量（LLM 裁判，58 条） | 6.1 答案质量 |
| `results/answer_quality_{t01,t07,p05}.json`、`param_*.json` | 生成参数对比（4 组） | 6.3 生成参数影响 |
| `results/manual_scoring_*.csv`、`人工评分清单.md` | 人工评分原始表（58 条 × 三维） | 6.4 人工评分 |
| `results/mmr_comparison.json` | MMR 多样性重排增删对照 | 6.5 优化尝试 |
| `results/gold_review.jsonl` / `.md` | 金标准块人工复核过程 | 3.0 金标准可信度 |
| `results/gpu_verification.json` | GPU 后端验证 | 环境与性能 |
| `results/chart_*.png` | 报告插图（4 张） | 报告正文引用 |
| `bad_cases/分析报告.md` | Bad Case 四类归因 | 7 Bad Case 分析 |

## 评测口径

- **金标准**：58 条问答对的 `gold_ids` 由人工逐条复核（每题的候选块含随机对照，
  用于识别"标星块是否真的相关"），平均 3.53 块/题。
- **精确索引**：评测全程使用 `IndexFlatIP` 精确检索而非近似索引，避免近似误差污染结论；
  各档共用同一 Embedding 实例，避免重复加载带来的抖动。
- **答案质量双轨**：LLM 裁判（同模型打分，用于横向比较不同配置）与人工评分
  （58 条 × 正确性 / 完整性 / 引用准确性）分开呈现，两者结论不一致处在报告中如实标注。
- **降级如实标注**：无语义模型 / 无重排模型 / 无本地大模型时自动降级，
  降级状态与对应指标在报告中显式标注，不冒充真实能力。
