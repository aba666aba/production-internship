# 模块五 · 评测与交付

本目录是课程方案"模块五：系统评测与交付"的完整内容：**评测集、评测脚本、评测结果与
Bad Case 分析**。结论汇总见《系统评测报告》，本文件只说明"什么在哪、怎么复现"。

## 目录结构

```text
eval/
├── README.md             # 本文件
├── dataset/              # 评测数据集
│   ├── qa_pairs.jsonl    #   58 条问答对（含 gold_ids 金标准块，已逐条人工复核）
│   └── papers.md         #   15 篇 CNKI 语料清单（标题 / 作者 / 年份 / 主题）
├── scripts/              # 评测脚本（均为可独立运行的 CLI）
│   ├── make_corpus.py         # 生成合成语料（离线自测用，不依赖真实 PDF）
│   ├── eval_retrieval.py      # 检索三档对比 + 分块策略对比（Hit@k / MRR / Recall / NDCG）
│   ├── eval_embedding.py      # 四种 Embedding 后端同语料对比
│   ├── eval_rag.py            # RAG 生成链路离线基线
│   ├── eval_agent.py          # Agent 决策层指标（工具选择准确率 / 轮次 / 延迟 / Token）
│   ├── eval_answer_quality.py # 答案质量（LLM 裁判 + 人工评分表导出）
│   ├── eval_concurrency.py    # 多用户会话隔离 + 并行调用延迟收益
│   └── make_charts.py         # 由结果 JSON 生成报告用图表
├── results/              # 评测结果（JSON / Markdown / CSV / 图表 PNG）
└── bad_cases/            # Bad Case 分析报告
```

## 怎么复现

```bash
# 在仓库根（code/）执行；脚本会自动定位 src/，无需手工设置 PYTHONPATH

# 1. 检索层：三档对比 + 分块策略（--data 指向真实语料目录；不加则用内置示例语料）
python -m eval.scripts.eval_retrieval --data data/raw --qa eval/dataset/qa_pairs.jsonl --rebuild

# 2. Embedding 选型对比（同语料四后端）
python -m eval.scripts.eval_embedding --real

# 3. Agent 决策层（--llm scripted 离线可跑；真实模型用 --llm ollama）
python -m eval.scripts.eval_agent --llm scripted
python -m eval.scripts.eval_agent --routing-only

# 4. 答案质量：LLM 裁判 + 导出人工评分表
python -m eval.scripts.eval_answer_quality --llm ollama --model qwen2.5:7b

# 5. 并发与并行收益
python -m eval.scripts.eval_concurrency

# 6. 由结果生成报告图表
python -m eval.scripts.make_charts
```

> `eval/_work/` 是脚本的临时工作目录（中途产物），运行后自动重建，不入库。

## 结果文件对照

| 结果文件 | 对应实验 | 用在报告的哪一节 |
| --- | --- | --- |
| `results/retrieval_comparison.json` / `.md` | 检索三档 + 分块策略对比 | 3.0 检索质量、3.1 分块策略 |
| `results/embedding_comparison.json` / `.md` | 四后端 Embedding 选型 | 3.2 Embedding 选型 |
| `results/agent_evaluation.json` / `.md` | Agent 工具选择与轮次 | 5.5 Agent 决策层指标 |
| `results/agent_routing.json` / `.md` | 路由-only（无检索）准确率 | 5.5 路由规则效果 |
| `results/concurrency_evaluation.json` / `.md` | 会话隔离 + 并行加速比 | 5.1 / 5.2 |
| `results/answer_quality_judge_7b.json` | 真实模型答案质量（LLM 裁判） | 6.1 答案质量 |
| `results/answer_quality_{t01,t07,p05}.json`、`param_*.json` | 生成参数对比（4 组） | 6.3 生成参数影响 |
| `results/mmr_comparison.json` | MMR 多样性重排增删对照 | 6.5 优化尝试（结论：默认关闭） |
| `results/manual_scoring_answer_quality.csv` | 人工评分原始表（58 条 × 3 维） | 6.4 人工评分 |
| `results/gold_review.jsonl` / `.md` | 金标准块人工复核过程 | 3.0 金标准可信度 |
| `results/chart_*.png` | 报告插图（4 张） | 报告正文引用 |
| `bad_cases/分析报告.md` | Bad Case 四类归因 | 7 Bad Case 分析 |

## 评测口径说明

- **金标准**：58 条问答对的 `gold_ids` 由人工逐条复核（每题的候选块含 2 个随机对照，
  用于识别"标星块是否真的相关"），平均 3.53 块/题。
- **Embedding 与检索**：评测全程使用精确索引（`IndexFlatIP`）而非近似索引，
  避免近似误差污染结论；各档共用同一 Embedding 实例，避免重复加载带来的抖动。
- **答案质量双轨**：LLM 裁判（同模型打分，用于横向比较不同配置）与人工评分
  （58 条 × 正确性/完整性/引用准确性三维）分开呈现，二者结论不一致处在报告中如实标注。
- **降级必须标注**：无语义模型 / 无重排模型 / 无本地大模型时自动降级，降级状态与
  对应指标在报告中显式标注，不冒充真实能力。
