# 评测结果

> 本目录存放评测脚本输出的原始数据与图表（`*.json` / `*.csv` / `*.png` 已在 `.gitignore` 中忽略）。

## 已入库的文件（队友 clone 后即可直接查看）

| 文件 | 内容 |
| --- | --- |
| `retrieval_comparison.md` | 检索三档对比的 Markdown 报告（真实语料 17 篇 / 1944 块 / 55 问答对）—— `docs/系统评测报告.md` 第 3.0 节数字的**直接来源** |
| `agent_evaluation.json` / `.md` | Agent 决策层指标（5.5.2）：工具选择准确率、推理轮次、延迟与 Token —— 报告第 4 节来源 |
| `concurrency_evaluation.json` / `.md` | 多用户并发与并行工具调用收益 —— 报告第 5.1 / 5.2 节来源 |
| `chart_*.png` | 报告引用的 4 张图表（检索三档、分块策略、Agent 准确率/轮次、Agent 延迟/Token） |
| `llm_path_comparison.json` | 模型加载路径对比的原始数据（体积小，与性能结论直接相关） |

> 生成顺序：`eval_retrieval` → `eval_agent` → `eval_concurrency` → `make_charts`
> （完整命令见 [`docs/交付物与提交清单.md`](../../docs/交付物与提交清单.md) 第二节"提交前必跑"）。

> ⚠️ `retrieval_comparison.md` 是唯一放行的 `*_comparison.md`：其余 `*.json` / `*.csv` /
> `*_evaluation.md` 仍被忽略（体积大、每跑一次都变）。复现请按
> [`docs/系统评测报告.md`](../../docs/系统评测报告.md) 第 3.0 节的命令，
> **必须带 `--qa eval/dataset/qa_pairs.jsonl --rebuild`**，否则会退回 12 条内置评测集或得到空结果。

## 建议命名

| 文件 | 内容 |
| --- | --- |
| `retrieval_comparison.csv` | 三档检索配置对比（纯向量 / 混合 / 混合+Rerank）的 Hit@5、MRR、Recall |
| `chunk_strategy.csv` | 分块策略对比（不同 `chunk_size` 与切分方式） |
| `embedding_comparison.csv` | Embedding 模型对比（质量、速度、显存） |
| `agent_routing.csv` | Agent 路由决策准确率与 Token 节省 |
| `e2e_latency.csv` | 端到端延迟与 Token 消耗 |
| `*.png` | 性能对比图表（供 `docs/系统评测报告.md` 引用） |

最终结论汇总到 [`docs/系统评测报告.md`](../../docs/系统评测报告.md)。
