# 评测结果

> 本目录存放评测脚本输出的原始数据与图表（`*.json` / `*.csv` / `*.png` 已在 `.gitignore` 中忽略）。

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
