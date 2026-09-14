# 评测脚本

对应方案 5.5.2：计算并记录系统级性能指标。

## 指标对照

| 维度 | 指标 | 建议脚本 |
| --- | --- | --- |
| RAG 检索 | Hit@5、MRR、Recall | `eval_retrieval.py` |
| 分块策略 | 不同 `chunk_size` / 切分方式的召回率 | `eval_chunking.py` |
| Embedding | 检索质量、向量化速度 | `eval_embedding.py` |
| Agent 决策 | 工具调用准确率、平均推理轮次 | `eval_agent.py` |
| 端到端 | 平均延迟、P95 延迟、Token 消耗 | `eval_e2e.py` |
| 答案质量 | 人工评分（正确性、完整性、引用准确性） | 表格人工填写 |

## 运行约定

```bash
# 统一从项目根目录运行
python eval/scripts/eval_retrieval.py
```

脚本输出写入 [`../results/`](../results/)，图表用于 [`docs/系统评测报告.md`](../../docs/系统评测报告.md)。
