# 单元测试

各模块的单元测试（Backend / Agent Dev / Frontend 各自维护对应部分）。

| 待测对象 | 测试文件建议 | 关键用例 |
| --- | --- | --- |
| 文档加载器 | `test_loaders.py` | 三种 PDF 解析方案结果一致性、损坏文件容错 |
| 分块策略 | `test_splitters.py` | 各策略块数、重叠正确性、双栏/公式边界 |
| 索引器 | `test_indexer.py` | 增量更新不破坏既有索引 |
| RRF 融合 | `test_rrf.py` | 排序融合结果符合预期、分数量纲无关性 |
| Reranker | `test_reranker.py` | 精排后 Top-N 顺序变化正确 |
| 引用溯源 | `test_citation.py` | 引用能正确映射回文档与页码 |
| 语义缓存 | `test_cache.py` | 相似问题命中、阈值边界 |
| ReAct 循环 | `test_react_loop.py` | 正常终止、达到最大迭代次数、工具报错恢复 |
| 记忆管理 | `test_memory.py` | 会话隔离、窗口截断、摘要压缩触发 |
| 指标统计 | `test_metrics.py` | Token 计数与耗时聚合正确 |

```bash
pytest tests/unit -v
```
