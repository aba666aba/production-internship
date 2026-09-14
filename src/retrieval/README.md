# 模块一 · 混合检索与重排序

负责人：**Backend** ｜ 对应方案 5.1.3 – 5.1.4

## 文件划分

| 文件 | 说明 |
| --- | --- |
| `vector_store.py` | 向量数据库封装（Chroma 轻量级 / FAISS 高性能），提供 Top-K 向量相似度检索 |
| `bm25.py` | BM25 关键词检索（`rank_bm25`），保障精确术语匹配（如 `BatchNormalization`） |
| `rrf.py` | **RRF 倒数排名融合算法（手写实现）**，融合向量与 BM25 两路结果，无需调权重 |
| `reranker.py` | 接入 `bge-reranker-base/v2`，对 Top-20 候选精排至 Top-5 |

## 检索链路

```text
query
  ├─ 向量检索 ─┐
  │            ├─ RRF 融合 ─→ Top-20 候选 ─→ Reranker 精排 ─→ Top-5
  └─ BM25 检索 ┘
```

## 评测要求

对比三档配置并记录 **Hit@5、MRR、Recall**：

1. 纯向量检索
2. 混合检索（向量 + BM25 + RRF）
3. 混合检索 + Rerank

> 参考基线：朴素 RAG Top-5 命中率约 65%，目标提升至 85%+。数据填入 `docs/系统评测报告.md`。
