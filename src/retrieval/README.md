# 模块一 · 混合检索与重排序

负责人：**李俊贤**（后端工程师 / `Backend`） ｜ 对应方案 5.1.3 – 5.1.4 ｜ 状态：**✅ 已实现**

## 文件划分

| 文件 | 说明 |
| --- | --- |
| `embeddings.py` | Embedding 适配层：sentence-transformers / Ollama / OpenAI 兼容 / 离线哈希，四种后端按环境自动降级 |
| `vector_store.py` | 向量库三后端同接口：FAISS（默认，`IndexIDMap2(IndexFlatIP)`）/ numpy / Chroma |
| `indexer.py` | 索引器：加载 → 分块 → 向量化 → 入库，支持增量更新与持久化 |
| `bm25.py` | **手写 BM25（Okapi）**，含倒排表加速与增量 DF 累加 |
| `rrf.py` | **手写 RRF 倒数排名融合**，另附加权分数融合作为对照基线 |
| `reranker.py` | 重排序：交叉编码器 / 启发式 `LexicalReranker` / 关闭三态 |
| `hybrid.py` | 混合检索管道，内置三档预设 |
| `metrics.py` | Hit@k / MRR / Recall@k / Precision@k / NDCG@k（无 sklearn 依赖） |

## 检索链路

```text
query
  ├─ 向量检索 ─┐
  │            ├─ RRF 融合 ─→ Top-20 候选 ─→ Reranker 精排 ─→ Top-5
  └─ BM25 检索 ┘
```

## 三档预设（`PRESETS`）

| 预设名 | 配置 | 用途 |
| --- | --- | --- |
| `vector_only` | `use_bm25=False, use_reranker=False` | ① 对照基线 |
| `hybrid` | `use_bm25=True, use_reranker=False` | ② 验证 BM25 的增量价值 |
| `hybrid_rerank` | 全部开启 | ③ 生产配置 |

```python
from src.retrieval import build_index, build_retriever

indexer, stats = build_index(["data/raw"], embedder_prefer="hash", chunk_size=512)
retriever = build_retriever(preset="hybrid_rerank", store_directory="data/vectorstore")
retriever.load("data/vectorstore")
result = retriever.retrieve("这篇论文用了什么数据集？")
```

## 实现要点

- **RRF 而非加权求和**：向量相似度（0~1）与 BM25 分数（0~∞）量纲不同，加权求和必须先归一化并引入一组超参；RRF 只用排名，从根上回避该问题。融合结果中保留各路贡献（`rrf_vector` / `rrf_bm25`），便于 Bad Case 归因。
- **增量更新**：`Indexer` 先比对文档正文指纹短路未变化的文档，再按 `chunk_id`（内容稳定哈希）去重；BM25 的 DF 统计按新增文档累加，结果与全量重建完全一致（已有测试保证）。
- **FAISS 用精确索引**：`IndexFlatIP` 而非 IVF 近似，避免近似误差污染评测结论。
- **模型缺失时的降级如实标注**：无 sentence-transformers 时 `HashEmbedder` 的 `is_semantic=False`，只做词形匹配，绝不冒充语义检索结果。

## 验证

```bash
python -m pytest tests/unit/test_retrieval.py     # BM25 / RRF / 向量库
python -m eval.scripts.eval_retrieval             # 三档对比实验
python scripts/verify_backend.py                  # 端到端链路
```
