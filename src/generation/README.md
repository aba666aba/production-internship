# 模块二 · RAG 生成层

负责人：**李俊贤**（后端工程师 / `Backend`） ｜ 对应方案 5.2.1 – 5.2.4 ｜ 状态：**✅ 已实现**

## 文件划分

| 文件 / 目录 | 对应任务 | 说明 |
| --- | --- | --- |
| `prompts/templates.py` | 5.2.1 | 四段式 Prompt 模板（系统角色 + 检索上下文 + 用户问题 + 输出格式）；上下文按相关性/来源拼接、按 Token 预算动态截断、Markdown 噪声剔除 |
| `citation.py` | 5.2.1 | `[n]` 引用解析（支持 `[1,2]`、`[1-3]`）、非法编号剔除、可疑引用自动筛查 |
| `llm_client.py` | 5.2.2 | 四种客户端：Ollama / OpenAI 兼容 / 离线抽取式 / 始终失败；统一"流式 + 状态收集"接口 |
| `cache.py` | 5.2.3 | 语义缓存：Embedding 相似度匹配、LRU、TTL、按索引指纹失效、阈值按 Embedding 类型自适应 |
| `logging_utils.py` | 5.2.4 | JSONL 请求日志 + Top-1 分数分布等质量自评报告 |
| `rag_chain.py` | 5.2.1–5.2.4 | 主链路与三级降级；支持流式事件（`retrieval` → `chunk` → `notice` → `done`） |

## 三级降级策略（5.2.3）

| 级别 | 触发条件 | 行为 |
| --- | --- | --- |
| 一级 | 检索结果为空 | 改用降级 Prompt，明确告知"未找到相关文档"，要求模型标注回答未经验证 |
| 二级 | Top-1 分数低于阈值 | 正常生成，附加提示并把检索到的内容展示给用户确认 |
| 三级 | 模型调用失败 | 不抛异常，返回友好说明与重试建议；配置了备用客户端时自动切换重试 |

> "低相关"阈值按检索档位自动推断：重排分约 0~1，而 RRF 融合分上限仅约 0.033，用同一阈值会把混合检索误判为"全部低相关"。

## 用法

```python
from src.generation import build_pipeline

pipeline = build_pipeline(store_directory="data/vectorstore")

answer = pipeline.ask("这篇论文用了什么数据集？")
print(answer.answer)
for c in answer.citations:
    print(f"  [{c.index}] {c.label()}")

# 流式（打字机效果）
for event in pipeline.stream("论文A和论文B的方法有什么区别？"):
    if event.kind == "chunk":
        print(event.text, end="", flush=True)
    elif event.kind == "done":
        print("\n\n引用：", [c.label() for c in event.answer.citations])
```

## 实现要点

- **引用必须从答案反向解析**：编号由程序在拼接上下文时生成，模型只在答案里标注；解析时剔除模型编造的编号并提示（这类"引用错误"正是评测要统计的 Bad Case 之一）。
- **离线抽取式生成器不是"假答案"**：它严格只用给定资料、如实标注引用编号，可作为对照基线；其能力边界（只能摘录，不能归纳与推理）在代码与报告中均明确标注。
- **缓存随知识库失效**：缓存条目记录索引指纹，知识库变化后旧答案自动失效，避免"新文档已入库但缓存仍在答旧内容"。
- **流式与引用分离**：先流式输出正文，引用列表在生成结束后统一返回（引用必须等答案完整才知道被引用了哪几条，无法提前给出）。

## 验证

```bash
python -m pytest tests/unit/test_generation.py     # 引用 / 缓存 / Prompt / 客户端
python -m pytest tests/e2e/                        # 完整链路与边缘场景
python -m eval.scripts.eval_rag --llm extractive   # 端到端评测
```
