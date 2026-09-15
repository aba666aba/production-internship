# 测试

> 负责人：**李俊贤 + 王子璇 + 刘丁夺**（联合测试）｜ 当前 **124 项通过，7 项跳过**（约 7 秒）

## 现状：实际存在的测试文件

| 文件 | 覆盖内容 | 负责 |
| --- | --- | --- |
| `unit/test_retrieval.py` | 手写 BM25（增量一致性、中文分词、IDF）、RRF 融合（量纲无关性、贡献记录）、向量库 | 李俊贤 |
| `unit/test_ingestion.py` | 文本工具、三种分块策略、指标计算（Hit@k/MRR/Recall/NDCG） | 李俊贤 |
| `unit/test_generation.py` | 引用解析与校验、语义缓存、Prompt 拼接、LLM 客户端、降级链路 | 李俊贤 |
| `unit/test_gpu_backends.py` | 设备探测、模型可用性判定、**"不静默下载"契约**、transformers 后端 | 李俊贤 |
| `e2e/test_pipeline.py` | 完整 RAG 链路与边缘场景 | 李俊贤 |

## ⚠️ 待补充的测试（对应各自模块）

| 建议文件 | 覆盖内容 | 负责 |
| --- | --- | --- |
| `unit/test_react_loop.py` | ReAct 循环：正常终止、达最大迭代、工具报错恢复、死循环检测 | 王子璇 |
| `unit/test_memory.py` | 会话隔离、窗口截断、摘要压缩触发 | 王子璇 |
| `unit/test_tools.py` | 7 个工具的输入输出契约与错误处理 | 王子璇 |
| `unit/test_observability.py` | 轨迹记录完整性、指标聚合正确性 | 刘丁夺 |
| `e2e/test_agent_flow.py` | Agent 端到端：提问 → 路由 → 多工具 → 综合回答 | 王子璇 + 刘丁夺 |
| `e2e/test_concurrency.py` | 多用户并发（方案 5.4.4 要求） | 刘丁夺 |

## 边缘场景清单（方案 5.4.4 要求）

完整主流程：

```text
上传论文 → 构建索引 → 发起对话 → Agent 决策 → 返回答案
```

| 场景 | 状态 |
| --- | --- |
| 空知识库提问 | ✅ 已覆盖 |
| 检索相关性低（二级降级） | ✅ 已覆盖 |
| 模型服务不可用（三级降级） | ✅ 已覆盖 |
| 备用客户端自动接管 | ✅ 已覆盖 |
| 空问题 / 超长问题 | ✅ 已覆盖 |
| 超长对话（多轮请求） | ⚠️ 部分覆盖（未验证摘要压缩） |
| 超大文档上传 | ❌ 待补 |
| 工具调用超时 | ❌ 待补（依赖 Agent 层） |
| Agent 死循环被强制终止 | ❌ 待补（依赖 Agent 层） |
| 多用户并发 | ❌ 待补 |

## 运行

```bash
python -m pytest tests/                  # 全部（约 7 秒）
python -m pytest tests/ -v               # 详细输出
python -m pytest tests/unit              # 仅单元测试
python -m pytest tests/e2e               # 仅端到端
python -m pytest tests/ --durations=8    # 查看最慢的用例
```

## 两个必须知道的测试约定

1. **测试默认不加载真实模型**。`tests/conftest.py` 有 session 级 fixture 把重排器
   默认换成启发式实现，否则每次构造都加载 1.1GB 权重（6 秒 → 50 秒）。
   需要真实验证时用 `python scripts/verify_backend_gpu.py`。

2. **测试不依赖机器的真实缓存状态**。`empty_hf_cache` fixture 把 HF 缓存指向空目录，
   `no_backends` fixture 进一步隔离 Ollama —— 否则"缺模型应降级"的用例会因
   开发机上恰好装了模型而失败。

3. **临时目录指向工作区**：`pytest.ini` 里设了 `--basetemp=.pytest_tmp`，
   因为本机 `%TEMP%\pytest-of-<user>` 权限异常无法写入。
