# 测试

> 负责人：**李俊贤 + 王子璇 + 刘丁夺**（联合测试）｜ 当前 **321 项通过，10 项跳过**（约 31 秒）

## 现状：实际存在的测试文件

| 文件 | 覆盖内容 | 负责 |
| --- | --- | --- |
| `unit/test_retrieval.py` | 手写 BM25（增量一致性、中文分词、IDF）、RRF 融合（量纲无关性、贡献记录）、向量库 | 李俊贤 |
| `unit/test_ingestion.py` | 文本工具、三种分块策略、指标计算（Hit@k/MRR/Recall/NDCG） | 李俊贤 |
| `unit/test_generation.py` | 引用解析与校验、语义缓存、Prompt 拼接、LLM 客户端、降级链路 | 李俊贤 |
| `unit/test_gpu_backends.py` | 设备探测、模型可用性判定、**"不静默下载"契约**、transformers 后端 | 李俊贤 |
| `unit/test_ocr.py` | OCR 文本规范化与引擎惰性加载 | 李俊贤 |
| `unit/test_tools.py` | **8 个工具**的输入输出契约、参数校验与容错、结果结构（71 项） | 王子璇 |
| `unit/test_agent.py` | **ReAct 循环**（输出解析/终止条件/收尾提醒/短路）、路由、执行器（并行/超时/重试/替代工具/死循环）、记忆（隔离/窗口/摘要）（86 项） | 王子璇 |
| `e2e/test_pipeline.py` | 完整 RAG 链路与边缘场景 | 李俊贤 |

> 模块三的测试全部用"脚本化 LLM"（按预设输出 ReAct JSON），
> **不需要任何真实模型、网络或索引**，因此在任何机器上都能复现；
> 接真实模型的验证走 `python scripts/verify_agent.py --llm ollama|local`。

## ⚠️ 待补充的测试（对应各自模块）

| 建议文件 | 覆盖内容 | 负责 | 状态 |
| --- | --- | --- | --- |
| `unit/test_react_loop.py` / `unit/test_memory.py` / `unit/test_tools.py` | ReAct 循环、记忆、工具契约 | 王子璇 | ✅ 已合并为 `unit/test_agent.py` + `unit/test_tools.py` |
| `unit/test_observability.py` | 轨迹记录完整性、指标聚合正确性 | 刘丁夺 | 🚧 待补 |
| `e2e/test_agent_flow.py` | Agent 端到端：提问 → 路由 → 多工具 → 综合回答 | 王子璇 + 刘丁夺 | 🟡 Agent 侧已由 `scripts/verify_agent.py`（47 项检查）覆盖；前端接入后补 e2e |
| `e2e/test_concurrency.py` | 多用户并发（方案 5.4.4 要求） | 刘丁夺 | 🚧 待补 |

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
| 超长对话（多轮请求） | ✅ 已覆盖（`test_agent.py` 验证摘要压缩与窗口截断；模块二侧仍为部分覆盖） |
| 超大文档上传 | ❌ 待补 |
| 工具调用超时 | ✅ 已覆盖（`test_agent.py::TestExecutor::test_timeout_is_reported_not_raised`） |
| Agent 死循环被强制终止 | ✅ 已覆盖（`test_agent.py` 死循环用例 + `verify_agent.py` 端到端） |
| 多用户并发 | ❌ 待补 |

## 运行

```bash
python -m pytest tests/                  # 全部（约 31 秒）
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
