# 测试

> 负责人：**李俊贤 + 王子璇 + 刘丁夺**（联合测试）｜ 当前 **417 项通过，0 失败**（约 32 秒）

## 现状：实际存在的测试文件

| 文件 | 覆盖内容 | 负责 |
| --- | --- | --- |
| `unit/test_retrieval.py` | 手写 BM25（增量一致性、中文分词、IDF）、RRF 融合（量纲无关性、贡献记录）、向量库 | 李俊贤 |
| `unit/test_ingestion.py` | 文本工具、三种分块策略、指标计算（Hit@k/MRR/Recall/NDCG） | 李俊贤 |
| `unit/test_generation.py` | 引用解析与校验、语义缓存、Prompt 拼接、LLM 客户端、降级链路 | 李俊贤 |
| `unit/test_gpu_backends.py` | 设备探测、模型可用性判定、**"不静默下载"契约**、transformers 后端 | 李俊贤 |
| `unit/test_index_embedder_consistency.py` | **Embedding 后端降级与索引维度护栏**：Ollama 模型缺失→降级哈希、显式 `prefer` 报错带指引、`check_query_dimension` 维度不一致的可读报错（14 项） | 李俊贤 |
| `unit/test_ocr.py` | OCR 文本规范化与引擎惰性加载 | 李俊贤 |
| `unit/test_tools.py` | **8 个工具**的输入输出契约、参数校验与容错、结果结构（71 项） | 王子璇 |
| `unit/test_agent.py` | **ReAct 循环**（输出解析/终止条件/收尾提醒/短路）、路由、执行器（并行/超时/重试/替代工具/死循环）、记忆（隔离/窗口/摘要）（93 项） | 王子璇 |
| `unit/test_observability.py` | 轨迹记录完整性、指标聚合正确性、**健康检查降级判定与索引维度兼容性**（17 项） | 刘丁夺 |
| `unit/test_frontend_trace.py` | 前端纯渲染函数（轨迹树 / 引用 / 结果摘要 Markdown） | 刘丁夺 |
| `unit/test_citation_realign.py` | **引用编号校正**：薄片段（页首标题块）剔除、[n] 改指真正支撑该句的资料、定不了就标疑（13 项） | 刘丁夺 |
| `unit/test_rag_citation_wiring.py` | 引用流水线接线：**缓存命中路径同样过校正**、配置开关、标疑明细落地（5 项） | 刘丁夺 |
| `unit/test_frontend_chat_states.py` | 前端边界状态：空答案必出警告、未收到 done 必出说明、"生成中"提示、流式异常冒泡（6 项） | 刘丁夺 |
| `e2e/test_pipeline.py` | 完整 RAG 链路与边缘场景 | 李俊贤 |
| `e2e/test_frontend_app.py` | **前端界面可用性**：Streamlit 三栏渲染、一次问答的轨迹树/答案/引用落屏、轨迹与指标真正入账、新建会话清空轨迹（4 项；未装 streamlit 时自动跳过） | 刘丁夺 |
| `e2e/test_concurrency.py` | **并发与会话隔离**（5.4.4）：8 线程同时用不同 session 跑 Agent，断言各自历史不串他人的问题；并发收集指标条数与 Token 不串账（3 项，离线秒级） | 刘丁夺 |

> 模块三的测试全部用"脚本化 LLM"（按预设输出 ReAct JSON），
> **不需要任何真实模型、网络或索引**，因此在任何机器上都能复现；
> 接真实模型的验证走 `python scripts/verify_agent.py --llm ollama|local`。
>
> `e2e/test_frontend_app.py` 用 Streamlit 官方 `AppTest` 无头跑 `src/frontend/app.py`，
> 并把 `src.agent.build_agent` 换成脚本化事件流（见 `docs/开发交接指南.md` 第 7.15 节：
> `@st.cache_resource` 包装过的函数无法从外部打补丁）。它覆盖的是"界面能打开、
> 但检索/渲染其实全程失败"这类纯函数测试抓不到的回归。

## ⚠️ 待补充的测试（对应各自模块）

| 建议文件 | 覆盖内容 | 负责 | 状态 |
| --- | --- | --- | --- |
| `unit/test_react_loop.py` / `unit/test_memory.py` / `unit/test_tools.py` | ReAct 循环、记忆、工具契约 | 王子璇 | ✅ 已合并为 `unit/test_agent.py` + `unit/test_tools.py` |
| `unit/test_observability.py` | 轨迹记录完整性、指标聚合正确性 | 刘丁夺 | ✅ 已补（含降级与维度兼容性用例） |
| `unit/test_frontend_trace.py` / `e2e/test_frontend_app.py` | 前端渲染与界面可用性 | 刘丁夺 | ✅ 已补 |
| `e2e/test_agent_flow.py` | Agent 端到端：提问 → 路由 → 多工具 → 综合回答 | 王子璇 + 刘丁夺 | ✅ Agent 侧由 `scripts/verify_agent.py`（47 项）覆盖、路由与工具选择由 `eval/scripts/eval_agent.py`（55 条实测）覆盖、前端侧由 `e2e/test_frontend_app.py` 覆盖 |
| `e2e/test_concurrency.py` | 多用户并发（方案 5.4.4 要求） | 刘丁夺 | ✅ 已补（离线断言会话隔离 + 指标不串账；真实并发压测见 `eval/scripts/eval_concurrency.py`） |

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
