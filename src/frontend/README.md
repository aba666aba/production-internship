# 模块四 · 前端展示

负责人：**刘丁夺**（前端开发工程师 / `Frontend`） ｜ 对应方案 5.4.3 – 5.4.4 ｜ 状态：**✅ 已实现**

> 三栏布局：左栏文档管理，中栏流式对话，右栏 Agent 推理轨迹树。
> 启动后即可在**无模型、无向量库**的离线环境跑通（自动降级为离线哈希 Embedding 与抽取式生成）。

## 文件划分

| 文件 / 目录 | 说明 |
| --- | --- |
| `app.py` | Streamlit 入口：三栏编排、会话管理、`Agent` 装配（`@st.cache_resource` 缓存） |
| `components/chat.py` | 对话历史渲染 + `stream_agent()` 流式消费（实时刷新轨迹树 + 打字机答案 + 引用） |
| `components/sidebar.py` | 文档上传/删除/建索引 + 健康检查面板 |
| `components/trace.py` | 轨迹树 / 引用 / 结果摘要的 Markdown 渲染（纯函数，无 Streamlit 依赖，可单测） |

## 页面布局

| 区域 | 内容 |
| --- | --- |
| 左侧面板 | 文档上传与管理（批量上传、增量/全重建索引、删除）、系统健康状态 |
| 中央主区域 | 对话窗口（会话切换、流式打字机、Markdown 渲染、引用溯源） |
| 右侧面板 | Agent 推理轨迹树（Thought / Action / Observation）、本次结果指标、累计指标 |

## 功能清单

- [x] 对话历史管理（新建会话、切换会话、清空会话；记忆按 `session_id` 隔离）
- [x] 知识库管理面板（已上传文档列表、向量化状态、删除与重建索引）
- [x] 指标面板（Token 消耗、平均延迟、工具调用成功率、停止原因）
- [x] 健康检查状态指示（设备 / Ollama / 语义 Embedding / 向量库 / Agent 工具）

## 启动

```bash
# 先建索引（可选；前端左栏也可一键建索引）
python scripts/build_index.py

# 启动前端（在任意目录、用相对或绝对路径都可以）
streamlit run src/frontend/app.py
streamlit run F:\path\to\production-internship\src\frontend\app.py
```

> `app.py` 会在导入 `src.*` 之前把仓库根注入 `sys.path` —— `streamlit run` 只把**脚本所在目录**
> 加进 `sys.path`，不含当前工作目录，所以不注入就会报
> `ModuleNotFoundError: No module named 'src'`（见 `docs/开发交接指南.md` 第 7.16 节）。
> 若模型/索引不在默认位置，建议在启动前设好环境变量（`EMBEDDING_MODEL` / `LLM_MODEL` 等），
> 否则会看到左栏「系统状态」里的降级提示。

默认访问地址：<http://localhost:8501>

## 与 Agent 层的对接

前端**直接消费 `ReActAgent.stream()` 事件流**（`route` / `thought` / `action` /
`observation` / `error` / `done`），因此右侧轨迹树展示的是**真实决策过程**，
而非仅有最终答案；`done` 事件携带完整 `AgentResult`，用于写轨迹、累积指标与渲染引用。
