# 智能科研助理

基于 RAG + Agent 的论文知识库问答系统 —— Python 后端包。

对应模块一～模块四，目录划分与小组角色分工一致（见项目根目录 `README.md`）。

## 统一约定

- **配置**：所有可调参数集中在 `config.py`，禁止在业务代码中硬编码路径与模型名
- **数据契约**：跨模块传递的数据结构统一在 `config.py` 或各自模块的 `schema` 中定义，避免格式不一致
- **禁止反向依赖**：`retrieval` 不得引用 `agent`；`agent` 通过 `tools/` 间接调用下层能力
- **可观测**：任何 LLM / 检索调用都应通过 `observability/metrics.py` 记录耗时与 Token
