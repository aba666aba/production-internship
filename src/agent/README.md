# 模块三 · Agent 决策层

负责人：**王子璇**（Agent 开发工程师 / `Agent Dev`） ｜ 对应方案 5.3.1 – 5.3.4 ｜ 状态：**✅ 已实现**

> 快速上手：`python scripts/verify_agent.py`（离线自检 47 项）→
> `python -c "from src.agent import build_agent; print(build_agent().run('ViT 用了多大的 patch？').trace_text())"`
> 设计细节见 [`docs/技术设计文档.md`](../../docs/技术设计文档.md) 第 5.3 节。

## 文件划分

| 文件 | 对应任务 | 说明 |
| --- | --- | --- |
| `react_loop.py` | 5.3.1 | **手写 ReAct 核心循环**（不使用 LangChain 高层封装）：System Prompt 构造、模型输出解析（JSON 为主 / 经典文本格式兜底）、Thought → Action → Observation、四种终止条件、Token 统计、轨迹导出 |
| `router.py` | 5.3.3 | 工具选择路由：10 条规则把问题分到 8 类；置信度 ≥ 阈值且**单意图**时直接调工具、跳过 LLM 推理（算术题省 100% 推理 Token） |
| `executor.py` | 5.3.3 | 并行工具调用（分档并发）、超时控制（线程 + join 预算）、失败重试（退避）、替代工具切换、死循环检测 |
| `memory.py` | 5.3.4 | 会话隔离、滑动窗口 Token 管理、对话摘要压缩（有模型走 LLM，无模型走离线抽取式） |

## ReAct 循环

```text
        ┌──────────────────────────────────────┐
        │  Thought   推理当前状态、规划下一步     │
        │     ↓                                │
        │  Action    选择并执行工具（可并行多个） │
        │     ↓                                │
        │  Observation  观察结果，决定继续/终止   │
        └──────────────────────────────────────┘
                   ↑______________|
     终止条件：final_answer ｜ 达最大迭代轮次（再要一次收尾答案）
               ｜ 检测到重复调用（同一工具+参数）｜ 模型调用异常
```

### 输出协议（System Prompt 里明确约定）

```jsonc
// 调用单个工具
{"thought": "推理过程", "action": "kb_search", "action_input": {"query": "ViT patch 大小"}}

// 并行调用多个互不依赖的工具
{"thought": "两个独立子问题", "actions": [
  {"action": "current_time", "action_input": {}},
  {"action": "keyword_extract", "action_input": {"question": "..."}}
]}

// 结束并回答
{"thought": "资料已足够", "final_answer": "…[1]"}
```

解析层做了三层容错：JSON（含 Markdown 代码块、前后夹带解释文字）→ 经典文本
`Thought/Action/Action Input` 格式 → 纯文本直接当作答案。解析失败不会中断流程，
而是把错误说明作为一次 Observation 回填给模型自我修正。

## 对外接口

```python
from src.agent import build_agent, ReActAgent, ToolRouter, ConversationMemory

# 一站式装配（工具 + 模型 + 记忆 + 路由；pipeline 复用模块二的 RAG 链路）
agent = build_agent()
result = agent.run("对比这两篇论文的方法", session_id="user-1")

result.answer           # str
result.steps            # list[AgentStep]：前端轨迹树用（含 thought/action/observation/耗时/是否并行）
result.citations        # list[Citation]：答案里的引用（来源 + 页码）
result.stopped_reason   # done | routed | max_iterations | loop_detected | error | empty_question
result.total_tokens     # 累计 Token（路由短路时为 0）
result.to_dict()        # 可直接 JSON 序列化给前端
result.trace_text()     # 人类可读的完整轨迹（贴报告/PPT）

# 流式：route → thought/action/observation → notice → done
for event in agent.stream("深度学习怎么解决梯度消失？"):
    ...
```

## 与其他模块的衔接

| 依赖 | 用法 |
| --- | --- |
| 模块二 RAG | `kb_search` 工具直接封装 `RagPipeline.ask()`，不重写检索/生成逻辑 |
| 模块一 检索 | 论文类工具在单篇论文内部复用模块一手写 BM25；分句/分词复用 `src.text_utils` |
| 模块四 前端 | `AgentResult.steps` + `AgentEvent` 供轨迹树与打字机效果；`agent.describe()` 供健康检查面板 |
| 模块五 评测 | `result.total_tokens` / `tool_calls` / `tool_failures` / `stopped_reason` 是路由实验（RQ2）与 Agent 指标的原始数据 |

## 配置（`src/config.py`，禁止在各模块里硬编码）

| 配置 | 默认值 | 说明 |
| --- | --- | --- |
| `AgentConfig.max_iterations` | 5 | ReAct 最大轮次 |
| `AgentConfig.tool_timeout` | 30s | 单次工具调用超时 |
| `AgentConfig.max_retries` | 2 | 可重试失败的重试次数 |
| `AgentConfig.max_repeat_calls` | 2 | 同一「工具+参数」重复几次判定死循环 |
| `AgentConfig.fallback_tools` | kb_search→keyword_extract 等 | 失败后的替代工具 |
| `AgentConfig.enable_routing` / `routing_shortcut_confidence` | True / 0.8 | 路由开关与短路阈值 |
| `MemoryConfig.window_tokens` | 4000 | 记忆滑动窗口 |
| `MemoryConfig.summarize_threshold` / `keep_recent_turns` | 8 / 3 | 摘要压缩触发与保留 |

## 能力边界（如实说明，勿当成已完成效果）

1. **路由是规则不是模型**：正则 + 关键词，零 Token 成本但只能覆盖已知问法；
   没命中时退化为"默认走 kb_search"提示，不短路。
2. **摘要压缩的质量取决于模型**：无模型时是抽取式拼接（可复现但粗糙），
   摘要来源在 `SessionState.summary_source` 里标明 `llm` / `extractive`。
3. **超时无法强杀线程**：Python 线程不可中断，超时后工具线程可能仍跑完；
   由于工具都是只读的检索/计算，不会破坏状态（已在 `executor.py` 文档中说明）。
4. **元信息抽取是启发式**：PDF 首页排版千差万别，抽不到就留空并给出证据行；
   双栏排版的 PDF 摘要可能混入邻栏文字（模块一文本抽取的固有现象）。
5. **Agent 答案的引用来自检索**：`citations` 是 `kb_search` 返回的引用列表，
   不是模型"自己标注的引用"，模型给出的 `[n]` 仍需按模块二的引用校验流程核对。

## 验证方式

```bash
python -m pytest tests/unit/test_agent.py tests/unit/test_tools.py   # 157 项，约 8 秒，无需模型
python scripts/verify_agent.py                                       # 端到端 47 项检查
python scripts/verify_agent.py --llm ollama -v                        # 接真实模型再跑一轮
```
