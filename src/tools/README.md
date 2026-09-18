# 模块三 · 工具集

负责人：**王子璇**（Agent 开发工程师 / `Agent Dev`） ｜ 对应方案 5.3.2 ｜ 状态：**✅ 已实现（8 个工具）**

> 知识库检索工具直接封装模块二的 `src.generation.RagPipeline`，不重写检索逻辑。
> 基类与注册表见 `base.py`：统一 `name` / `description` / `parameters`（JSON Schema 子集）/
> `run(**kwargs)`，`safe_run()` 负责参数校正、校验、超时兜底与计时。

## 工具清单（8 个）

| # | 工具 | 文件 | 说明 |
| --- | --- | --- | --- |
| 1 | 知识库检索 | `kb_search.py` | 封装模块二 RAG 引擎；`mode=answer` 返回带 `[n]` 引用的答案，`mode=context` 只返回原文片段（更省 Token） |
| 2 | 论文元信息 | `paper_meta.py` | 标题 / 作者 / 年份 / DOI / 摘要 / 关键词 / 页数；带证据行与 `missing` 清单（抽不到就留空，不猜） |
| 3 | 论文对比 | `paper_compare.py` | 两篇论文按维度（默认：研究方法 / 数据集 / 实验结果）输出带页码溯源的对照表；可选 LLM 归纳 |
| 4 | 关键词提取 | `keyword_extract.py` | 离线算法：切段 → 段内 n-gram → 词频×词长×位置×边缘×类型打分 → 重叠去重 |
| 5 | 摘要生成 | `summarizer.py` | 背景-方法-结果-结论 四段式结构化摘要；无模型时为可核查的证据摘录 |
| 6 | 当前时间 | `current_time.py` | 系统时间（含星期/时区）；路由实验中"不该走检索"的典型用例 |
| 7 | 计算器 | `calculator.py` | 四则运算与常用数学函数，`ast` 白名单求值（不用 `eval`）；支持中文算式（"3.14 乘以 2.56"） |
| 8 | 联网搜索 | `web_search.py` | DuckDuckGo（可选，需联网）；离线时自动标记不可用并从工具清单里消失 |

### 关于"7 个还是 8 个工具"（原 README 的待确认项 → 已确认）

方案 5.3.2 的表格列了 **7 个**工具，而模块三产出清单写"**8 个**已注册可调用的工具"。
两者并不矛盾：**差的那一个是计算器** —— `docs/开发交接指南.md` 第 4.3 节的路由实验
（RQ2）明确要求"算术问题 → 计算器（不走检索，省 80% Token）"，而 7 个工具的表格里
没有能承担这个角色的工具。本模块按 8 个实现，注册表 `build_default_registry()`
返回的全部工具名为：

```
kb_search, paper_meta, paper_compare, keyword_extract, summarizer,
current_time, calculator, web_search
```

## 统一约定

| 约定 | 说明 |
| --- | --- |
| 参数 schema | JSON Schema 子集（`type`/`properties`/`required`/`enum`/`items`），既可渲染进 Prompt，也可在调用前校验 |
| 严格校验 | 默认拒绝 schema 之外的参数（`strict_parameters=True`），把"模型写了不存在的参数"如实反馈回去 |
| 容错校正 | 别名映射（`input`/`question` → `query`）、字符串数字转类型、裸字符串落到"主参数" |
| 上下文注入 | 工具可声明 `context_parameters`（如 `session_id`），由执行器自动补齐，不需模型填写 |
| 失败不抛异常 | 参数错误、依赖缺失、超时、内部异常一律转成失败的 `ToolResult`，附带**用法提示**，让 Agent 有机会自我修正 |
| Observation 上限 | 单条工具输出回填上限 1500 字符（`AgentConfig.observation_max_chars`），防止一个工具吃掉整个上下文 |

## 依赖与降级

- 重型依赖（`faiss` / `sentence-transformers` / `rapidocr` / `ddgs`）全部**惰性导入**，
  缺失或离线时给出明确提示或降级路径，不静默失败。
- 论文类工具通过 `store.all_chunks()` 取语料，因此**只需要一个已建索引**（`data/vectorstore`），
  可用 `python scripts/build_index.py` 生成。
- 需要模型的工具（`summarizer` / `paper_compare` 的归纳段）在没有 LLM 时自动走离线路径，
  并在结果元数据里标明 `llm.used=false` 与原因。

## 验证方式

```bash
python -m pytest tests/unit/test_tools.py    # 71 项，约 4 秒，无需模型/网络/索引
python scripts/verify_agent.py               # 端到端检查工具层（含真实语料路径）
```
