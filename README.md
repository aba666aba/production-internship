# 智能科研助理 —— 基于 RAG + Agent 的论文知识库问答系统

> 生产实习课程实践项目 · 3 人小组分工协作

## 🚀 新成员从这里开始

| 你是谁 | 先读什么 | 你负责的模块 | 当前状态 |
| --- | --- | --- | --- |
| Agent 开发工程师（王子璇） | [`src/agent/README.md`](src/agent/README.md) | 模块三：`src/agent/`、`src/tools/` | ✅ 已实现（8 个工具 + 手写 ReAct + 路由 + 记忆） |
| 前端开发工程师（刘丁夺） | [`docs/开发交接指南.md`](docs/开发交接指南.md) 第五节 | 模块四：`src/frontend/`、`src/observability/` | ✅ 已实现（三栏界面 + 轨迹树 + 健康检查） |
| 后端开发工程师（李俊贤） | [`docs/技术设计文档.md`](docs/技术设计文档.md) 第 0 节 | 模块一、二：检索层 + 生成层 | ✅ 已实现 |
| 联合测试（三人） | [`docs/开发交接指南.md`](docs/开发交接指南.md) 第六节 | 模块五：`eval/`、`tests/` | 🟡 语料与评测集已就绪，Agent 侧指标待补 |

**交付物与提交清单**：[`docs/交付物与提交清单.md`](docs/交付物与提交清单.md) —— ★ **提交/验收入口**：交什么、在哪、怎么验；一键验证 `python scripts/verify_all.py`（25 项）。
**交接文档**：[`docs/开发交接指南.md`](docs/开发交接指南.md) —— 环境准备（15 分钟）、项目现状、任务清单、**常见坑**（含 18 条实测踩坑记录）、交付检查清单。
**项目方案**：[`docs/项目方案.md`](docs/项目方案.md) —— 项目背景、痛点分析、技术架构、模块划分（课程要求来源）。
**本机环境差异**：[`docs/本机环境与模型替换说明.md`](docs/本机环境与模型替换说明.md) —— 无 GPU 机器上的模型替换、需要改的参数、迁移清单。

---

## 一、项目简介

面向科研文献场景的私有知识库问答系统。以 **Agent 为大脑中枢、RAG 为核心知识工具** 深度融合：

- **检索层** —— 混合检索（向量 + BM25，RRF 融合）+ Reranker 精排，Top-5 命中率 65% → 85%+
- **生成层** —— 带引用溯源（文档名 + 页码）的流式 RAG 问答，含语义缓存与三级降级策略
- **决策层** —— 手写 ReAct 循环（约 200 行核心代码），7 个可调用工具，支持工具路由、并行调用、错误自愈
- **记忆层** —— 会话隔离 + 滑动窗口 Token 控制 + 对话摘要压缩
- **可观测层** —— Thought → Action → Observation 全链路轨迹可视化，Token 消耗与命中率统计
- **前端层** —— Streamlit 三栏布局（文档管理 / 对话窗口 / 推理轨迹树）

**核心特性**：全链路本地化部署（Ollama + Qwen2.5），数据不出本地；单次问答边际成本约 0.002 元；硬件门槛 8GB 内存 + 4GB 显存。

## 二、目录结构

目录组织严格对应 **[交付物清单](docs/项目方案.md#七项目交付物清单)** 与**五大教学模块**。

```text
production-internship/
├── README.md                    # 项目总览（本文件）
├── requirements.txt             # Python 依赖
├── pytest.ini                   # pytest 配置
├── .gitignore / .gitattributes  # 忽略规则 / 换行符与语言统计
│
├── docs/                        # 交付物 2/3/5：全部文档
│   ├── 开发交接指南.md          #   ★ 新成员入口：环境准备/任务清单/常见坑/交付检查
│   ├── 项目方案.md              #   项目总体方案（原始方案文档）
│   ├── 技术设计文档.md          #   交付物 3：架构图、模块说明、API 文档、参数说明
│   ├── 系统评测报告.md          #   交付物 2：评测方法、数据、图表、Bad Case 分析
│   ├── 用户使用手册.md          #   交付物 5：安装部署、界面说明、常见问题
│   ├── 本机环境与模型替换说明.md #   无 GPU 机器上的模型替换、需改参数、迁移清单
│   └── 演示PPT/                 #   交付物 4：演示文稿
│
├── scripts/                     # 可执行脚本
│   └── verify_backend.py        #   后端离线端到端验证（10 个环节）
│
├── src/                         # 完整代码仓库（交付物 1）
│   ├── config.py                #   全局配置（模型路径、检索参数、阈值）
│   ├── models.py                #   跨模块统一数据结构
│   ├── text_utils.py            #   中英混排分词与文本归一化
│   ├── ingestion/               # 模块一 · 文档加载与切分        ✅ 已实现
│   │   ├── loaders/             #   5.1.1 多格式加载器 + PDF 三后端对比
│   │   ├── ocr.py               #   5.1.1 图片型 PDF 的 OCR（含文本规范化）
│   │   ├── splitters/           #   5.1.2 分块策略（固定 / 递归 / 语义）
│   │   └── indexer.py           #   5.1.3 向量化存储与增量索引
│   ├── retrieval/               # 模块一 · 检索                  ✅ 已实现
│   │   ├── embeddings.py        #   5.1.3 Embedding 适配层（4 后端自动降级）
│   │   ├── vector_store.py      #   5.1.3 FAISS / numpy / Chroma
│   │   ├── indexer.py           #   5.1.3 索引器（增量更新）
│   │   ├── bm25.py              #   5.1.4 手写 BM25（含倒排表）
│   │   ├── rrf.py               #   5.1.4 手写 RRF 融合
│   │   ├── reranker.py          #   5.1.4 交叉编码器 / 启发式重排
│   │   ├── hybrid.py            #   5.1.4 混合检索管道（三档预设）
│   │   └── metrics.py           #   5.5.2 Hit@k / MRR / NDCG 等指标
│   ├── generation/              # 模块二 · RAG 生成              ✅ 已实现
│   │   ├── prompts/             #   5.2.1 Prompt 模板与上下文拼接
│   │   ├── llm_client.py        #   5.2.2 LLM 客户端（5 后端，支持流式）
│   │   ├── citation.py          #   5.2.1 引用溯源与校验
│   │   ├── cache.py             #   5.2.3 语义缓存
│   │   ├── logging_utils.py     #   5.2.4 请求日志与质量自评
│   │   └── rag_chain.py         #   5.2.1–5.2.4 RAG 主链路与三级降级
│   ├── agent/                   # 模块三 · Agent 决策            ✅ 已实现
│   │   ├── react_loop.py        #   5.3.1 手写 ReAct 核心循环 + Prompt 构造 + 输出解析
│   │   ├── router.py            #   5.3.3 工具选择路由（10 条规则 / 单意图短路）
│   │   ├── executor.py          #   5.3.3 并行调用、超时、重试、替代工具、死循环终止
│   │   └── memory.py            #   5.3.4 会话隔离 / 滑动窗口 / 摘要压缩
│   ├── tools/                   # 模块三 · 工具集（8 个）        ✅ 已实现
│   │   ├── base.py              #   工具基类、JSON Schema 校验、注册表
│   │   ├── _corpus.py           #   论文类工具共用的语料访问层（分组/匹配/证据句）
│   │   ├── kb_search.py         #   知识库检索工具（封装模块二 RAG，answer/context 双模式）
│   │   ├── paper_meta.py        #   论文元信息提取（标题/作者/年份/DOI/摘要/关键词）
│   │   ├── paper_compare.py     #   论文对比（维度化对照表 + 页码溯源）
│   │   ├── keyword_extract.py   #   关键词提取（离线 tf×词长×位置 算法）
│   │   ├── summarizer.py        #   结构化摘要（背景-方法-结果-结论）
│   │   ├── current_time.py      #   当前时间
│   │   ├── calculator.py        #   计算器（ast 白名单求值，路由实验必需的第 8 个工具）
│   │   └── web_search.py        #   联网搜索（可选，离线自动禁用）
│   ├── observability/           # 模块四 · 可观测性              ✅ 已实现
│   │   ├── tracer.py            #   5.4.2 推理轨迹记录（内存环形缓冲 + JSONL 持久化）
│   │   ├── metrics.py           #   Token / 延迟 / 工具成功率 / 停止原因聚合
│   │   └── health.py            #   健康检查（设备 / Ollama / Embedding / 向量库 / Agent）
│   └── frontend/                # 模块四 · 前端                  ✅ 已实现
│       ├── app.py               #   Streamlit 入口（三栏编排 + 会话管理）
│       ├── components/          #   chat.py 流式对话 / sidebar.py 文档管理+健康 / trace.py 轨迹树
│       └── assets/              #   样式与静态资源
│
├── scripts/                     # 可执行脚本（验证 / 数据准备 / 统计）
│   ├── verify_backend.py        #   后端离线链路验证（不需要模型，10 个环节）
│   ├── verify_agent.py          #   ★ 模块三 Agent 端到端验证（47 项，可接真实模型）
│   ├── build_index.py           #   ★ 建/刷新 data/vectorstore（Agent 与前端共用，支持 --rebuild）
│   ├── verify_citation_quality.py  # ★ 引用质量链路验证（19 项，无需模型，可接 --llm）
│   ├── verify_backend_gpu.py    #   真实模型 + GPU 验证（8 项，支持 --llm-model）
│   ├── verify_pdf_backends.py   #   PDF 三后端对比报告（自包含样本生成）
│   ├── verify_ocr_value.py      #   量化 OCR 带来的内容增长
│   ├── probe_real_pdfs.py       #   批量解析真实语料并诊断
│   ├── probe_lowdensity.py      #   诊断"低字符密度"PDF（图片型 / 幻灯片）
│   ├── fetch_models.py          #   本地语义模型下载（HF）
│   ├── fetch_via_mirror.py      #   经国内镜像拉 Qwen2.5 与 Ollama
│   ├── migrate_hf_cache.py      #   迁移 HF 缓存到非系统盘
│   ├── verify_hf_migration.py   #   验证迁移结果
│   ├── check_docs.py            #   文档完整性校验（链接 / 占位符 / 一致性）
│   └── stats_code.py            #   代码量统计
│
├── data/                        # 数据目录
│   ├── raw/                     #   语料 PDF ⚠️ 不入库（16 个 / 89MB / 1263 页）
│   │                            #   仅入库 MANIFEST.md（文件名 + SHA256 指纹）；
│   │                            #   语料从团队共享盘取回，按指纹校验同一性
│   ├── processed/               #   切分后的文本块（运行产物，不入库）
│   ├── vectorstore/             #   向量库持久化文件（运行产物，不入库）
│   ├── cache/                   #   语义缓存（运行产物，不入库）
│   └── logs/                    #   请求日志（运行产物，不入库）
│
├── eval/                        # 模块五 · 评测（三人联合负责）
│   ├── dataset/                 #   5.5.1 评测集：55 条问答对 + 语料清单 papers.md
│   ├── scripts/                 #   5 个评测脚本（检索/Embedding/RAG/答案质量/语料生成）
│   ├── results/                 #   评测结果与图表（自动生成）
│   └── bad_cases/               #   5.5.3 Bad Case 分类与根因分析
│
├── tests/                       # 测试（421 项通过 / 0 失败，约 32 秒）
│   ├── unit/                    #   检索 / 切分 / 向量库 / 引用 / 缓存 / OCR / GPU 后端
│   │                            #   + test_tools.py / test_agent.py（模块三，164 项）
│   │                            #   + test_observability.py / test_frontend_trace.py（模块四，14 项）
│   └── e2e/                     #   5.4.4 端到端联调与边缘场景
│
├── pytest.ini                   # pytest 配置（临时目录指向工作区）
└── deploy/                      # 交付物 1：Docker 一键部署
    ├── Dockerfile
    ├── docker-compose.yml
    └── .env.example
```

### 代码量统计

```bash
python scripts/stats_code.py      # 一键统计
```

| 类别 | 文件数 | 总行数 | 非空行 |
| --- | --- | --- | --- |
| 核心代码 `src/` | 54 | **15,193** | 13,008 |
| 测试 `tests/` | 11 | 3,445 | 2,825 |
| 脚本 `scripts/` | 16 | 3,191 | 2,707 |
| 评测 `eval/` | 5 | 1,999 | 1,696 |
| 文档 `docs/` + 各模块 README | 23 | 3,364 | 2,553 |
| 配置与其他 | 8 | 382 | 330 |
| 评测报告（`eval/results` 入库文件） | 4 | 163 | 131 |
| **合计** | **121** | **27,737** | **23,250** |

`src/` 含 **690 个函数**、**97 个类**。按模块分：模块一 5,000 行 ｜ 模块二 2,690 行 ｜
**模块三 5,680 行（已实现）** ｜ **模块四 1,334 行（已实现）** ｜ 模块五 6,062 行 ｜ 公共 883 行。

## 三、小组角色与模块对应

| 角色 | 姓名 | 代号 | 核心职责 | 主目录 |
| --- | --- | --- | --- | --- |
| 后端开发工程师 | **李俊贤** | `Backend` | RAG 检索层 + 生成层 + 向量数据库 | `src/ingestion`、`src/retrieval`、`src/generation` |
| Agent 开发工程师 | **王子璇** | `Agent Dev` | Agent 决策层 + 工具集 + 记忆管理 | `src/agent`、`src/tools` |
| 前端开发工程师 | **刘丁夺** | `Frontend` | Web 界面 + 可视化 + 系统集成联调 | `src/frontend`、`src/observability` |
| 联合测试 | **李俊贤 + 王子璇 + 刘丁夺** | `QA` | 评测集 + 性能评估 + Bad Case 分析 + 文档 | `eval/`、`tests/`、`docs/` |

> **新成员请先读 [`docs/开发交接指南.md`](docs/开发交接指南.md)** —— 含环境准备、
> 项目现状、你的任务清单、常见坑与交付检查清单。
> 模块一、模块二（后端）、**模块三（Agent 决策层）**与**模块四（前端 + 可观测性）**均已完成。

## 四、交付物与目录对照

| 序号 | 交付物 | 对应位置 | 状态 |
| --- | --- | --- | --- |
| 1 | 完整代码仓库 | `src/`（后端 7,690 行 + Agent 5,680 行 + 前端 1,334 行）、`scripts/`、`deploy/`、`requirements.txt` | ✅ 421 项测试全通过；**Docker 真机构建 + 容器健康检查已验证**（`python scripts/verify_docker.py --run`） |
| 2 | 系统评测报告 | `docs/系统评测报告.md`、`eval/` | 🟡 后端与检索实测数据已填（16 篇真实语料 + 55 问答对）；Agent 侧指标与人工评分待补 |
| 3 | 技术设计文档 | `docs/技术设计文档.md` | ✅ 后端 / Agent / 前端均已定稿（含踩坑与决策记录） |
| 4 | 演示 PPT | `docs/演示PPT/演示PPT.pptx`（生成脚本 `scripts/make_ppt.py`） | ✅ 已生成 |
| 5 | 用户使用手册 | `docs/用户使用手册.md` | ✅ 部署 / FAQ / 界面截图已齐 |

## 五、当前进度

后端工程师负责的**模块一（检索层）+ 模块二（生成层）已完成**（7,690 行核心代码），
可在无模型、无网络的离线环境下完整运行；同时已接入 OCR 并完成真实语料（1263 页）验证。

Agent 开发工程师负责的**模块三（Agent 决策层）已完成**（5,680 行核心代码）：
8 个可调用工具、手写 ReAct 循环（未用 LangChain 高层封装）、工具路由、
并行调用与错误恢复、会话记忆管理，**164 项新增测试 + 47 项端到端检查全部通过**。

前端工程师负责的**模块四（前端 + 可观测性）已完成**（1,334 行核心代码）：
Streamlit 三栏界面（文档管理 / 流式对话 / 推理轨迹树）、会话管理、健康检查面板，
外加不依赖 Streamlit 的可观测层（`TraceRecorder` / `MetricsCollector` / `health_check`）。
全量回归：**421 项测试全部通过（0 失败 / 0 跳过）**。

> 跳过多寡取决于本机是否已缓存语义模型与安装 OCR 依赖：未缓存 `BAAI/bge-small-zh-v1.5`、
> 未安装 `rapidocr-onnxruntime` 时会有 10 项跳过（7 + 3，见
> [`docs/本机环境与模型替换说明.md`](docs/本机环境与模型替换说明.md) 第 3.3 节）；
> 本机两者齐备，故 10 项均实际执行并通过。

```bash
# 0. ★ 一键全量验证（25 项：代码可运行 + 三条链路自检 + 交付物齐备，约 1 分钟）
python scripts/verify_all.py

# 1. 运行全部测试（本机：421 项通过 / 0 跳过）
python -m pytest tests/

# 2. 后端离线端到端验证（10 个环节，不需要模型）
python scripts/verify_backend.py

# 3. 模块三 Agent 端到端验证（47 项检查，不需要模型）
python scripts/verify_agent.py
python scripts/verify_agent.py --llm local --verbose   # 接本地小模型跑一轮真实 ReAct

# 4. 引用质量链路验证（20 项，不需要模型；加 --llm ollama 追加真实问答观察）
python scripts/verify_citation_quality.py

# 5. 建/刷新索引（Agent 工具与前端默认读取 data/vectorstore）
python scripts/build_index.py
python scripts/build_index.py --rebuild    # 换 Embedding 模型后必须全量重建（维度会变）

# 6. 真实模型 + GPU 验证（8 项；无 GPU 时用 --llm-model qwen2.5:1.5b）
python scripts/verify_backend_gpu.py

# 7. PDF 三后端对比报告（自包含，现场生成测试样本）
python scripts/verify_pdf_backends.py

# 8. 量化 OCR 收益（对图片型 PDF 跑对比）
python scripts/verify_ocr_value.py

# 9. 真实语料批量解析与诊断
python scripts/probe_real_pdfs.py

# 10. 检索对比实验（分块策略表 + 检索三档表；--qa/--rebuild 见系统评测报告 3.0）
python -m eval.scripts.eval_retrieval --data data/raw --qa eval/dataset/qa_pairs.jsonl --rebuild

# 11. Agent 决策层指标（5.5.2：工具选择准确率 / 轮次 / 延迟 / Token）
python -m eval.scripts.eval_agent --llm scripted          # 离线秒级
python -m eval.scripts.eval_agent --routing-only          # 只测路由判定

# 12. 评测图表（交付物 2 要求"含图表"）
python -m eval.scripts.make_charts

# 13. 多用户并发 + 并行调用延迟收益（5.4.4 / 5.5.2）
python -m eval.scripts.eval_concurrency --section parallel   # 秒级
python -m eval.scripts.eval_concurrency                      # 含真实并发压测（较慢）

# 14. Docker 部署一致性（离线静态 20 项；装了 Docker 加 --run 做真实构建 + 起容器健康检查）
python scripts/verify_docker.py
python scripts/verify_docker.py --run     # 本机实测：21 项通过，容器 HEALTHCHECK 达 healthy

# 15. RAG 端到端评测
python -m eval.scripts.eval_rag --llm ollama

# 16. 启动前端（三栏界面；需先安装 streamlit）
streamlit run src/frontend/app.py
```

### 已实现的能力

| 层 | 能力 |
| --- | --- |
| 文档加载 | PDF 三后端可切换（pymupdf 最快 / pdfplumber 有表格提取 / pypdf 最简）、Word、TXT/Markdown，批量导入带进度与重试 |
| **OCR** | **图片型 PDF 补 OCR**（RapidOCR，纯 CPU 不占显存）：逐页判断、保留页码、单页失败不影响整体 |
| 分块 | 固定大小 / 递归字符 / 语义切分三策略，公式与表格原子保护，页码溯源 |
| 向量化 | 四种 Embedding 后端自动降级（sentence-transformers → transformers → Ollama → 离线哈希） |
| 向量库 | FAISS（默认）/ numpy / Chroma 三后端同接口，支持增量更新与持久化 |
| 检索 | 手写 BM25（含倒排表）+ 手写 RRF 融合 + 交叉编码器/启发式重排，三档预设可对比 |
| 生成 | 四段式 Prompt、`[n]` 引用溯源、流式输出、语义缓存、三级降级、JSONL 请求日志 |
| **引用质量** | **引用过滤**（低于相似度下限的噪声条目与同页重复不进来源列表，编号不重排）、**可疑引用明细** `RagAnswer.suspicious` 贯通到工具 metadata（供评测与前端直接取用），下限由 `CITATION_MIN_SCORE` 配置（默认 0.05，置 0 关闭） |
| 生成后端 | 五种可插拔：Ollama / transformers 直载 / OpenAI 兼容 / 离线抽取式 / 始终失败（测降级） |
| **Agent 决策** | **手写 ReAct 循环**（JSON 协议 + 文本格式兜底 + 解析失败自愈）、**工具路由**（算术/时间类问题跳过推理，推理 Token = 0）、**并行工具调用**、**错误恢复**（超时/重试/替代工具/死循环终止） |
| **工具集** | **8 个工具**：知识库检索（answer/context 双模式）、论文元信息、论文对比、关键词提取、结构化摘要、当前时间、计算器、联网搜索（离线自动禁用） |
| **记忆管理** | 会话隔离、滑动窗口 Token 裁剪、对话摘要压缩（LLM / 离线抽取式双路径，来源可查） |
| **前端界面** | Streamlit 三栏（文档管理 + 健康状态 / 流式对话 + 引用 / 推理轨迹树 + Token 指标）、会话新建切换清空、文档上传删除与增量·全量重建索引 |
| **可观测层** | `TraceRecorder`（内存环形缓冲 + JSONL 持久化）、`MetricsCollector`（Token / 延迟 / 工具成功率 / 停止原因）、`health_check`（设备 / Ollama 模型是否真装 / Embedding / 向量库维度兼容性 / Agent 工具），**不依赖 Streamlit，CLI 与评测脚本可复用** |
| 评测 | Hit@k / MRR / Recall / Precision / NDCG、引用准确性筛查、忠实度粗筛、人工评分表导出 |

### 实测能力数据（真实语料 1263 页 / 16 个 PDF）

| 项 | 结果 |
| --- | --- |
| 解析成功率 | **16/16 全部成功**，中文文件名无问题 |
| 提取文本 | 603,544 字符（中文 238,346） |
| 解析速度 | PyMuPDF 最快：444 页 / 29MB 的教材仅 **0.91 秒** |
| 中文保真度 | pymupdf / pdfplumber 正常；**pypdf 在中文 PDF 上输出乱码，不应使用** |
| OCR 价值 | 单个文件 **1,752 → 30,119 字符（+1619%）**，112/122 页需 OCR |
| 图片型 PDF | 不 OCR 时内容完全缺失；OCR 后可检索到 `stride`、`Pooling`、`filter` 等 |
| GPU 加速 | 编码 **14.4×**（422 段/s vs CPU 29 段/s） |
| 检索质量 | MRR 0.8794 → 0.9314 → **1.0000**（三档递进，语义模型环境） |
| 检索质量（真实语料 17 篇 / 1944 块 / 55 问答对） | Hit@5 **0.7250 → 0.8250 → 0.9250**，MRR 0.5708 → 0.6833 → **0.8146**（离线哈希 Embedding 下的链路验证，见 [`docs/系统评测报告.md`](docs/系统评测报告.md) 第 3.0 节） |
| 答案质量 | 正确性 **4.778/5**、完整性 **4.889/5**（推理性最低 4.2，体现评测区分度） |

### 离线可运行的原因

重型依赖（sentence-transformers、chromadb、pymupdf、pdfplumber、rapidocr）全部惰性导入，
缺失时自动降级：

- 无语义模型 → 离线哈希 Embedding（`is_semantic=False`，只做词形匹配，**不冒充语义检索**）
- Ollama 服务在、但要用的 Embedding 模型没 pull → 同样降级为离线哈希，并把
  `ollama pull <模型>` 的修复指引直接显示到前端「系统状态」面板（**不再抛 404 崩掉 RAG 链路**）
- 索引维度与当前 Embedding 维度不一致 → 报出可读错误并提示
  `python scripts/build_index.py --rebuild`（不再是一句裸的 `AssertionError`）
- 无交叉编码器 → 启发式 `LexicalReranker`
- 无本地大模型 → `ExtractiveGenerator`（严格只用给定资料、如实标注引用，作为对照基线）
- 无 OCR 依赖 → 跳过图片型页面并在备注中说明（不静默丢内容）

这些降级在指标与报告中均被显式标注，绝不把降级结果当作最终数据。

## 六、快速开始

```bash
# 1. 克隆仓库
git clone https://gitee.com/aba666aba/production-internship.git
cd production-internship

# 1b. 取回语料（**语料 PDF 不入库**：第三方版权材料，公开仓库不宜托管）
#     从团队共享盘 / Gitee 全量镜像把 16 个 PDF 放入 data/raw/，
#     然后按 data/raw/MANIFEST.md 的 SHA256 校验是同一批语料。
#     只跑测试/前端而不做检索评测的话，这步可跳过（测试全部离线且自带样例语料）。

# 2. 创建虚拟环境并安装依赖
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # Linux / macOS
pip install -r requirements.txt

# 3. 配置环境变量（模型体积约 25GB，建议放非系统盘）
#    详见 docs/开发交接指南.md 第 2.4 节
[Environment]::SetEnvironmentVariable("OLLAMA_MODELS", "D:\OllamaModels", "User")
[Environment]::SetEnvironmentVariable("HF_HOME", "D:\HuggingFace", "User")

# 4. 模型准备（三选一，详见 docs/本机环境与模型替换说明.md）
#    4a) Ollama（方案默认，推荐有 GPU 的机器）：qwen2.5:7b / 显存不足时 qwen2.5:1.5b
ollama pull qwen2.5:1.5b
#    4b) transformers 直载本地权重（无 GPU 也能跑；改环境变量即可切后端）
#        LLM_PROVIDER=local、LLM_LOCAL_MODEL=<权重目录>
#    4c) 都不装：生成侧自动退化为离线抽取式（链路仍可完整验证）

# 5. 验证环境（本机：421 passed / 0 skipped）
python scripts/verify_all.py            # 一键 30 项：测试 + 三条链路 + 文档 + 交付物 + 前端 + 部署
python -m pytest tests/
python scripts/verify_backend.py        # 后端离线链路验证（不需要模型）
python scripts/verify_agent.py          # 模块三 Agent 端到端验证（47 项，不需要模型）
python scripts/verify_docker.py --run   # 部署：静态一致性 + 真实 docker build + 起容器健康检查

# 6. 建索引 + 检索（真实语料）；Agent 工具与前端默认读 data/vectorstore
python scripts/build_index.py
# 检索三档对比表（--qa 指向 55 条评测集，--rebuild 避免增量状态不一致）
python -m eval.scripts.eval_retrieval --data data/raw --qa eval/dataset/qa_pairs.jsonl --rebuild

# 7. Agent 问答（命令行快速体验）
python -c "from src.agent import build_agent; print(build_agent().run('ViT 用了多大的 patch？').trace_text())"

# 8. 启动前端三栏界面（地址 http://localhost:8501）
streamlit run src/frontend/app.py
```

> ℹ️ **首次启动前请确认 Embedding 后端可用**：默认 `EMBEDDING_MODEL=BAAI/bge-large-zh-v1.5`
> —— **要写 HuggingFace 仓库全名**，写 Ollama 短名（`bge-large-zh`）会让"本地已缓存的模型"
> 判定不出来 → 转向 Ollama → 也没有 → 静默降级为离线哈希（这正是早期踩过的坑）。
> 本机已缓存该权重且 `transformers` 可用，因此**无需任何下载即可用上真语义检索**，
> 左栏「系统状态」会显示 ✅。若确实降级为哈希，务必 `python scripts/build_index.py --rebuild`
> 让索引维度与当前后端一致，否则向量检索会报维度不一致。
> `deploy/Dockerfile` 已通过**真实构建与容器运行验证**（`python scripts/verify_docker.py --run`：
> 镜像 `production-internship-app:local`，容器 `HEALTHCHECK` 达 healthy，`/_stcore/health` 返回 ok，
> 容器内可访问宿主 Ollama）；镜像体积 12.3 GB，主因是默认装了 CUDA 版 torch，无 GPU 时可换 CPU 轮子瘦身。

## 七、提交规范

| 前缀 | 含义 |
| --- | --- |
| `feat:` | 新增功能 |
| `fix:` | 修复缺陷 |
| `docs:` | 仅文档变更 |
| `refactor:` | 重构（不改变外部行为） |
| `chore:` | 构建、依赖、配置等杂项 |
| `test:` | 测试相关 |

```bash
git add .
git commit -m "feat(retrieval): 实现 RRF 融合算法"
git push
```

---

## 仓库信息

- 远程仓库：<https://gitee.com/aba666aba/production-internship.git>
- 默认分支：`master`
- 忽略规则：[`.gitignore`](.gitignore)

## 说明

仓库中的 `.gitignore` 已预置常见语言的构建产物与本地配置忽略规则；`data/` 下的
原始文献与向量库文件默认**不纳入版本控制**，请勿将涉密或未发表文献推送到远程仓库。
提交前请确认 `.env`、密钥等敏感内容不会被纳入版本控制。
