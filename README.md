# 智能科研助理 —— 基于 RAG + Agent 的论文知识库问答系统

> 生产实习课程实践项目 · 3 人小组分工协作

## 🚀 新成员从这里开始

| 你是谁 | 先读什么 | 你负责的模块 | 当前状态 |
| --- | --- | --- | --- |
| Agent 开发工程师（王子璇） | [`docs/开发交接指南.md`](docs/开发交接指南.md) 第四节 | 模块三：`src/agent/`、`src/tools/` | 🚧 待开发 |
| 前端开发工程师（刘丁夺） | [`docs/开发交接指南.md`](docs/开发交接指南.md) 第五节 | 模块四：`src/frontend/`、`src/observability/` | 🚧 待开发 |
| 后端开发工程师（李俊贤） | [`docs/技术设计文档.md`](docs/技术设计文档.md) 第 0 节 | 模块一、二：检索层 + 生成层 | ✅ 已实现 |
| 联合测试（三人） | [`docs/开发交接指南.md`](docs/开发交接指南.md) 第六节 | 模块五：`eval/`、`tests/` | 🟡 框架就绪，待真实数据 |

**交接文档**：[`docs/开发交接指南.md`](docs/开发交接指南.md) —— 环境准备（15 分钟）、项目现状、任务清单、**常见坑**（含 7 个实测踩坑记录）、交付检查清单。
**项目方案**：[`docs/项目方案.md`](docs/项目方案.md) —— 项目背景、痛点分析、技术架构、模块划分。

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
├── README-old.md                # 早期仓库说明（历史归档）
├── requirements.txt             # Python 依赖
├── .gitignore                   # 忽略规则
│
├── docs/                        # 交付物 2/3/5：全部文档
│   ├── 开发交接指南.md          #   ★ 新成员入口：环境准备/任务清单/常见坑/交付检查
│   ├── 项目方案.md              #   项目总体方案（原始方案文档）
│   ├── 技术设计文档.md          #   交付物 3：架构图、模块说明、API 文档、参数说明
│   ├── 系统评测报告.md          #   交付物 2：评测方法、数据、图表、Bad Case 分析
│   ├── 用户使用手册.md          #   交付物 5：安装部署、界面说明、常见问题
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
│   │   ├── loaders/             #   5.1.1 多格式加载器 + PDF 后端对比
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
│   │   ├── llm_client.py        #   5.2.2 LLM 客户端（支持流式）
│   │   ├── citation.py          #   5.2.1 引用溯源与校验
│   │   ├── cache.py             #   5.2.3 语义缓存
│   │   ├── logging_utils.py     #   5.2.4 请求日志与质量自评
│   │   └── rag_chain.py         #   5.2.1–5.2.4 RAG 主链路与三级降级
│   ├── agent/                   # 模块三 · Agent 决策            🚧 待开发
│   │   ├── react_loop.py        #   5.3.1 ReAct 核心循环（手写）
│   │   ├── router.py            #   5.3.3 工具选择路由
│   │   ├── executor.py          #   5.3.3 并行调用与错误恢复
│   │   └── memory.py            #   5.3.4 会话隔离 / 窗口 / 摘要压缩
│   ├── tools/                   # 模块三 · 工具集（7 个工具）    🚧 待开发
│   │   ├── base.py              #   工具基类与注册表
│   │   ├── kb_search.py         #   知识库检索工具（已有 RAG 链路可封装）
│   │   ├── paper_meta.py        #   论文元信息提取工具
│   │   ├── paper_compare.py     #   论文对比工具
│   │   ├── keyword_extract.py   #   关键词提取工具
│   │   ├── summarizer.py        #   摘要生成工具
│   │   ├── current_time.py      #   当前时间工具
│   │   └── web_search.py        #   联网搜索工具（可选）
│   ├── observability/           # 模块四 · 可观测性              🚧 待开发（后端已有部分能力）
│   │   ├── tracer.py            #   5.4.2 推理轨迹记录
│   │   ├── metrics.py           #   Token / 延迟 / 命中率统计
│   │   └── health.py            #   健康检查接口
│   └── frontend/                # 模块四 · 前端                  🚧 待开发
│       ├── app.py               #   Streamlit 入口
│       ├── components/          #   文档管理面板 / 对话窗口 / 轨迹树
│       └── assets/              #   样式与静态资源
│
├── data/                        # 数据目录（不入库，见 .gitignore）
│   ├── raw/                     #   原始论文 PDF
│   ├── processed/               #   切分后的文本块
│   ├── vectorstore/             #   向量库持久化文件
│   ├── cache/                   #   语义缓存（运行产物）
│   └── logs/                    #   请求日志（运行产物）
│
├── eval/                        # 模块五 · 评测（QA 负责）
│   ├── dataset/                 #   5.5.1 50+ 问答对评测集
│   ├── scripts/                 #   eval_retrieval.py / eval_rag.py
│   ├── results/                 #   评测结果与图表（自动生成）
│   └── bad_cases/               #   5.5.3 Bad Case 分类与根因分析
│
├── tests/                       # 测试（124 项通过 / 7 跳过，约 7 秒）
│   ├── unit/                    #   检索 / 切分 / 向量库 / 引用 / 缓存 / Prompt
│   └── e2e/                     #   5.4.4 端到端联调与边缘场景
│
├── pytest.ini                   # pytest 配置（临时目录指向工作区）
└── deploy/                      # 交付物 1：Docker 一键部署
    ├── Dockerfile
    ├── docker-compose.yml
    └── .env.example
```

## 三、小组角色与模块对应

| 角色 | 姓名 | 代号 | 核心职责 | 主目录 |
| --- | --- | --- | --- | --- |
| 后端开发工程师 | **李俊贤** | `Backend` | RAG 检索层 + 生成层 + 向量数据库 | `src/ingestion`、`src/retrieval`、`src/generation` |
| Agent 开发工程师 | **王子璇** | `Agent Dev` | Agent 决策层 + 工具集 + 记忆管理 | `src/agent`、`src/tools` |
| 前端开发工程师 | **刘丁夺** | `Frontend` | Web 界面 + 可视化 + 系统集成联调 | `src/frontend`、`src/observability` |
| 联合测试 | **李俊贤 + 王子璇 + 刘丁夺** | `QA` | 评测集 + 性能评估 + Bad Case 分析 + 文档 | `eval/`、`tests/`、`docs/` |

> **新成员请先读 [`docs/开发交接指南.md`](docs/开发交接指南.md)** —— 含环境准备、
> 项目现状、你的任务清单、常见坑与交付检查清单。
> 模块一、模块二（后端）已完成并通过 124 项测试；模块三（Agent）、模块四（前端）待开发。

## 四、交付物与目录对照

| 序号 | 交付物 | 对应位置 | 状态 |
| --- | --- | --- | --- |
| 1 | 完整代码仓库 | `src/`（后端已完成）、`scripts/`、`deploy/`、`requirements.txt` | 🟡 后端（模块一、二）已实现并有 124 项测试通过；Agent 层与前端待开发 |
| 2 | 系统评测报告 | `docs/系统评测报告.md`、`eval/` | 🟡 评测框架与脚本已就绪，真实数据待测（需 10-20 篇论文 + 50+ 问答对） |
| 3 | 技术设计文档 | `docs/技术设计文档.md` | 🟡 后端部分已填写，前端与 Agent 待补 |
| 4 | 演示 PPT | `docs/演示PPT/` | 🚧 待制作 |
| 5 | 用户使用手册 | `docs/用户使用手册.md` | 🟡 安装部署与 FAQ 已就绪，界面说明待补截图 |

## 五、当前进度

后端工程师负责的**模块一（检索层）+ 模块二（生成层）已完成**，可在无模型、无网络的离线环境下完整运行。

```bash
# 1. 运行测试（124 项通过 / 7 跳过）
python -m pytest tests/

# 2. 离线端到端验证（10 个环节）
python scripts/verify_backend.py

# 3. 检索对比实验（分块策略表 + 检索三档表）
python -m eval.scripts.eval_retrieval

# 4. RAG 端到端评测
python -m eval.scripts.eval_rag --llm extractive
```

### 已实现的能力

| 层 | 能力 |
| --- | --- |
| 文档加载 | PDF 三后端对比（pymupdf / pdfplumber / pypdf）、Word、TXT/Markdown、批量导入带进度与重试 |
| 分块 | 固定大小 / 递归字符 / 语义切分三策略，公式与表格原子保护，页码溯源 |
| 向量化 | 四种 Embedding 后端自动降级（sentence-transformers → Ollama → 云端 → 离线哈希） |
| 向量库 | FAISS（默认）/ numpy / Chroma 三后端同接口，支持增量更新与持久化 |
| 检索 | 手写 BM25（含倒排表）+ 手写 RRF 融合 + 交叉编码器/启发式重排，三档预设可对比 |
| 生成 | 四段式 Prompt、`[n]` 引用溯源、流式输出、语义缓存、三级降级、JSONL 请求日志 |
| 评测 | Hit@k / MRR / Recall / Precision / NDCG、引用准确性筛查、忠实度粗筛、人工评分表导出 |

### 离线可运行的原因

重型依赖（sentence-transformers、chromadb、pymupdf、pdfplumber）全部惰性导入，缺失时自动降级：

- 无语义模型 → 离线哈希 Embedding（`is_semantic=False`，只做词形匹配，**不冒充语义检索**）
- 无交叉编码器 → 启发式 `LexicalReranker`
- 无本地大模型 → `ExtractiveGenerator`（严格只用给定资料、如实标注引用，作为对照基线）

这三项降级在指标与报告中均被显式标注，绝不把降级结果当作最终数据。

## 六、快速开始

```bash
# 1. 克隆仓库
git clone https://gitee.com/aba666aba/production-internship.git
cd production-internship

# 2. 创建虚拟环境
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # Linux / macOS

# 3. 安装依赖
pip install -r requirements.txt

# 4. 配置环境变量
copy deploy\.env.example .env   # Windows
# cp deploy/.env.example .env   # Linux / macOS

# 5. 启动本地模型服务（需先安装 Ollama）
ollama pull qwen2.5:7b
ollama pull bge-large-zh

# 6. 启动应用
streamlit run src/frontend/app.py
```

## 六、提交规范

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
